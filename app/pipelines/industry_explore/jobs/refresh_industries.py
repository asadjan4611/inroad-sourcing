"""arq jobs for Explore's daily refresh (flow step 1). A daily cron makes one
refresh row per open industry and enqueues it; `refresh_industry` claims a
row, runs the stages under the policy's deadline and writes the outcome
with the claim held; the sweep re-offers stalled rows and fails lost ones.
Every job re-checks INDUSTRY_EXPLORE_ENABLED: nothing runs while it is off."""

from __future__ import annotations

import asyncio
import logging
from contextlib import AbstractAsyncContextManager
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

from arq import cron
from arq.cron import CronJob
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import async_session_factory
from app.core.logging import exception_fields
from app.core.settings import settings
from app.jobs.scheduled import report_job
from app.net.fetcher import SafeFetcher
from app.pipelines.industry_explore.core import preview, progress
from app.pipelines.industry_explore.core.policy import (
    DEFAULT_POLICY,
    REFRESH_JOB_NAME,
    REFRESH_MAX_ATTEMPTS,
    IndustryRefreshPolicy,
    RefreshErrorCode,
    refresh_job_id,
)
from app.pipelines.industry_explore.core.runner import IndustryRefreshPipeline, UsageMeter
from app.pipelines.industry_explore.core.state import RefreshState
from app.pipelines.industry_explore.core.steps import default_stages, model_steps
from app.pipelines.industry_explore.db import definitions as definitions_db
from app.pipelines.industry_explore.db import refresh as refresh_db
from app.pipelines.industry_explore.schemas.package import IndustryPackage
from app.pipelines.industry_explore.steps.collect.homepage import READ_POLICY, HomepageReader

logger = logging.getLogger(__name__)

JOB_NAME = REFRESH_JOB_NAME
JOB_TIMEOUT_SECONDS = int(DEFAULT_POLICY.deadline_seconds) + 60
CLAIM_TTL = timedelta(seconds=JOB_TIMEOUT_SECONDS + 60)
SWEEP_INTERVAL_MINUTES = 10
PENDING_ABANDONED_AFTER = timedelta(hours=2)
START_HOUR_UTC = 3
START_JOB_ID = "industry-explore-start"


def _sessions() -> AbstractAsyncContextManager[AsyncSession]:
    return async_session_factory()


def _homepage_reader(policy: IndustryRefreshPolicy) -> HomepageReader | None:
    if policy.homepage_reads_per_run <= 0:
        return None
    return HomepageReader(SafeFetcher(READ_POLICY), max_chars=policy.max_description_chars)


# The daily start spreads the industries out on the shared worker, so user
# research queued meanwhile is not stuck behind all of them: one every
# STAGGER, all within SPREAD (well under PENDING_ABANDONED_AFTER, so a
# deferred row is never failed as a lost dispatch).
START_STAGGER = timedelta(minutes=2)
START_SPREAD = timedelta(minutes=90)


def start_delays(count: int) -> list[timedelta]:
    """When each of `count` industries starts after the daily cron: the
    first at once, then one per stagger, closer together when there are
    so many that the stagger would pass the spread."""
    if count <= 1:
        return [timedelta(0)] * count
    step = min(START_STAGGER, START_SPREAD / (count - 1))
    return [step * i for i in range(count)]


async def start_industry_refreshes(ctx: dict[str, Any]) -> None:
    """One row per open industry for today, enqueued under a job id that
    names the row and attempt, so a second start the same day enqueues
    nothing new. The jobs are deferred one after another (start_delays)."""
    if not settings.industry_explore_enabled:
        return
    async with _sessions() as db:
        industries = await definitions_db.open_industries(db)
    report_job(ctx, processed=len(industries))
    for industry, delay in zip(industries, start_delays(len(industries)), strict=True):
        await start_one(ctx["redis"], industry.slug, defer_by=delay, recorder=ctx)


async def start_one(
    redis: Any,
    slug: str,
    *,
    defer_by: timedelta | None = None,
    retry_failed: bool = False,
    recorder: dict[str, Any] | None = None,
) -> None:
    """Today's refresh of one industry, unless it already ran today. With
    `retry_failed`, someone is asking for it, so a failed one is tried again."""
    today = datetime.now(UTC).date()
    async with _sessions() as db:
        row, _ = await refresh_db.create_or_get(db, industry_slug=slug, run_date=today)
    if row.status == "failed" and retry_failed:
        async with _sessions() as db:
            if not await refresh_db.reopen_failed(
                db, refresh_id=row.id, max_attempts=REFRESH_MAX_ATTEMPTS
            ):
                return
    elif row.status != "pending":
        return
    try:
        await redis.enqueue_job(
            JOB_NAME,
            str(row.id),
            _job_id=refresh_job_id(row.id, row.attempt),
            _defer_by=defer_by if defer_by else None,
        )
    except Exception as exc:  # noqa: BLE001 - one industry never stops the others
        if recorder is not None:
            report_job(recorder, error_code="dispatch_failed")
        logger.warning(
            "industry_refresh.enqueue_failed",
            extra={"extra_fields": {"industry": slug, **exception_fields(exc)}},
        )
        async with _sessions() as db:
            await refresh_db.mark_dispatch_failed(db, refresh_id=row.id)


PROGRESS_EVERY_SECONDS = 3


def progress_of(state: RefreshState, sites: Any) -> progress.IndustryProgress:
    usage = sites.usage() if sites is not None else {}
    read = usage.get("homepages_read", 0) + usage.get("homepages_unread", 0)
    return progress.IndustryProgress(
        step=state.stage or "collect",
        candidates=state.candidates_seen or None,
        sites_read=read or None,
        sites_total=state.usage.get("homepage_queue"),
        # While they are sorted, the ones found so far.
        companies=len(state.companies) or len(state.sorted_early) or None,
        problems=len(state.problems) or None,
        people=len(state.people) or None,
        news=len(state.events) or None,
    )


async def _report(redis: Any, state: RefreshState, sites: Any) -> None:
    if redis is None:
        return
    while True:
        await progress.write(redis, state.industry.slug, progress_of(state, sites))
        # Nobody waits on a daily refresh: its last version is on the page.
        if state.previous is None:
            await preview.write(redis, state.industry.slug, preview.preview_of(state))
        await asyncio.sleep(PROGRESS_EVERY_SECONDS)


async def refresh_industry(ctx: dict[str, Any], refresh_id: str) -> None:
    refresh_uuid = UUID(refresh_id)
    policy = DEFAULT_POLICY
    async with _sessions() as db:
        claim = await refresh_db.claim(
            db, refresh_id=refresh_uuid, ttl=CLAIM_TTL, max_attempts=REFRESH_MAX_ATTEMPTS
        )
    if claim is None:
        logger.info(
            "industry_refresh.duplicate_delivery_ignored",
            extra={"extra_fields": {"refresh": refresh_id}},
        )
        return

    async def fail(code: RefreshErrorCode) -> None:
        async with _sessions() as db:
            await refresh_db.fail(db, claim=claim, code=code)

    if not settings.industry_explore_enabled:
        await fail(RefreshErrorCode.DISABLED)
        return
    async with _sessions() as db:
        industry = await definitions_db.resolve(db, claim.industry_slug)
    if industry is None:
        await fail(RefreshErrorCode.UNKNOWN_INDUSTRY)
        return

    async with _sessions() as db:
        last = await refresh_db.latest_published(db, industry_slug=industry.slug)
        held_runs = (
            await refresh_db.held_for_drop_since(
                db, industry_slug=industry.slug, since=last.published_at
            )
            if last is not None and last.published_at is not None
            else 0
        )
    previous = IndustryPackage.model_validate(last.result) if last and last.result else None
    state = RefreshState(
        industry=industry, policy=policy, run_date=claim.run_date, previous=previous
    )
    sort, problems, primer = model_steps(policy)
    sites = _homepage_reader(policy)
    meters: list[UsageMeter] = [sort, problems, primer]
    if sites is not None:
        meters.append(sites)
    pipeline = IndustryRefreshPipeline(
        default_stages(
            sessions=_sessions,
            sites=sites,
            sort=sort,
            problems=problems,
            primer=primer,
            previous_totals=last.totals if last else None,
            held_runs=held_runs,
        ),
        meters=meters,
    )
    ticker = asyncio.create_task(_report(ctx.get("redis"), state, sites))
    try:
        async with asyncio.timeout(policy.deadline_seconds):
            await pipeline.run(state)
    except TimeoutError:
        await fail(RefreshErrorCode.DEADLINE_EXCEEDED)
        return
    except Exception as exc:
        logger.warning(
            "industry_refresh.failed",
            extra={"extra_fields": {"refresh": refresh_id, **exception_fields(exc)}},
        )
        await fail(RefreshErrorCode.UNEXPECTED_ERROR)
        raise
    finally:
        ticker.cancel()
        if ctx.get("redis") is not None:
            await progress.clear(ctx["redis"], industry.slug)
            await preview.clear(ctx["redis"], industry.slug)
        if sites is not None:
            try:
                await sites.aclose()
            except Exception:  # noqa: BLE001 - closing never fails the refresh
                logger.warning("industry_refresh.close_failed")

    if state.package is None:
        await fail(RefreshErrorCode.UNEXPECTED_ERROR)
        return
    async with _sessions() as db:
        written = await refresh_db.complete(
            db,
            claim=claim,
            result=state.package.model_dump(mode="json"),
            totals={**state.totals, "usage": state.usage, "timings": state.timings,
                    "removed": dict(state.removed), "candidates": state.candidates_seen},
            publish=state.publish,
            hold_reason=state.hold_reason,
        )  # fmt: skip
        if written:
            await refresh_db.prune_packages(
                db, industry_slug=industry.slug, keep=policy.packages_kept
            )
    logger.info(
        "industry_refresh.completed" if written else "industry_refresh.stale_result_discarded",
        extra={
            "extra_fields": {
                "refresh": refresh_id,
                "industry": industry.slug,
                "companies": len(state.companies),
                "published": state.publish,
                "hold_reason": state.hold_reason,
                "missing": state.missing,
            }
        },
    )


async def recover_industry_refreshes(ctx: dict[str, Any]) -> None:
    async with _sessions() as db:
        abandoned = await refresh_db.abandon_exhausted(db, max_attempts=REFRESH_MAX_ATTEMPTS)
        lost = await refresh_db.fail_lost_dispatches(db, older_than=PENDING_ABANDONED_AFTER)
        stale = await refresh_db.stale_running(db, max_attempts=REFRESH_MAX_ATTEMPTS, limit=50)
    for refresh_id, attempt in stale:
        await ctx["redis"].enqueue_job(
            JOB_NAME, str(refresh_id), _job_id=refresh_job_id(refresh_id, attempt)
        )
    report_job(ctx, expired=abandoned, failed=lost, processed=len(stale))
    if abandoned or lost or stale:
        logger.warning(
            "industry_refresh.recovery_sweep",
            extra={
                "extra_fields": {
                    "abandoned": abandoned,
                    "dispatch_lost": lost,
                    "requeued": len(stale),
                }
            },
        )


def cron_jobs() -> list[CronJob]:
    return [
        cron(
            start_industry_refreshes,
            hour={START_HOUR_UTC},
            minute={15},
            run_at_startup=False,
            job_id=START_JOB_ID,
        ),
        cron(
            recover_industry_refreshes,
            minute=set(range(4, 60, SWEEP_INTERVAL_MINUTES)),
            run_at_startup=False,
        ),
    ]
