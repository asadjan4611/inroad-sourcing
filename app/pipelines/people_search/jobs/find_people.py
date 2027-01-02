"""arq job for a people search. Claims the search, runs the stages under the
policy's deadline, and records the outcome with the claim held. Re-checks
the enable flag at run time. Olostep goes through the shared gate and Redis
cache, as the customer search does."""

from __future__ import annotations

import asyncio
import logging
from datetime import timedelta
from typing import Any, Protocol
from uuid import UUID

from app.core.database import async_session_factory
from app.core.olostep_cache import RedisOlostepCache
from app.core.settings import settings
from app.domain.llm import LLMCallBudget, LLMError, StructuredLLMProvider
from app.domain.olostep import OlostepCallBudget
from app.jobs.scheduled import report_job
from app.llm.factory import structured_provider
from app.net import web_access
from app.net.fetcher import SafeFetcher
from app.net.web_access import WebAccess
from app.pipelines.people_search.core import cancel, partial, progress
from app.pipelines.people_search.core.policy import (
    DEFAULT_PEOPLE_SEARCH_POLICY,
    PEOPLE_SEARCH_JOB_NAME,
    PEOPLE_SEARCH_MAX_ATTEMPTS,
    PeopleSearchErrorCode,
    people_search_job_id,
)
from app.pipelines.people_search.core.runner import (
    OUT_OF_TIME_NOTE,
    PeopleSearchPipeline,
    UsageMeter,
    plan_to_dict,
    result_to_dict,
)
from app.pipelines.people_search.core.state import SearchState
from app.pipelines.people_search.core.steps import default_stages
from app.pipelines.people_search.db import people_search as search_db
from app.pipelines.people_search.schemas.search import FoundPerson, PeopleSearchBrief
from app.pipelines.people_search.shared.founder_helpers import PageReads, WebSearch
from app.pipelines.people_search.steps.employer.stage import EmployerStage
from app.pipelines.people_search.steps.github.stage import FETCH_POLICY, GithubStage
from app.services import people_api, web_pool

logger = logging.getLogger(__name__)

JOB_NAME = PEOPLE_SEARCH_JOB_NAME
# Checking what a cut-off search found, within the job's own timeout.
SALVAGE_SECONDS = 20
STEP_FAILED_NOTE = "A step of the search failed, so these are the people found so far."
JOB_TIMEOUT_SECONDS = int(DEFAULT_PEOPLE_SEARCH_POLICY.deadline_seconds) + 60
# The pipeline ends itself at the deadline; this only catches one that does not.
BACKSTOP_SECONDS = 20
CLAIM_TTL = timedelta(seconds=JOB_TIMEOUT_SECONDS + 60)
SWEEP_INTERVAL_MINUTES = 5
PENDING_ABANDONED_AFTER = timedelta(minutes=30)


class Closable(Protocol):
    async def aclose(self) -> None: ...


def _sessions():
    return async_session_factory()


async def _unsuppressed(named: list[tuple[str, str]]) -> set[tuple[str, str]]:
    """The names no removal request matches. Fails closed: see unsuppressed_names."""
    async with _sessions() as db:
        return await people_api.unsuppressed_names(db, named)


def _llm(budget: LLMCallBudget) -> StructuredLLMProvider | None:
    """None when the selected provider has no key or model: the plan is then
    built from the user's words and no page is read for names."""
    try:
        return structured_provider(budget)
    except LLMError as exc:
        logger.warning("people_search.llm_unavailable", extra={"extra_fields": {"code": exc.code}})
        return None


def _olostep(budget: OlostepCallBudget, redis: Any) -> WebAccess | None:
    """The shared web pool under this budget; None when no provider has a key."""
    return web_access.open_web(redis, budget)


def _github_fetcher() -> SafeFetcher | None:
    """GitHub's API works without a token, at lower limits. Looked up at call
    time so tests can leave GitHub out or swap the transport."""
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "inroad-sourcing",
    }
    token = settings.github_token.get_secret_value()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return SafeFetcher(FETCH_POLICY, extra_headers=headers)


def _pipeline(
    round_: int, redis: Any = None, *, check_employer: bool = False
) -> tuple[PeopleSearchPipeline, list[Closable]]:
    """Looked up at call time so tests can swap it. Budgets are per round, so
    credits never pass the round's cap."""
    policy = DEFAULT_PEOPLE_SEARCH_POLICY
    cache = RedisOlostepCache(redis) if redis is not None else None
    # The plan has its own small budget, so the page reads keep all of theirs.
    plan_budget = LLMCallBudget(policy.plan_llm_attempts)
    llm_budget = LLMCallBudget(policy.max_llm_calls)
    llm = _llm(llm_budget)
    plan_llm = _llm(plan_budget)
    closables: list[Closable] = []
    meters: list[UsageMeter] = []
    search = pages = None
    search_budget = OlostepCallBudget(policy.searches_for(round_))
    client = _olostep(search_budget, redis)
    if client is not None:
        closables.append(client)
        search = WebSearch(client, search_budget, cache)
        page_budget = OlostepCallBudget(policy.reads_for(round_))
        page_client = _olostep(page_budget, redis)
        assert page_client is not None
        closables.append(page_client)
        pages = PageReads(page_client, page_budget, cache)
        meters += [search, pages]
    github = None
    github_fetcher = _github_fetcher()
    if github_fetcher is not None:
        closables.append(github_fetcher)
        github = GithubStage(github_fetcher, policy)
        meters.append(github)
    employer = None
    if check_employer:
        check_budget = OlostepCallBudget(policy.max_employer_checks)
        check_client = _olostep(check_budget, redis)
        look_up = None
        if check_client is not None:
            closables.append(check_client)
            look_up = WebSearch(check_client, check_budget, cache)
            meters.append(look_up)
        check_llm = _llm(LLMCallBudget(policy.max_employer_llm_calls))
        employer = EmployerStage(look_up, check_llm, policy)
    stages = default_stages(
        llm=llm,
        llm_budget=llm_budget,
        search=search,
        pages=pages,
        policy=policy,
        names_check=_unsuppressed,
        github=github,
        plan_llm=plan_llm,
        employer=employer,
    )
    pipeline = PeopleSearchPipeline(
        stages, llm_budget=llm_budget, meters=meters, plan_budget=plan_budget
    )
    return pipeline, closables


async def _salvage(pipeline: PeopleSearchPipeline, note: str) -> SearchState | None:
    """What a cut-off search had found, or None. A removal check that fails
    here shows nobody."""
    try:
        async with asyncio.timeout(SALVAGE_SECONDS):
            return await pipeline.salvage(note)
    except Exception:  # noqa: BLE001 - the search then fails as it would have
        logger.warning("people_search.salvage_failed")
        return None


async def find_people(ctx: dict[str, Any], search_id: str) -> None:
    search_uuid = UUID(search_id)
    async with _sessions() as db:
        claim = await search_db.claim_search(
            db, search_id=search_uuid, ttl=CLAIM_TTL, max_attempts=PEOPLE_SEARCH_MAX_ATTEMPTS
        )
    if claim is None:
        logger.info(
            "people_search.duplicate_delivery_ignored",
            extra={"extra_fields": {"search": search_id}},
        )
        return

    async def fail(code: PeopleSearchErrorCode) -> None:
        async with _sessions() as db:
            await search_db.fail_search(db, claim=claim, code=code)

    if not settings.people_search_enabled:
        await fail(PeopleSearchErrorCode.SEARCH_DISABLED)
        return

    brief = PeopleSearchBrief.model_validate(claim.brief)
    redis = ctx.get("redis")
    pipeline, closables = _pipeline(brief.round, redis, check_employer=brief.employer is not None)

    async def report(event: dict[str, Any]) -> None:
        if redis is not None:
            await progress.append(redis, search_id, event)

    async def keep_partial(people: list[FoundPerson]) -> None:
        if redis is not None:
            await partial.write(redis, search_id, people)

    async def stop_requested() -> bool:
        return redis is not None and await cancel.requested(redis, search_id)

    state: SearchState | None
    try:
        deadline = DEFAULT_PEOPLE_SEARCH_POLICY.deadline_seconds
        async with asyncio.timeout(deadline + BACKSTOP_SECONDS):
            state = await pipeline.run(
                brief,
                on_progress=report,
                on_partial=keep_partial,
                stop_requested=stop_requested,
                deadline_seconds=deadline,
            )
    except TimeoutError:
        state = await _salvage(pipeline, OUT_OF_TIME_NOTE)
        if state is None:
            await fail(PeopleSearchErrorCode.DEADLINE_EXCEEDED)
            return
    except Exception:
        logger.exception("people_search.failed", extra={"extra_fields": {"search": search_id}})
        state = await _salvage(pipeline, STEP_FAILED_NOTE)
        if state is None:
            await fail(PeopleSearchErrorCode.UNEXPECTED_ERROR)
            raise
    finally:
        for closable in closables:
            try:
                await closable.aclose()
            except Exception:  # noqa: BLE001 - closing never fails the search
                logger.warning("people_search.close_failed")

    if state.out_of_time and not state.people and not state.companies:
        await fail(PeopleSearchErrorCode.DEADLINE_EXCEEDED)
        return

    async with _sessions() as db:
        result = result_to_dict(state)
        written = await search_db.complete_search(
            db, claim=claim, result=result, plan=plan_to_dict(state)
        )
        if written:
            await web_pool.keep_from_search(db, "people_search", result["companies"])
    logger.info(
        "people_search.completed" if written else "people_search.stale_result_discarded",
        extra={
            "extra_fields": {
                "search": search_id,
                "people": len(state.people),
                "companies": len(state.companies),
                "credits": state.usage.get("olostep_credits", 0),
            }
        },
    )


async def recover_people_searches(ctx: dict[str, Any]) -> None:
    async with _sessions() as db:
        abandoned = await search_db.abandon_exhausted(db, max_attempts=PEOPLE_SEARCH_MAX_ATTEMPTS)
        lost = await search_db.fail_lost_dispatches(db, older_than=PENDING_ABANDONED_AFTER)
        stale = await search_db.stale_running(
            db, max_attempts=PEOPLE_SEARCH_MAX_ATTEMPTS, limit=100
        )
    for search_id, attempt in stale:
        await ctx["redis"].enqueue_job(
            JOB_NAME, str(search_id), _job_id=people_search_job_id(search_id, attempt)
        )
    report_job(ctx, expired=abandoned, failed=lost, processed=len(stale))
    if abandoned or lost or stale:
        logger.warning(
            "people_search.recovery_sweep",
            extra={
                "extra_fields": {
                    "abandoned": abandoned,
                    "dispatch_lost": lost,
                    "requeued": len(stale),
                }
            },
        )
