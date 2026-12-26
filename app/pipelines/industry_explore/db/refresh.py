"""Industry refresh persistence: the customer-search run model for a daily
run. One row per (industry, day), a claim that bumps `attempt` and sets a
lease from the database clock, and completion/failure writes that check the
claim in the same statement, so a worker that lost the refresh writes
nothing. Publishing gives the next version inside that same statement."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any, cast
from uuid import UUID

from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import distinct_on, insert
from sqlalchemy.engine import CursorResult
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from app.db.transaction_limits import positive_interval
from app.pipelines.industry_explore.core.policy import REFRESH_ERROR_MESSAGES, RefreshErrorCode
from app.pipelines.industry_explore.models.industry_refresh import IndustryRefresh as Refresh


@dataclass(frozen=True)
class RefreshClaim:
    refresh_id: UUID
    attempt: int
    industry_slug: str
    run_date: date


async def create_or_get(
    db: AsyncSession, *, industry_slug: str, run_date: date
) -> tuple[Refresh, bool]:
    row = (
        await db.execute(
            insert(Refresh)
            .values(industry_slug=industry_slug, run_date=run_date)
            .on_conflict_do_nothing(index_elements=["industry_slug", "run_date"])
            .returning(Refresh)
        )
    ).scalar_one_or_none()
    if row is not None:
        await db.commit()
        return row, True
    await db.rollback()
    existing = await db.scalar(
        select(Refresh).where(Refresh.industry_slug == industry_slug, Refresh.run_date == run_date)
    )
    if existing is None:
        raise RuntimeError("industry and day conflicted but no row could be read back")
    return existing, False


async def get(db: AsyncSession, refresh_id: UUID) -> Refresh | None:
    return await db.get(Refresh, refresh_id)


async def mark_dispatch_failed(db: AsyncSession, *, refresh_id: UUID) -> bool:
    return await _fail(
        db,
        (Refresh.id == refresh_id, Refresh.status == "pending"),
        RefreshErrorCode.DISPATCH_FAILED,
    )


async def claim(
    db: AsyncSession, *, refresh_id: UUID, ttl: timedelta, max_attempts: int
) -> RefreshClaim | None:
    now = func.clock_timestamp()
    row = (
        await db.execute(
            update(Refresh)
            .where(
                Refresh.id == refresh_id,
                (Refresh.status == "pending")
                | ((Refresh.status == "running") & (Refresh.claim_expires_at <= now)),
                Refresh.attempt < max_attempts,
            )
            .values(
                status="running",
                attempt=Refresh.attempt + 1,
                claim_expires_at=now + positive_interval(ttl),
                started_at=func.coalesce(Refresh.started_at, now),
            )
            .returning(Refresh.attempt, Refresh.industry_slug, Refresh.run_date)
        )
    ).one_or_none()
    await db.commit()
    if row is None:
        return None
    return RefreshClaim(refresh_id, row.attempt, row.industry_slug, row.run_date)


def _held(claim: RefreshClaim) -> tuple[Any, ...]:
    return (
        Refresh.id == claim.refresh_id,
        Refresh.attempt == claim.attempt,
        Refresh.status == "running",
        Refresh.claim_expires_at > func.clock_timestamp(),
    )


def _next_version(industry_slug: str) -> Any:
    other = aliased(Refresh)
    return (
        select(func.coalesce(func.max(other.version), 0) + 1)
        .where(other.industry_slug == industry_slug)
        .scalar_subquery()
    )


async def complete(
    db: AsyncSession,
    *,
    claim: RefreshClaim,
    result: dict[str, Any],
    totals: dict[str, Any],
    publish: bool,
    hold_reason: str | None,
) -> bool:
    """Completes the claimed refresh, published with the next version or
    held with its reason. False when the claim was lost."""
    values: dict[str, Any] = {
        "status": "completed",
        "result": result,
        "totals": totals,
        "claim_expires_at": None,
        "completed_at": func.clock_timestamp(),
    }
    if publish:
        values |= {
            "publish_state": "published",
            "version": _next_version(claim.industry_slug),
            "published_at": func.clock_timestamp(),
        }
    else:
        values |= {"publish_state": "held", "hold_reason": hold_reason}
    outcome = cast(
        CursorResult[Any], await db.execute(update(Refresh).where(*_held(claim)).values(**values))
    )
    await db.commit()
    return outcome.rowcount == 1


async def approve(db: AsyncSession, *, refresh_id: UUID) -> int | None:
    """A person approves a held refresh: it is published with the next
    version. Returns that version, or None when there is nothing to approve."""
    row = await db.scalar(select(Refresh.industry_slug).where(Refresh.id == refresh_id))
    if row is None:
        return None
    version = (
        await db.execute(
            update(Refresh)
            .where(
                Refresh.id == refresh_id,
                Refresh.status == "completed",
                Refresh.publish_state == "held",
            )
            .values(
                publish_state="published",
                version=_next_version(row),
                published_at=func.clock_timestamp(),
            )
            .returning(Refresh.version)
        )
    ).scalar_one_or_none()
    await db.commit()
    return version


async def fail(db: AsyncSession, *, claim: RefreshClaim, code: RefreshErrorCode) -> bool:
    return await _fail(db, _held(claim), code)


async def latest_published(db: AsyncSession, *, industry_slug: str) -> Refresh | None:
    return await db.scalar(
        select(Refresh)
        .where(Refresh.industry_slug == industry_slug, Refresh.version.is_not(None))
        .order_by(Refresh.version.desc())
        .limit(1)
    )


@dataclass(frozen=True)
class PublishedVersion:
    """What the industry list shows of one version: never the package."""

    industry_slug: str
    name: str | None
    version: int
    published_at: datetime
    totals: dict[str, Any] | None


async def latest_published_all(db: AsyncSession) -> list[PublishedVersion]:
    """The newest published version of every industry, one row each. Only
    the columns the list needs: the package JSON is never loaded."""
    rows = await db.execute(
        select(
            Refresh.industry_slug,
            Refresh.result["name"].astext.label("name"),
            Refresh.version,
            func.coalesce(Refresh.published_at, Refresh.completed_at, Refresh.created_at).label(
                "published_at"
            ),
            Refresh.totals,
        )
        .where(Refresh.version.is_not(None))
        .order_by(Refresh.industry_slug, Refresh.version.desc())
        .ext(distinct_on(Refresh.industry_slug))
    )
    return [
        PublishedVersion(row.industry_slug, row.name, row.version, row.published_at, row.totals)
        for row in rows
    ]


async def prune_packages(db: AsyncSession, *, industry_slug: str, keep: int) -> int:
    """Drops the package JSON of old refreshes of one industry: kept are the
    newest `keep` published versions and the newest held one (a person may
    still approve it). The rows, their totals and versions stay."""
    newest_published = (
        select(Refresh.id)
        .where(Refresh.industry_slug == industry_slug, Refresh.version.is_not(None))
        .order_by(Refresh.version.desc())
        .limit(keep)
    )
    newest_held = (
        select(Refresh.id)
        .where(Refresh.industry_slug == industry_slug, Refresh.publish_state == "held")
        .order_by(Refresh.completed_at.desc())
        .limit(1)
    )
    outcome = cast(
        CursorResult[Any],
        await db.execute(
            update(Refresh)
            .where(
                Refresh.industry_slug == industry_slug,
                Refresh.result.is_not(None),
                Refresh.id.not_in(newest_published),
                Refresh.id.not_in(newest_held),
            )
            .values(result=None)
        ),
    )
    await db.commit()
    return outcome.rowcount


async def held_for_drop_since(db: AsyncSession, *, industry_slug: str, since: Any) -> int:
    """Refreshes held because a total fell, completed after `since` (the
    last publish): how long the fall has lasted."""
    return (
        await db.scalar(
            select(func.count())
            .select_from(Refresh)
            .where(
                Refresh.industry_slug == industry_slug,
                Refresh.publish_state == "held",
                Refresh.hold_reason.like("%\\_dropped:%"),
                Refresh.completed_at > since,
            )
        )
        or 0
    )


async def stale_running(
    db: AsyncSession, *, max_attempts: int, limit: int
) -> list[tuple[UUID, int]]:
    rows = await db.execute(
        select(Refresh.id, Refresh.attempt)
        .where(
            Refresh.status == "running",
            Refresh.claim_expires_at <= func.clock_timestamp(),
            Refresh.attempt < max_attempts,
        )
        .limit(limit)
    )
    return [(row.id, row.attempt) for row in rows]


async def abandon_exhausted(db: AsyncSession, *, max_attempts: int) -> int:
    return await _count_fail(
        db,
        (
            Refresh.status == "running",
            Refresh.claim_expires_at <= func.clock_timestamp(),
            Refresh.attempt >= max_attempts,
        ),
        RefreshErrorCode.ABANDONED,
    )


async def fail_lost_dispatches(db: AsyncSession, *, older_than: timedelta) -> int:
    return await _count_fail(
        db,
        (
            Refresh.status == "pending",
            Refresh.created_at <= func.clock_timestamp() - positive_interval(older_than),
        ),
        RefreshErrorCode.DISPATCH_LOST,
    )


async def _fail(db: AsyncSession, where: tuple[Any, ...], code: RefreshErrorCode) -> bool:
    return await _count_fail(db, where, code) == 1


async def _count_fail(db: AsyncSession, where: tuple[Any, ...], code: RefreshErrorCode) -> int:
    outcome = cast(
        CursorResult[Any],
        await db.execute(
            update(Refresh)
            .where(*where)
            .values(
                status="failed",
                error_code=code.value,
                error_message=REFRESH_ERROR_MESSAGES[code],
                claim_expires_at=None,
                completed_at=func.clock_timestamp(),
            )
        ),
    )
    await db.commit()
    return outcome.rowcount


async def latest(db: AsyncSession, *, industry_slug: str) -> Refresh | None:
    """The newest refresh of one industry, published or not."""
    return await db.scalar(
        select(Refresh)
        .where(Refresh.industry_slug == industry_slug)
        .order_by(Refresh.run_date.desc(), Refresh.created_at.desc())
        .limit(1)
    )
