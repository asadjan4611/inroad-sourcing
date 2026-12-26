from __future__ import annotations

from datetime import datetime

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.domain.register_discovery import EXPLORE_ONLY_SOURCES
from app.models.ats_board import AtsBoard
from app.models.register_discovery import RegisterDiscovery


async def due_domains(db: AsyncSession, *, checked_before: datetime, limit: int) -> list[str]:
    """Lead domains never probed first, then the longest unchecked, but only
    those not probed since `checked_before`. Explore's own leads are not
    probed: a domain counts only through another source's lead."""
    stmt = (
        select(RegisterDiscovery.domain)
        .outerjoin(AtsBoard, AtsBoard.domain == RegisterDiscovery.domain)
        .where(RegisterDiscovery.domain.is_not(None))
        .where(RegisterDiscovery.source.not_in(EXPLORE_ONLY_SOURCES))
        .where((AtsBoard.checked_at.is_(None)) | (AtsBoard.checked_at < checked_before))
        .group_by(RegisterDiscovery.domain, AtsBoard.checked_at)
        .order_by(AtsBoard.checked_at.asc().nulls_first(), RegisterDiscovery.domain)
        .limit(limit)
    )
    return [d for d in (await db.scalars(stmt)).all() if d]


async def save_result(
    db: AsyncSession,
    *,
    domain: str,
    provider: str | None,
    slug: str | None,
    job_count: int | None,
    checked_at: datetime,
) -> None:
    """Does not commit."""
    values = {
        "domain": domain,
        "provider": provider,
        "slug": slug,
        "job_count": job_count,
        "checked_at": checked_at,
    }
    stmt = insert(AtsBoard).values(**values)
    await db.execute(
        stmt.on_conflict_do_update(
            constraint="ats_boards_domain_key",
            set_={k: v for k, v in values.items() if k != "domain"},
        )
    )
