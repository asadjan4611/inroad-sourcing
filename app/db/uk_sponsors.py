from __future__ import annotations

from dataclasses import asdict
from datetime import date

from sqlalchemy import delete, func, insert, select, union
from sqlalchemy.dialects.postgresql import array as pg_array
from sqlalchemy.ext.asyncio import AsyncSession

from app.discovery.uk_sponsor_register import SponsorRow
from app.domain.register_discovery import EXPLORE_ONLY_SOURCES
from app.models.company_signal import CompanySignal
from app.models.domain_job_board import DomainJobBoard
from app.models.register_discovery import RegisterDiscovery
from app.models.uk_sponsor import UkLicensedSponsor

_CHUNK = 2000  # rows x 7 columns stays far under asyncpg's 32767 bind limit
_KEY_CHUNK = 1000


async def current_register_date(db: AsyncSession) -> date | None:
    return await db.scalar(select(func.max(UkLicensedSponsor.register_date)))


async def replace_register(
    db: AsyncSession, *, rows: list[SponsorRow], register_date: date | None
) -> None:
    """The whole register in one transaction: readers see the old one or
    the new one, never a mix. Does not commit."""
    await db.execute(delete(UkLicensedSponsor))
    values = [{**asdict(row), "register_date": register_date} for row in rows]
    for start in range(0, len(values), _CHUNK):
        await db.execute(insert(UkLicensedSponsor), values[start : start + _CHUNK])


async def is_licensed(db: AsyncSession, *, name_keys: list[str]) -> bool:
    if not name_keys:
        return False
    found = await db.scalar(
        select(UkLicensedSponsor.id).where(UkLicensedSponsor.name_keys.overlap(name_keys)).limit(1)
    )
    return found is not None


async def licensed_keys(db: AsyncSession, keys: list[str]) -> set[str]:
    """Which of `keys` the register holds, in chunks to stay under the bind
    limit."""
    found: set[str] = set()
    for start in range(0, len(keys), _KEY_CHUNK):
        chunk = keys[start : start + _KEY_CHUNK]
        rows = await db.scalars(
            select(UkLicensedSponsor.name_keys).where(UkLicensedSponsor.name_keys.overlap(chunk))
        )
        found.update(key for row in rows for key in row if key in chunk)
    return found


async def domains_named_like_sponsors(db: AsyncSession) -> list[str]:
    """Domains we know whose first label is a register name key
    ("monzo.com" and "monzo"). The same rule the job index uses."""
    known = union(
        select(CompanySignal.domain.label("domain")),
        select(DomainJobBoard.domain.label("domain")),
        select(RegisterDiscovery.domain.label("domain")).where(
            RegisterDiscovery.domain.is_not(None),
            RegisterDiscovery.source.not_in(EXPLORE_ONLY_SOURCES),
        ),
    ).subquery()
    key = func.regexp_replace(
        func.lower(func.split_part(known.c.domain, ".", 1)), "[^a-z0-9]", "", "g"
    )
    on_register = (
        select(UkLicensedSponsor.id)
        .where(UkLicensedSponsor.name_keys.contains(pg_array([key])))
        .exists()
    )
    stmt = select(known.c.domain).where(func.length(key) >= 3, on_register).order_by(known.c.domain)
    return list((await db.scalars(stmt)).all())
