"""Every industry Explore covers (industry_definitions): the core ones and
the ones people asked for."""

from __future__ import annotations

from datetime import UTC, datetime, time
from typing import Any

from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.pipelines.industry_explore.core.industry_list import (
    Community,
    Course,
    Industry,
    SubIndustry,
)
from app.pipelines.industry_explore.models.industry_alias import IndustryAlias
from app.pipelines.industry_explore.models.industry_definition import IndustryDefinition


def to_industry(row: IndustryDefinition) -> Industry:
    return Industry(
        slug=row.slug,
        name=row.name,
        blurb=row.blurb,
        sub_industries=tuple(SubIndustry(s["slug"], s["name"]) for s in row.sub_industries),
        hint_words=tuple(row.hint_words),
        open=row.open,
        custom=not row.core,
        communities=tuple(
            Community(c["name"], c["url"], c.get("why_join", "")) for c in row.communities
        ),
        courses=tuple(Course(c["title"], c["url"]) for c in row.courses),
        location=row.location,
    )


async def get(db: AsyncSession, slug: str) -> IndustryDefinition | None:
    return await db.get(IndustryDefinition, slug)


async def by_asked(db: AsyncSession, asked: str) -> IndustryDefinition | None:
    return await db.scalar(select(IndustryDefinition).where(IndustryDefinition.asked_as == asked))


async def alias(db: AsyncSession, words: str) -> str | None:
    return await db.scalar(select(IndustryAlias.slug).where(IndustryAlias.words == words))


async def save_alias(db: AsyncSession, *, words: str, slug: str, model: str | None) -> None:
    await db.execute(
        insert(IndustryAlias).values(words=words, slug=slug, model=model).on_conflict_do_nothing()
    )
    await db.commit()


async def seeded(db: AsyncSession, slug: str) -> bool:
    """Whether the industry's one seed has already run."""
    return (
        await db.scalar(
            select(IndustryDefinition.seeded_at.is_not(None)).where(IndustryDefinition.slug == slug)
        )
        is True
    )


async def mark_seeded(db: AsyncSession, slug: str) -> None:
    await db.execute(
        update(IndustryDefinition)
        .where(IndustryDefinition.slug == slug, IndustryDefinition.seeded_at.is_(None))
        .values(seeded_at=func.now())
    )
    await db.commit()


async def resolve(db: AsyncSession, slug: str) -> Industry | None:
    row = await get(db, slug)
    return to_industry(row) if row else None


async def open_industries(db: AsyncSession) -> list[Industry]:
    rows = await db.scalars(
        select(IndustryDefinition)
        .where(IndustryDefinition.open)
        .order_by(IndustryDefinition.core.desc(), IndustryDefinition.created_at)
    )
    return [to_industry(r) for r in rows]


async def core_industries(db: AsyncSession) -> list[Industry]:
    """The ones sorted together in one label scope."""
    rows = await db.scalars(
        select(IndustryDefinition)
        .where(IndustryDefinition.core)
        .order_by(IndustryDefinition.created_at, IndustryDefinition.slug)
    )
    return [to_industry(r) for r in rows]


async def created_today(db: AsyncSession) -> int:
    start = datetime.combine(datetime.now(UTC).date(), time.min, tzinfo=UTC)
    return (
        await db.scalar(
            select(func.count())
            .select_from(IndustryDefinition)
            .where(IndustryDefinition.created_at >= start, ~IndustryDefinition.core)
        )
        or 0
    )


# One lock for every new industry: the day's count and the insert happen
# under it, so two asks at the same moment cannot both pass the limit.
NEW_INDUSTRY_LOCK = 7_301_208_001


async def _same(db: AsyncSession, values: dict[str, Any]) -> IndustryDefinition | None:
    return await by_asked(db, values["asked_as"]) or await get(db, values["slug"])


async def create(
    db: AsyncSession, *, values: dict[str, Any], max_new_per_day: int | None = None
) -> IndustryDefinition | None:
    """A second ask for the same words, at the same moment, gets the first row.
    With `max_new_per_day`, None when today's new industries already reached it."""
    if max_new_per_day is not None:
        await db.execute(select(func.pg_advisory_xact_lock(NEW_INDUSTRY_LOCK)))
        existing = await _same(db, values)
        if existing is not None:
            await db.commit()
            return existing
        if await created_today(db) >= max_new_per_day:
            await db.rollback()
            return None
    await db.execute(insert(IndustryDefinition).values(**values).on_conflict_do_nothing())
    await db.commit()
    row = await _same(db, values)
    assert row is not None
    return row
