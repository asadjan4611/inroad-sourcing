"""An industry a person asked for: find it among the ones we have, or have
the model define it, store it and start its first build. Also each
industry's build state, for inroad-api to show while it is built."""

from __future__ import annotations

import logging
from typing import Any, Literal

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logging import exception_fields
from app.core.settings import settings
from app.domain.llm import LLMError
from app.pipelines.industry_explore.core import progress
from app.pipelines.industry_explore.core.industry_list import Industry
from app.pipelines.industry_explore.core.policy import DEFAULT_POLICY
from app.pipelines.industry_explore.db import definitions as definitions_db
from app.pipelines.industry_explore.db import refresh as refresh_db
from app.pipelines.industry_explore.jobs.seed_industry import start_seed
from app.pipelines.industry_explore.schemas.answers import DefineAnswer
from app.pipelines.industry_explore.schemas.package import IndustryRequestOut, IndustryStatusOut
from app.pipelines.industry_explore.shared.model_calls import ModelStep
from app.pipelines.industry_explore.steps.define.prompt import system_prompt
from app.pipelines.industry_explore.steps.define.rules import (
    asked_key,
    clean_location,
    close_matches,
    definition_from,
    exact_match,
    slugify,
)
from app.pipelines.industry_explore.steps.publish.rules import TOO_FEW_COMPANIES

logger = logging.getLogger(__name__)

# New industries defined per day across every person: each costs one define
# call and a build of up to max_sort_calls sort calls.
MAX_NEW_PER_DAY = 20


def define_model() -> ModelStep:
    policy = DEFAULT_POLICY
    # Two calls: a rate-limited first try is waited out and tried once more.
    return ModelStep(
        "define",
        max_calls=2,
        max_input_bytes=policy.primer_max_input_bytes,
        max_output_tokens=policy.primer_max_output_tokens,
        rate_limit_wait=policy.rate_limit_wait_seconds,
    )


async def _existing(redis: Any, slug: str, name: str, *, custom: bool) -> IndustryRequestOut:
    if custom:
        await start_seed(redis, slug)
    return IndustryRequestOut(status="existing", slug=slug, name=name)


def _matched(key: str, slug: str, via: str) -> None:
    logger.info(
        "industry_request.matched",
        extra={"extra_fields": {"industry": slug, "via": via, "words": len(key.split())}},
    )


async def _resolve(
    db: AsyncSession,
    key: str,
    known: list[Industry],
    model: ModelStep | None,
    *,
    allow_new: bool,
) -> Industry | dict[str, Any] | IndustryRequestOut:
    """The industry the words name, in this order: the same words as one we
    have (no model call); words the model matched before; words someone asked
    before; else the model, told which ones share a word. Its match is saved.
    A dict is a new definition, not stored yet. The model is asked only when
    a new industry could still be made, so a refused ask costs nothing."""
    hit = exact_match(key, known)
    if hit is not None:
        _matched(key, hit.slug, "words")
        return hit
    by_slug = {i.slug: i for i in known}
    saved = await definitions_db.alias(db, key)
    if saved in by_slug:
        _matched(key, saved, "saved_answer")
        return by_slug[saved]
    row = await definitions_db.by_asked(db, key)
    if row is not None and row.location is None:
        _matched(key, row.slug, "asked_before")
        return definitions_db.to_industry(row)
    refused = await _room(db, allow_new)
    if refused is not None:
        return refused
    model = model or define_model()
    if not model.available:
        return IndustryRequestOut(status="unavailable")
    try:
        answer = await model.ask(
            system_prompt=system_prompt(known, close_matches(key, known)),
            source_data=key.replace("&", " and "),
            schema=DefineAnswer,
        )
    except LLMError as exc:
        logger.warning(
            "industry_request.define_failed", extra={"extra_fields": exception_fields(exc)}
        )
        return IndustryRequestOut(status="unavailable")
    defined = definition_from(answer, asked=key, known=known, model=model.model)
    if defined.same_as in by_slug:
        await definitions_db.save_alias(db, words=key, slug=defined.same_as, model=model.model)
        _matched(key, defined.same_as, "model")
        return by_slug[defined.same_as]
    if defined.values is None:
        return IndustryRequestOut(status="not_an_industry")
    return defined.values


async def _room(db: AsyncSession, allow_new: bool) -> IndustryRequestOut | None:
    """A first, cheap check before any model call. The count is checked
    again under a lock when the row is written (definitions_db.create)."""
    if not allow_new:
        return IndustryRequestOut(status="not_found")
    if await definitions_db.created_today(db) >= MAX_NEW_PER_DAY:
        return IndustryRequestOut(status="daily_limit")
    return None


async def request_industry(
    db: AsyncSession,
    *,
    words: str,
    redis: Any,
    location: str | None = None,
    allow_new: bool = True,
    model: ModelStep | None = None,
) -> IndustryRequestOut:
    if not settings.industry_explore_enabled:
        # Off: no model call, nothing stored, nothing queued.
        return IndustryRequestOut(status="unavailable")
    key = asked_key(words)
    if key is None:
        return IndustryRequestOut(status="not_an_industry")
    place = clean_location(location)
    if place is not None:
        return await _in_place(
            db, key=key, place=place, redis=redis, allow_new=allow_new, model=model
        )
    known = [i for i in await definitions_db.open_industries(db) if i.location is None]
    found = await _resolve(db, key, known, model, allow_new=allow_new)
    if isinstance(found, IndustryRequestOut):
        return found
    if isinstance(found, Industry):
        return await _existing(redis, found.slug, found.name, custom=found.custom)
    row = await definitions_db.create(db, values=found, max_new_per_day=MAX_NEW_PER_DAY)
    if row is None:
        return IndustryRequestOut(status="daily_limit")
    await start_seed(redis, row.slug)
    logger.info("industry_request.defined", extra={"extra_fields": {"industry": row.slug}})
    return IndustryRequestOut(status="created", slug=row.slug, name=row.name)


async def _in_place(
    db: AsyncSession,
    *,
    key: str,
    place: str,
    redis: Any,
    allow_new: bool,
    model: ModelStep | None,
) -> IndustryRequestOut:
    """An industry in one country or region is its own build: its searches
    name the place and it reads only what they found."""
    asked_as = f"{key} in {place.lower()}"
    asked = await definitions_db.by_asked(db, asked_as)
    if asked is not None:
        return await _existing(redis, asked.slug, asked.name, custom=True)
    known = [i for i in await definitions_db.open_industries(db) if i.location is None]
    base = await _resolve(db, key, known, model, allow_new=allow_new)
    if isinstance(base, IndustryRequestOut):
        return base
    refused = await _room(db, allow_new)
    if refused is not None:
        return refused
    if isinstance(base, Industry):
        values: dict[str, Any] = {
            "name": base.name,
            "blurb": base.blurb,
            "sub_industries": [{"slug": s.slug, "name": s.name} for s in base.sub_industries],
            "hint_words": list(base.hint_words),
            "model": None,
        }
    else:
        values = dict(base)
    name = f"{values['name']} in {place}"
    values |= {
        "slug": slugify(f"{values['name']} {place}"),
        "name": name,
        "asked_as": asked_as,
        "location": place,
    }
    row = await definitions_db.create(db, values=values, max_new_per_day=MAX_NEW_PER_DAY)
    if row is None:
        return IndustryRequestOut(status="daily_limit")
    await start_seed(redis, row.slug)
    logger.info("industry_request.defined", extra={"extra_fields": {"industry": row.slug}})
    return IndustryRequestOut(status="created", slug=row.slug, name=row.name)


async def industry_status(db: AsyncSession, *, slug: str, redis: Any = None) -> IndustryStatusOut:
    industry = await definitions_db.resolve(db, slug)
    if industry is None:
        return IndustryStatusOut(slug=slug, name=None, state="unknown")
    published = await refresh_db.latest_published(db, industry_slug=slug)
    if published is not None:
        return IndustryStatusOut(
            slug=slug,
            name=industry.name,
            state="published",
            version=published.version,
            companies=(published.totals or {}).get("companies"),
        )
    last = await refresh_db.latest(db, industry_slug=slug)
    state: Literal["building", "collecting", "failed"]
    if last is None or last.status in ("pending", "running"):
        state = "building"
    elif last.status == "failed":
        state = "failed"
    elif last.hold_reason == TOO_FEW_COMPANIES:
        state = "collecting"
    else:
        # Held because a total dropped: the last published version still shows.
        state = "failed" if industry.custom else "building"
    return IndustryStatusOut(
        slug=slug,
        name=industry.name,
        state=state,
        companies=(last.totals or {}).get("companies") if last else None,
        progress=await progress.read(redis, slug) if state == "building" and redis else None,
    )
