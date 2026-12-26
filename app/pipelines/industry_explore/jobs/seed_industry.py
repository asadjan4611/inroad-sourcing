"""Seeds an industry a person asked for, once: web searches and Wikidata's
industry field give the first companies, stored as leads like any source's.
Then today's refresh is started, which reads, sorts and publishes them. No
model here; one source failing costs only its leads. Nothing runs while
INDUSTRY_EXPLORE_ENABLED is off. Searches go through the shared web pool
(OLOSTEP_COLLECTION_ENABLED, each provider's daily cap and breaker, one
WebCallBudget for the seed), and a seed that ran is marked on its industry,
so it is never paid for twice, even when it found nothing."""

from __future__ import annotations

import logging
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any

from arq.jobs import Job

from app.core.logging import exception_fields
from app.core.settings import settings
from app.domain.budget import JobBoardBudget
from app.domain.register_discovery import RegisterEntry, RegisterSource
from app.domain.web_provider import SearchHit, WebBudgetExceeded, WebCallBudget, WebError
from app.jobs.register_common import API_POLICY, store_entries
from app.net import web_access
from app.net.fetcher import SafeFetcher
from app.net.web_access import WebAccess
from app.pipelines.industry_explore.core import progress
from app.pipelines.industry_explore.core.industry_list import Industry
from app.pipelines.industry_explore.core.policy import IndustryRefreshPolicy
from app.pipelines.industry_explore.db import companies as companies_db
from app.pipelines.industry_explore.db import definitions as definitions_db
from app.pipelines.industry_explore.db import news_hits as news_db
from app.pipelines.industry_explore.jobs.refresh_industries import _sessions, start_one
from app.pipelines.industry_explore.steps.seed import news, rules

logger = logging.getLogger(__name__)

JOB_NAME = "seed_industry"
SEED_SOURCES = {
    "olostep": RegisterSource.OLOSTEP_INDUSTRY,
    "wikidata": RegisterSource.WIKIDATA_INDUSTRY,
}
SEED_TIMEOUT_SECONDS = 600


Report = Callable[..., Awaitable[None]]


async def _quiet(**_: int) -> None:
    return None


def open_web(redis: Any, calls: int) -> WebAccess | None:
    """The shared web pool for one seed, or None while collection is off or
    no provider has a key. Looked up at call time so tests can swap it."""
    if not settings.olostep_collection_enabled or calls <= 0:
        return None
    return web_access.open_web(redis, WebCallBudget(calls))


async def olostep_leads(
    industry: Industry, policy: IndustryRefreshPolicy, web: WebAccess, report: Report = _quiet
) -> list[RegisterEntry]:
    queries = rules.search_queries(industry, limit=policy.seed_max_searches)
    results: list[tuple[str, list[SearchHit]]] = []
    for done, query in enumerate(queries):
        await report(
            searches_done=done,
            searches_total=len(queries),
            found_search=len(rules.leads_from_hits(industry, results)),
        )
        try:
            results.append((query, await web.search(query)))
        except WebBudgetExceeded:
            break
        except WebError as exc:
            logger.warning(
                "industry_seed.search_failed",
                extra={"extra_fields": {"industry": industry.slug, **exception_fields(exc)}},
            )
    return rules.leads_from_hits(industry, results)


async def news_hits(
    industry: Industry, web: WebAccess, report: Report = _quiet
) -> list[news.NewsHit]:
    """Public news about the industry's funding, launches and hiring, once."""
    today = datetime.now(UTC).date()
    queries = news.news_queries(industry, today)
    found: dict[str, news.NewsHit] = {}
    for done, (kind, query) in enumerate(queries):
        await report(news_done=done, news_total=len(queries), news_found=len(found))
        try:
            hits = await web.search(query)
        except WebBudgetExceeded:
            break
        except WebError as exc:
            logger.warning(
                "industry_seed.news_search_failed",
                extra={"extra_fields": {"industry": industry.slug, **exception_fields(exc)}},
            )
            continue
        for hit in hits:
            item = news.hit_from(kind, query, hit, today)
            if item is not None:
                found.setdefault(item.url, item)
    return list(found.values())


async def wikidata_leads(industry: Industry, policy: IndustryRefreshPolicy) -> list[RegisterEntry]:
    words = rules.industry_words(industry)
    if not words:
        return []
    fetcher = SafeFetcher(API_POLICY)
    try:
        response = await fetcher.fetch(
            rules.wikidata_url(words, limit=policy.seed_wikidata_limit, country=industry.location),
            budget=JobBoardBudget(API_POLICY),
            allowed_hosts=frozenset({rules.QLEVER_HOST}),
        )
        if not response.is_success:
            return []
        return rules.leads_from_wikidata(industry, response.body)
    except Exception as exc:  # noqa: BLE001 - one source never stops the seed
        logger.warning(
            "industry_seed.wikidata_failed",
            extra={"extra_fields": {"industry": industry.slug, **exception_fields(exc)}},
        )
        return []
    finally:
        await fetcher.aclose()


async def seed(
    industry: Industry, policy: IndustryRefreshPolicy | None = None, redis: Any = None
) -> dict[str, int]:
    policy = policy or IndustryRefreshPolicy()
    if not settings.industry_explore_enabled:
        return {}
    async with _sessions() as db:
        if await definitions_db.seeded(db, industry.slug):
            return {}  # seeded once already: never paid for twice
        done = await companies_db.seeded_sources(
            db, slug=industry.slug, sources=[s.value for s in SEED_SOURCES.values()]
        )
        has_news = await news_db.count(db, slug=industry.slug) > 0
    found: dict[str, list[RegisterEntry]] = {}
    counts: dict[str, int] = {}

    async def tell(**now: int) -> None:
        counts.update(now)
        if redis is not None:
            await progress.write(
                redis, industry.slug, progress.IndustryProgress(step="search", **counts)
            )

    searches = 0 if SEED_SOURCES["olostep"].value in done else policy.seed_max_searches
    news_searches = 0 if has_news else len(news.news_queries(industry, datetime.now(UTC).date()))
    web = open_web(redis, searches + news_searches)
    stored_news = 0
    try:
        for name, source in SEED_SOURCES.items():
            if source.value in done:
                continue  # seeded once already: never paid for twice
            if name == "olostep":
                if web is None:
                    continue
                found[name] = await olostep_leads(industry, policy, web, tell)
                await tell(searches_done=counts.get("searches_total", 0),
                             found_search=len(found[name]))  # fmt: skip
            else:
                await tell()
                found[name] = await wikidata_leads(industry, policy)
                await tell(found_wikidata=len(found[name]))
        if web is not None and not has_news:
            items = await news_hits(industry, web, tell)
            async with _sessions() as db:
                stored_news = await news_db.store(db, slug=industry.slug, hits=items)
            await tell(news_found=stored_news)
    finally:
        if web is not None:
            await web.aclose()
    report: dict[str, int] = {"news_stored": stored_news}
    for name, entries in found.items():
        report[f"{name}_found"] = len(entries)
        report[f"{name}_stored"] = await store_entries(entries) if entries else 0
    if web is not None:
        # Marked only once the paid searches could run: with the pool off,
        # a later seed may still search.
        async with _sessions() as db:
            await definitions_db.mark_seeded(db, industry.slug)
    logger.info("industry_seed.done", extra={"extra_fields": {"industry": industry.slug, **report}})
    return report


async def seed_industry(ctx: dict[str, Any], slug: str) -> dict[str, int]:
    if not settings.industry_explore_enabled:
        return {}
    async with _sessions() as db:
        industry = await definitions_db.resolve(db, slug)
    if industry is None:
        return {}
    try:
        return await seed(industry, redis=ctx.get("redis"))
    finally:
        await start_one(ctx["redis"], slug)


async def start_seed(redis: Any, slug: str) -> None:
    """Queues the one seed of a new industry; its refresh follows. With the
    queue down, the refresh is started on its own so the industry still builds.
    An industry already seeded goes straight to its build."""
    async with _sessions() as db:
        already = await definitions_db.seeded(db, slug)
    if already:
        await start_one(redis, slug)
        return
    try:
        job = await redis.enqueue_job(JOB_NAME, slug, _job_id=f"{JOB_NAME}:{slug}")
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "industry_seed.enqueue_failed",
            extra={"extra_fields": {"industry": slug, **exception_fields(exc)}},
        )
        await start_one(redis, slug)
        return
    if job is None:
        # Its id is taken: queued now (the seed starts the build itself) or done before.
        async with _sessions() as db:
            done = await companies_db.seeded_sources(
                db, slug=slug, sources=[s.value for s in SEED_SOURCES.values()]
            )
        if done:
            await start_one(redis, slug)
        elif await _failed_before(redis, slug):
            # A failed seed keeps its id until arq drops the result; without a
            # new id the industry would wait on a seed that never comes.
            await redis.enqueue_job(JOB_NAME, slug, _job_id=f"{JOB_NAME}:{slug}:{int(time.time())}")
            logger.warning("industry_seed.requeued", extra={"extra_fields": {"industry": slug}})


async def _failed_before(redis: Any, slug: str) -> bool:
    """Whether the seed under the usual id already ran and failed."""
    try:
        info = await Job(
            f"{JOB_NAME}:{slug}", redis, _queue_name=redis.default_queue_name
        ).result_info()
    except Exception:  # noqa: BLE001 - unknown means leave it as it is
        return False
    return info is not None and not info.success
