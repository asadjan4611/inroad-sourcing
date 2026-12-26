"""The seed of an asked-for industry always reaches a worker that knows it,
and a failed seed never leaves its industry waiting."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

import pytest

from app.jobs.worker import WorkerSettings
from app.pipelines.industry_explore.jobs import seed_industry as seed_job
from tests.industry_explore import core_seed
from tests.industry_explore.test_refresh import sessions  # noqa: F401 (fixture)


def _names(functions: Any) -> set[str]:
    return {getattr(f, "name", None) or f.__name__ for f in functions}


def test_the_local_worker_runs_every_explore_job():
    from scripts.run_dev_worker import build_worker

    local = build_worker(mock_olostep=True)
    explore = {n for n in _names(WorkerSettings.functions) if "industry" in n}
    assert explore == {"seed_industry", "refresh_industry"}
    assert explore <= set(local.functions)
    local_crons = {c.name for c in local.cron_jobs}
    production_crons = {c.name for c in WorkerSettings.cron_jobs if "industr" in c.name}
    assert production_crons and production_crons <= local_crons


class Redis:
    default_queue_name = "arq:test"

    def __init__(self) -> None:
        self.enqueued: list[str] = []

    async def enqueue_job(self, name: str, *args: Any, _job_id: str) -> Any:
        if _job_id == f"seed_industry:{args[0]}":
            return None  # the usual id is taken
        self.enqueued.append(_job_id)
        return object()


def _patch(monkeypatch, *, seeded: set[str], failed: bool, marked: bool = False) -> list[str]:
    started: list[str] = []

    async def is_seeded(db, slug):
        return marked

    monkeypatch.setattr(seed_job.definitions_db, "seeded", is_seeded)

    @asynccontextmanager
    async def no_sessions():
        yield None

    async def seeded_sources(db, *, slug, sources):
        return seeded

    async def failed_before(redis, slug):
        return failed

    async def start_one(redis, slug):
        started.append(slug)

    monkeypatch.setattr(seed_job, "_sessions", no_sessions)
    monkeypatch.setattr(seed_job.companies_db, "seeded_sources", seeded_sources)
    monkeypatch.setattr(seed_job, "_failed_before", failed_before)
    monkeypatch.setattr(seed_job, "start_one", start_one)
    return started


async def test_a_failed_seed_is_queued_again_under_a_new_id(monkeypatch):
    started = _patch(monkeypatch, seeded=set(), failed=True)
    redis = Redis()
    await seed_job.start_seed(redis, "ai-video")
    assert len(redis.enqueued) == 1
    assert redis.enqueued[0].startswith("seed_industry:ai-video:")
    assert started == []


async def test_a_seed_still_queued_is_left_alone(monkeypatch):
    started = _patch(monkeypatch, seeded=set(), failed=False)
    redis = Redis()
    await seed_job.start_seed(redis, "ai-video")
    assert redis.enqueued == [] and started == []


async def test_a_seeded_industry_goes_straight_to_its_build(monkeypatch):
    started = _patch(monkeypatch, seeded={"olostep_industry"}, failed=True)
    redis = Redis()
    await seed_job.start_seed(redis, "ai-video")
    assert redis.enqueued == [] and started == ["ai-video"]


async def test_an_unreadable_earlier_result_counts_as_not_failed():
    class Broken:
        default_queue_name = "arq:test"

        async def get(self, *a: Any, **k: Any) -> Any:
            raise ConnectionError("down")

    assert await seed_job._failed_before(Broken(), "ai-video") is False


async def test_an_industry_marked_seeded_is_never_seeded_again(monkeypatch):
    started = _patch(monkeypatch, seeded=set(), failed=True, marked=True)
    redis = Redis()
    await seed_job.start_seed(redis, "ai-video")
    assert redis.enqueued == [] and started == ["ai-video"]


class FakeWeb:
    """The shared web pool, finding nothing."""

    def __init__(self) -> None:
        self.searches: list[str] = []
        self.closed = False

    async def search(self, query: str) -> list[Any]:
        self.searches.append(query)
        return []

    async def aclose(self) -> None:
        self.closed = True


@pytest.fixture
def seed_on(monkeypatch, sessions):  # noqa: F811
    from app.core.settings import settings

    monkeypatch.setattr(seed_job, "_sessions", sessions)
    monkeypatch.setattr(settings, "industry_explore_enabled", True)
    monkeypatch.setattr(settings, "olostep_collection_enabled", True)
    pools: list[tuple[int, FakeWeb]] = []

    def open_web(redis: Any, budget: Any) -> FakeWeb:
        web = FakeWeb()
        pools.append((budget.max_calls, web))
        return web

    async def no_wikidata(industry: Any, policy: Any) -> list[Any]:
        return []

    monkeypatch.setattr(seed_job.web_access, "open_web", open_web)
    monkeypatch.setattr(seed_job, "wikidata_leads", no_wikidata)
    return pools


async def test_a_seed_that_finds_nothing_is_marked_and_never_paid_again(
    db_session, stored_industries, seed_on
):
    from app.pipelines.industry_explore.db import definitions as definitions_db

    industry = core_seed.BY_SLUG["health-tech"]
    await seed_job.seed(industry)
    [(budget, web)] = seed_on
    assert web.searches and web.closed and budget == len(web.searches)
    assert await definitions_db.seeded(db_session, industry.slug)

    assert await seed_job.seed(industry) == {}
    assert len(seed_on) == 1  # no second pool, no second search


async def test_with_collection_off_the_seed_makes_no_web_call_and_stays_unmarked(
    db_session, stored_industries, seed_on, monkeypatch
):
    from app.core.settings import settings
    from app.pipelines.industry_explore.db import definitions as definitions_db

    monkeypatch.setattr(settings, "olostep_collection_enabled", False)
    industry = core_seed.BY_SLUG["health-tech"]
    report = await seed_job.seed(industry)
    assert seed_on == [] and "olostep_found" not in report
    assert not await definitions_db.seeded(db_session, industry.slug)


async def test_with_explore_off_the_seed_does_nothing(seed_on, monkeypatch):
    from app.core.settings import settings

    monkeypatch.setattr(settings, "industry_explore_enabled", False)
    started: list[str] = []

    async def start_one(redis: Any, slug: str) -> None:
        started.append(slug)

    monkeypatch.setattr(seed_job, "start_one", start_one)
    assert await seed_job.seed(core_seed.BY_SLUG["health-tech"]) == {}
    assert await seed_job.seed_industry({"redis": None}, "health-tech") == {}
    assert seed_on == [] and started == []
