"""Explore end to end against the test database: register leads in, a
checked package out, the claim/publish/approve rules, and the read side.
The model is a fake; nothing touches the network."""

from __future__ import annotations

import re
from contextlib import asynccontextmanager
from datetime import date, timedelta

import pytest
from sqlalchemy import select, update

from app.core.errors import AppError
from app.models.register_discovery import RegisterDiscovery
from app.pipelines.industry_explore.api import service
from app.pipelines.industry_explore.core.policy import IndustryRefreshPolicy, RefreshErrorCode
from app.pipelines.industry_explore.core.runner import IndustryRefreshPipeline
from app.pipelines.industry_explore.core.state import RefreshState
from app.pipelines.industry_explore.core.steps import default_stages
from app.pipelines.industry_explore.db import refresh as refresh_db
from app.pipelines.industry_explore.jobs import refresh_industries as job
from app.pipelines.industry_explore.models.industry_company import (
    IndustryCompanyRaw,
    IndustryLabel,
)
from app.pipelines.industry_explore.schemas.answers import (
    ApproachGroup,
    PrimerAnswer,
    PrimerSectionAnswer,
    PrimerSentenceAnswer,
    ProblemGroup,
    ProblemsAnswer,
    SortAnswer,
    SortLabel,
)
from app.pipelines.industry_explore.shared.model_calls import ModelStep
from tests.fake_llm_provider import FakeStructuredLLMProvider
from tests.industry_explore import core_seed

CLIMATE = core_seed.BY_SLUG["climate-tech"]
POLICY = IndustryRefreshPolicy()
TODAY = date(2026, 12, 15)
COMPANIES = {
    "volt.io": ("Volt", "Volt builds batteries for solar farms."),
    "gridly.io": ("Gridly", "Gridly makes software that plans the power grid for renewables."),
    "cool.io": ("Cool", "Cool stores solar energy as heat for factories."),
    "fizz.io": ("Fizz", "Fizz makes sustainable energy drinks in recycled cans."),
}


@pytest.fixture
def sessions(db_session):
    @asynccontextmanager
    async def open_session():
        yield db_session

    return open_session


async def seed(db_session):
    for domain, (name, text) in COMPANIES.items():
        db_session.add(
            RegisterDiscovery(
                source="yc_directory",
                external_id=domain,
                company_name=name,
                country="US",
                industry_hint="Climate; Energy",
                domain=domain,
                raw_data={"one_liner": text, "tags": ["Climate"]},
            )
        )
    db_session.add(
        RegisterDiscovery(
            source="yc_directory",
            external_id="nodomain",
            company_name="No Site",
            country="US",
            industry_hint="Climate",
            raw_data={"one_liner": "Solar for everyone."},
        )
    )
    await db_session.commit()


def fake_model() -> FakeStructuredLLMProvider:
    def handler(system_prompt, source_data, schema):
        if schema is SortAnswer:
            labels = []
            for number, domain in re.findall(r"^(\d+)\. \w+ \(([\w.]+)\)$", source_data, re.M):
                name, text = COMPANIES[domain]
                if domain == "fizz.io":
                    labels.append(SortLabel(number=int(number), industry=None))
                    continue
                labels.append(
                    SortLabel(
                        number=int(number),
                        industry="climate-tech",
                        sub_industry="energy-storage" if domain != "gridly.io" else "grid-software",
                        problem="Storing renewable energy is hard"
                        if domain != "gridly.io"
                        else "Planning the grid is slow",
                        one_line=text,
                        quote=text.split(" ", 1)[1].rstrip("."),
                    )
                )
            return SortAnswer(labels=labels)
        if schema is ProblemsAnswer:
            numbers = {
                name: int(n) for n, name in re.findall(r"^(\d+)\. (\w+):", source_data, re.M)
            }
            return ProblemsAnswer(
                problems=[
                    ProblemGroup(
                        title="Storing renewable energy",
                        summary="Sun and wind come and go.",
                        approaches=[
                            ApproachGroup(name="Batteries", numbers=[numbers["Volt"]]),
                            ApproachGroup(name="Heat storage", numbers=[numbers["Cool"]]),
                        ],
                    )
                ],
                unclear=[numbers["Gridly"]],
                summary="Inroad knows 3 companies.",
            )
        if schema is PrimerAnswer:
            return PrimerAnswer(
                sections=[
                    PrimerSectionAnswer(
                        heading="Why it matters",
                        sentences=[PrimerSentenceAnswer(text="It is growing.", sources=[1, 2, 3])],
                    )
                ]
            )
        return schema()

    return FakeStructuredLLMProvider(handler=handler)


def steps(llm):
    def step(name):
        return ModelStep(
            name, max_calls=5, max_input_bytes=60_000, max_output_tokens=1000,
            rate_limit_wait=0, llm=llm,
        )  # fmt: skip

    return step("sort"), step("problems"), step("primer")


async def run(sessions, llm, *, previous=None, previous_totals=None, policy=POLICY):
    sort, problems, primer = steps(llm)
    state = RefreshState(industry=CLIMATE, policy=policy, run_date=TODAY, previous=previous)
    pipeline = IndustryRefreshPipeline(
        default_stages(
            sessions=sessions,
            sites=None,
            sort=sort,
            problems=problems,
            primer=primer,
            previous_totals=previous_totals,
        ),
        meters=[sort, problems, primer],
    )
    return await pipeline.run(state)


async def test_a_refresh_builds_a_checked_package(db_session, stored_industries, sessions):
    await seed(db_session)
    llm = fake_model()
    state = await run(sessions, llm, policy=IndustryRefreshPolicy(primer_min_sources=1))

    assert state.candidates_seen == 4
    package = state.package
    assert package is not None
    assert sorted(c.domain for c in package.companies) == ["cool.io", "gridly.io", "volt.io"]
    assert package.counts.companies == 3
    # Without a funding or job index the counts say "not known yet", not 0.
    assert package.counts.funding_rounds_12m is None
    assert package.counts.hiring_posts_90d is None
    placed = sorted(d for p in package.problems for d in p.domains)
    assert placed == ["cool.io", "gridly.io", "volt.io"]
    assert [p.kind for p in package.problems] == ["other", "unknown"]
    assert package.summary == "Inroad knows 3 companies."
    assert package.primer.status == "ready"
    assert state.publish is False and state.hold_reason == "too_few_companies"
    assert state.usage["sort_llm_calls"] == 0  # the fake keeps no budget
    labels = await db_session.get(IndustryLabel, ("fizz.io", "core"))
    assert labels is not None and labels.verdict == "none"


async def test_unchanged_companies_are_not_sorted_again(db_session, sessions):
    await seed(db_session)
    first = await run(sessions, fake_model())
    llm = fake_model()
    second = await run(sessions, llm, previous=first.package, previous_totals=first.totals)
    assert [call[2] for call in llm.calls if call[2] is SortAnswer] == []
    assert [call[2] for call in llm.calls if call[2] is ProblemsAnswer] == []
    assert second.publish is True
    slugs = [p.slug for p in second.package.problems]
    assert slugs == [p.slug for p in first.package.problems]


async def test_with_no_model_the_refresh_still_publishes_what_it_knows(db_session, sessions):
    await seed(db_session)
    sort, problems, primer = steps(None)
    for step in (sort, problems, primer):
        step.llm = None
    state = RefreshState(industry=CLIMATE, policy=POLICY, run_date=TODAY)
    pipeline = IndustryRefreshPipeline(
        default_stages(
            sessions=sessions, sites=None, sort=sort, problems=problems, primer=primer,
            previous_totals=None,
        )
    )  # fmt: skip
    await pipeline.run(state)
    assert state.package is not None and state.package.companies == []
    assert state.package.primer.status == "not_ready"
    assert any("No model" in note for note in state.notes)


async def test_claim_publish_approve_and_read(db_session):
    row, created = await refresh_db.create_or_get(
        db_session, industry_slug="climate-tech", run_date=TODAY
    )
    again, created_again = await refresh_db.create_or_get(
        db_session, industry_slug="climate-tech", run_date=TODAY
    )
    assert created and not created_again and again.id == row.id

    claim = await refresh_db.claim(
        db_session, refresh_id=row.id, ttl=timedelta(minutes=5), max_attempts=3
    )
    assert claim is not None and claim.attempt == 1
    assert (
        await refresh_db.claim(
            db_session, refresh_id=row.id, ttl=timedelta(minutes=5), max_attempts=3
        )
        is None
    )
    state = await run_package(db_session)
    totals = state.totals
    assert await refresh_db.complete(
        db_session, claim=claim, result=state.package.model_dump(mode="json"),
        totals=totals, publish=False, hold_reason="first_version",
    )  # fmt: skip
    # Held: nothing to read yet.
    assert (await service.list_industries(db_session)).industries == []
    with pytest.raises(AppError):
        await service.get_industry(db_session, slug="climate-tech")

    assert await refresh_db.approve(db_session, refresh_id=row.id) == 1
    assert await refresh_db.approve(db_session, refresh_id=row.id) is None
    listed = (await service.list_industries(db_session)).industries
    assert [(i.slug, i.version) for i in listed] == [("climate-tech", 1)]
    detail = await service.get_industry(db_session, slug="climate-tech")
    assert detail.package.slug == "climate-tech"

    tomorrow, _ = await refresh_db.create_or_get(
        db_session, industry_slug="climate-tech", run_date=TODAY + timedelta(days=1)
    )
    claim2 = await refresh_db.claim(
        db_session, refresh_id=tomorrow.id, ttl=timedelta(minutes=5), max_attempts=3
    )
    assert await refresh_db.complete(
        db_session, claim=claim2, result=state.package.model_dump(mode="json"),
        totals=totals, publish=True, hold_reason=None,
    )  # fmt: skip
    assert (await service.get_industry(db_session, slug="climate-tech")).version == 2


async def run_package(db_session):
    @asynccontextmanager
    async def sessions():
        yield db_session

    await seed(db_session)
    return await run(sessions, fake_model())


async def test_a_lost_claim_writes_nothing(db_session):
    row, _ = await refresh_db.create_or_get(
        db_session, industry_slug="climate-tech", run_date=TODAY
    )
    claim = await refresh_db.claim(
        db_session, refresh_id=row.id, ttl=timedelta(minutes=5), max_attempts=3
    )
    assert await refresh_db.fail(db_session, claim=claim, code=RefreshErrorCode.ABANDONED)
    assert not await refresh_db.complete(
        db_session, claim=claim, result={}, totals={}, publish=True, hold_reason=None
    )
    await db_session.refresh(row)
    assert row.status == "failed" and row.version is None


async def test_the_job_does_nothing_while_explore_is_off(db_session, monkeypatch):
    @asynccontextmanager
    async def sessions():
        yield db_session

    monkeypatch.setattr(job, "_sessions", sessions)
    monkeypatch.setattr(job.settings, "industry_explore_enabled", False)
    row, _ = await refresh_db.create_or_get(
        db_session, industry_slug="climate-tech", run_date=TODAY
    )
    await job.refresh_industry({}, str(row.id))
    await db_session.refresh(row)
    assert row.status == "failed" and row.error_code == "industry_explore_disabled"

    class Redis:
        jobs: list[str] = []

        async def enqueue_job(self, *args, **kwargs):
            self.jobs.append(kwargs["_job_id"])

    await job.start_industry_refreshes({"redis": Redis()})
    assert Redis.jobs == []


async def test_people_come_from_yc_pages_and_investor_portfolios(
    db_session, stored_industries, sessions, monkeypatch
):
    from datetime import UTC, datetime

    from pydantic import SecretStr

    from app.core.settings import settings
    from app.models.portfolio import PortfolioEntry
    from tests.people_helpers import TEST_KEY_V1, b64

    # YC names pass the suppression check, which needs the keyring.
    monkeypatch.setattr(
        settings, "people_suppression_keys", SecretStr(f"1:active:{b64(TEST_KEY_V1)}")
    )
    await seed(db_session)
    volt = await db_session.scalar(
        select(RegisterDiscovery).where(RegisterDiscovery.external_id == "volt.io")
    )
    volt.raw_data = {
        **volt.raw_data,
        "yc_url": "https://www.ycombinator.com/companies/volt",
        "founders": [{"name": "Ada Volt", "role": "CEO"}, {"name": "Ada  Volt", "role": "CEO"}],
    }
    now = datetime.now(UTC)
    for domain in ("volt.io", "cool.io", "fizz.io"):
        db_session.add(
            PortfolioEntry(
                investor_slug="kima", domain=domain, url=f"https://{domain}",
                baseline=True, first_seen_at=now, last_seen_at=now,
            )
        )  # fmt: skip
    await db_session.commit()

    state = await run(sessions, fake_model())
    people = {p.name: p for p in state.package.people}
    assert people["Ada Volt"].kind == "founder" and people["Ada Volt"].source == "yc"
    assert people["Ada Volt"].source_url == "https://www.ycombinator.com/companies/volt"
    investor = people["Kima Ventures"]
    assert investor.kind == "investor" and investor.source == "portfolio"
    # fizz.io is not climate tech, so it is not one of the backed companies.
    assert investor.backs == ["cool.io", "volt.io"]
    assert "2 climate tech companies: Cool, Volt" in investor.why
    assert sum(p.name == "Ada Volt" for p in state.package.people) == 1


async def test_a_company_only_in_the_company_file_waits_for_its_site(
    db_session, stored_industries, sessions
):
    db_session.add(
        RegisterDiscovery(
            source="company_dataset",
            external_id="file.io",
            company_name="Filed",
            country="US",
            industry_hint="Climate",
            domain="file.io",
            raw_data={"description": "Filed builds batteries for solar farms."},
        )
    )
    await db_session.commit()
    COMPANIES["file.io"] = ("Filed", "Filed builds batteries for solar farms.")
    try:
        state = await run(sessions, fake_model())
        assert [c.domain for c in state.package.companies] == []
        await db_session.execute(
            update(IndustryCompanyRaw)
            .where(IndustryCompanyRaw.domain == "file.io")
            .values(site_status="ok")
        )
        await db_session.commit()
        state = await run(sessions, fake_model())
        assert [c.domain for c in state.package.companies] == ["file.io"]
    finally:
        del COMPANIES["file.io"]


async def test_old_packages_are_pruned_and_the_list_reads_no_package(db_session):
    from datetime import UTC, datetime

    from app.pipelines.industry_explore.models.industry_refresh import IndustryRefresh

    start = datetime(2026, 12, 1, tzinfo=UTC)
    rows = []
    for day in range(6):
        held = day in (1, 4)
        rows.append(
            IndustryRefresh(
                industry_slug="climate-tech", run_date=TODAY + timedelta(days=day),
                status="completed", result={"name": "Climate tech", "day": day},
                totals={"companies": 20 + day}, completed_at=start + timedelta(days=day),
                publish_state="held" if held else "published",
                hold_reason="companies_dropped:20->5" if held else None,
                version=None if held else day + 1,
                published_at=None if held else start + timedelta(days=day),
            )
        )  # fmt: skip
    db_session.add_all(rows)
    await db_session.commit()

    assert (
        await refresh_db.held_for_drop_since(
            db_session, industry_slug="climate-tech", since=start + timedelta(days=2)
        )
        == 1
    )
    assert await refresh_db.prune_packages(db_session, industry_slug="climate-tech", keep=2) == 3
    for row in rows:
        await db_session.refresh(row)
    kept = sorted(row.result["day"] for row in rows if row.result is not None)
    assert kept == [3, 4, 5]  # two newest versions and the newest held one
    assert all(row.totals for row in rows)

    [listed] = (await service.list_industries(db_session)).industries
    assert (listed.slug, listed.name, listed.version, listed.totals.companies) == (
        "climate-tech", "Climate tech", 6, 25,
    )  # fmt: skip
