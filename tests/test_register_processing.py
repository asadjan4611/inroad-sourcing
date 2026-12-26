"""Register lead processing: name search to a verified domain, then research.
No real network: the search is a fake and the sites are a mock transport."""

from __future__ import annotations

import uuid

import httpx
import pytest

from app.core.settings import settings
from app.db import register_discoveries as register_db
from app.discovery import register_domain
from app.domain.olostep import OlostepAuthError, OlostepUnavailable, SearchHit
from app.domain.register_discovery import RegisterEntry
from app.domain.register_processing import Lead, RegisterProcessingPolicy
from app.jobs import register_processing as job
from app.jobs import worker
from app.jobs.register_common import API_POLICY
from app.net.fetcher import SafeFetcher
from app.services import register_processing as service
from tests.mock_transport import StreamingMockTransport, streaming_response

HTML = {"content-type": "text/html"}


def _page(body: str) -> str:
    return f"<html><body><p>{body}</p></body></html>"


REAL = _page(
    "Acme Robotics builds warehouse robots for logistics teams across Europe today. "
    "Read our customer stories."
)
PARKED = _page("This domain is for sale. Buy this domain today from our broker partner now.")
OTHER = _page("Welcome to a completely different business that sells garden furniture online.")


class FakeSearch:
    def __init__(self, hits=None, error: Exception | None = None) -> None:
        self.hits = hits or {}
        self.error = error
        self.queries: list[str] = []

    async def search(self, query: str) -> list[SearchHit]:
        self.queries.append(query)
        if self.error is not None:
            raise self.error
        return next((h for name, h in self.hits.items() if name in query), [])


def _hits(*urls: str) -> list[SearchHit]:
    return [SearchHit(url=u, title=None, description=None) for u in urls]


def _fetcher(sites: dict[str, str], seen: list[str] | None = None) -> SafeFetcher:
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request.url.host)
        body = sites.get(request.url.host)
        if body is None:
            return streaming_response(404, content=b"missing", headers=HTML)
        return streaming_response(200, content=body.encode(), headers=HTML)

    return SafeFetcher(API_POLICY, transport=StreamingMockTransport(handler))


class Recorder:
    def __init__(self, fail_research_for: set[str] | None = None) -> None:
        self.marked: dict[uuid.UUID, str | None] = {}
        self.researched: list[str] = []
        self.fail_for = fail_research_for or set()

    async def mark(self, lead: Lead, domain: str | None) -> None:
        self.marked[lead.id] = domain

    async def research(self, lead: Lead, domain: str) -> None:
        if domain in self.fail_for:
            raise RuntimeError("redis down")
        self.researched.append(domain)


def _lead(name: str, country: str = "GB") -> Lead:
    return Lead(id=uuid.uuid4(), name=name, country=country)


async def _run(leads, search, fetcher, rec, **policy):
    return await service.run(
        leads,
        search=search,
        fetcher=fetcher,
        fetch_policy=API_POLICY,
        policy=RegisterProcessingPolicy(**policy),
        mark=rec.mark,
        research=rec.research,
    )


async def test_a_verified_domain_is_stored_and_researched():
    lead, rec = _lead("Acme Robotics Ltd"), Recorder()
    search = FakeSearch({"Acme": _hits("https://acmerobotics.com/about")})
    outcome = await _run([lead], search, _fetcher({"acmerobotics.com": REAL}), rec)
    assert rec.marked == {lead.id: "acmerobotics.com"}
    assert rec.researched == ["acmerobotics.com"]
    assert outcome.counts == {"research_started": 1}
    assert search.queries == ['"Acme Robotics Ltd" official website']


async def test_skip_research_stores_the_domain_only():
    lead, rec = _lead("Acme Robotics"), Recorder()
    search = FakeSearch({"Acme": _hits("https://acmerobotics.com/")})
    outcome = await _run(
        [lead], search, _fetcher({"acmerobotics.com": REAL}), rec, skip_research=True
    )
    assert rec.marked == {lead.id: "acmerobotics.com"} and rec.researched == []
    assert outcome.counts == {"domain_found": 1}


async def test_aggregators_and_namesakes_are_never_chosen():
    lead, rec = _lead("Acme Robotics"), Recorder()
    hits = _hits(
        "https://www.linkedin.com/company/acme-robotics",
        "https://www.crunchbase.com/organization/acme-robotics",
        "https://gardenfurniture.com/",
    )
    sites = {"gardenfurniture.com": OTHER}
    outcome = await _run([lead], FakeSearch({"Acme": hits}), _fetcher(sites), rec)
    assert rec.marked == {lead.id: None} and rec.researched == []
    assert outcome.counts == {"no_domain": 1}


async def test_a_parked_site_is_rejected():
    lead, rec = _lead("Acme Robotics"), Recorder()
    search = FakeSearch({"Acme": _hits("https://acmerobotics.com/")})
    await _run([lead], search, _fetcher({"acmerobotics.com": PARKED}), rec)
    assert rec.marked == {lead.id: None}


async def test_a_site_that_does_not_name_the_company_is_rejected():
    lead, rec = _lead("Acme Robotics"), Recorder()
    search = FakeSearch({"Acme": _hits("https://acmerobotics.com/")})
    await _run([lead], search, _fetcher({"acmerobotics.com": OTHER}), rec)
    assert rec.marked == {lead.id: None}


async def test_an_unreachable_site_is_rejected():
    lead, rec = _lead("Acme Robotics"), Recorder()
    search = FakeSearch({"Acme": _hits("https://acmerobotics.com/")})
    await _run([lead], search, _fetcher({}), rec)
    assert rec.marked == {lead.id: None}


async def test_no_search_results_closes_the_lead_without_a_domain():
    lead, rec = _lead("Acme Robotics"), Recorder()
    await _run([lead], FakeSearch(), _fetcher({}), rec)
    assert rec.marked == {lead.id: None}


async def test_a_domain_is_never_built_from_the_name():
    seen: list[str] = []
    lead, rec = _lead("Acme Robotics"), Recorder()
    await _run([lead], FakeSearch(), _fetcher({"acmerobotics.com": REAL}, seen), rec)
    assert seen == [] and rec.marked == {lead.id: None}


async def test_a_transient_search_error_leaves_the_lead_unprocessed():
    lead, rec = _lead("Acme Robotics"), Recorder()
    search = FakeSearch(error=OlostepUnavailable("timeout"))
    outcome = await _run([lead], search, _fetcher({}), rec)
    assert rec.marked == {} and outcome.counts == {"retry_later": 1}


async def test_research_that_cannot_start_leaves_the_lead_unprocessed():
    lead, rec = _lead("Acme Robotics"), Recorder(fail_research_for={"acmerobotics.com"})
    search = FakeSearch({"Acme": _hits("https://acmerobotics.com/")})
    outcome = await _run([lead], search, _fetcher({"acmerobotics.com": REAL}), rec)
    assert rec.marked == {} and outcome.counts == {"retry_later": 1}


async def test_one_failing_lead_does_not_stop_the_batch():
    bad, good = _lead("Broken Systems"), _lead("Acme Robotics")
    rec = Recorder(fail_research_for={"brokensystems.com"})
    search = FakeSearch(
        {
            "Broken": _hits("https://brokensystems.com/"),
            "Acme": _hits("https://acmerobotics.com/"),
        }
    )
    sites = {
        "brokensystems.com": _page(
            "Broken Systems makes monitoring software for plants and factories across the region."
        ),
        "acmerobotics.com": REAL,
    }
    outcome = await _run([bad, good], search, _fetcher(sites), rec)
    assert rec.marked == {good.id: "acmerobotics.com"}
    assert outcome.counts == {"retry_later": 1, "research_started": 1}


async def test_an_auth_failure_stops_the_batch_and_closes_nothing():
    leads, rec = [_lead("Acme Robotics"), _lead("Beta Labs")], Recorder()
    search = FakeSearch(error=OlostepAuthError("http_401"))
    await _run(leads, search, _fetcher({}), rec)
    assert rec.marked == {} and len(search.queries) == 1


def test_candidates_rank_com_then_country_then_shortest():
    ranked = register_domain.rank_domains(["acme.io", "acme.co.uk", "acme-robotics.com"], "GB")
    assert ranked == ["acme-robotics.com", "acme.co.uk", "acme.io"]
    assert (
        register_domain.rank_domains(["acmerobotics.nl", "acme.io"], "NL")[0] == "acmerobotics.nl"
    )


def test_page_name_check_is_loose_but_not_empty():
    assert register_domain.page_names_company("Acme Robotics Ltd", "ACME  Robotics | Home")
    assert register_domain.page_names_company("Acme Holdings", "Acme builds things")
    assert not register_domain.page_names_company("Acme Robotics", "Garden furniture")
    assert not register_domain.page_names_company("Ltd", "anything")


# Job wiring.


async def test_a_disabled_job_does_nothing(monkeypatch):
    monkeypatch.setattr(settings, "register_processing_enabled", False)

    async def boom(*_a, **_k):
        raise AssertionError("must not claim")

    monkeypatch.setattr(job.register_db, "claim_unprocessed_any", boom)
    await job.process_register_leads({})


async def test_the_job_needs_a_search_key(monkeypatch):
    monkeypatch.setattr(settings, "register_processing_enabled", True)
    monkeypatch.setattr(settings.olostep_api_key.__class__, "get_secret_value", lambda s: "")

    async def boom(*_a, **_k):
        raise AssertionError("must not claim")

    monkeypatch.setattr(job.register_db, "claim_unprocessed_any", boom)
    await job.process_register_leads({})


def test_the_cron_has_a_fixed_job_id_and_is_registered():
    assert job.JOB_ID == "register-processing"
    assert "register-processing" in {c.job_id for c in worker.WorkerSettings.cron_jobs}


# Database layer.


def _entry(source: str, ext: str) -> RegisterEntry:
    return RegisterEntry(source=source, external_id=ext, company_name=f"Co {ext}", country="GB")


@pytest.mark.asyncio
async def test_claim_any_spans_sources_and_skips_processed(db_session):
    await register_db.insert_batch(
        db_session, [_entry("a", "1"), _entry("b", "2"), _entry("a", "3")]
    )
    claimed = await register_db.claim_unprocessed_any(db_session, 10)
    assert len(claimed) == 3
    await register_db.mark_processed(db_session, claimed[0].id, "co1.com")
    again = await register_db.claim_unprocessed_any(db_session, 10)
    assert {r.id for r in again} == {r.id for r in claimed[1:]}
    assert len(await register_db.claim_unprocessed_any(db_session, 1)) == 1


@pytest.mark.asyncio
async def test_claim_any_never_takes_explore_only_leads(db_session):
    await register_db.insert_batch(
        db_session,
        [
            _entry("yc", "1"),
            _entry("olostep_industry", "climate:2"),
            _entry("wikidata_industry", "climate:3"),
            _entry("company_dataset", "4"),
        ],
    )
    claimed = await register_db.claim_unprocessed_any(db_session, 10)
    assert [r.source for r in claimed] == ["yc"]
