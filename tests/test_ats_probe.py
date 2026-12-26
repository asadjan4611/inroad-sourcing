from __future__ import annotations

import contextlib
from datetime import UTC, datetime, timedelta

import httpx
from sqlalchemy import select

from app.core.settings import settings
from app.db import ats_boards as ats_db
from app.domain.job_board import JobProvider
from app.jobs import ats_refresh
from app.models.ats_board import AtsBoard
from app.models.register_discovery import RegisterDiscovery
from app.services import ats_probe
from app.services.job_ingestion import JobIngestionService
from tests.mock_transport import StreamingMockTransport, streaming_response


def _job(n: int) -> dict:
    return {
        "id": n,
        "title": f"Engineer {n}",
        "absolute_url": f"https://boards.greenhouse.io/acme/jobs/{n}",
        "location": {"name": "Remote"},
        "departments": [],
        "content": "<p>Build things.</p>",
    }


def _service(boards: dict[str, int]) -> tuple[JobIngestionService, list[httpx.Request]]:
    """`boards` maps a request-URL fragment to its job count; anything else is a 404."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        for fragment, count in boards.items():
            if fragment in str(request.url):
                body = (
                    b'{"jobs": ['
                    + b",".join(
                        httpx.Request("GET", "http://x", json=_job(i)).read() for i in range(count)
                    )
                    + b"]}"
                )
                return streaming_response(
                    200, content=body, headers={"content-type": "application/json"}
                )
        return streaming_response(404, headers={"content-type": "application/json"})

    return JobIngestionService(transport=StreamingMockTransport(handler)), seen


def test_slug_guesses_drop_the_tld_and_hyphens():
    assert ats_probe.slug_guesses("acme-ai.com") == ["acme-ai", "acmeai"]
    assert ats_probe.slug_guesses("acme.co.uk") == ["acme"]
    assert ats_probe.slug_guesses("www.acme.com") == ["acme"]


def test_unusable_slugs_are_not_guessed():
    assert ats_probe.slug_guesses("a.com") == []


async def test_a_greenhouse_board_is_found_with_its_job_count():
    service, _ = _service({"/boards/acme/jobs": 3})
    result = await ats_probe.probe("acme.com", service)
    assert (result.provider, result.slug, result.job_count) == (JobProvider.GREENHOUSE, "acme", 3)


async def test_the_board_with_most_jobs_wins():
    service, _ = _service({"/boards/acme/jobs": 1, "/v0/postings/acme": 0})
    result = await ats_probe.probe("acme.com", service)
    assert result.provider is JobProvider.GREENHOUSE


async def test_no_board_is_a_result_not_an_error():
    service, seen = _service({})
    result = await ats_probe.probe("nothing-here.com", service)
    assert result.provider is None and result.job_count is None
    assert seen


async def test_an_unreachable_provider_counts_as_no_board():
    def handler(request: httpx.Request) -> httpx.Response:
        return streaming_response(503)

    service = JobIngestionService(transport=StreamingMockTransport(handler))
    result = await ats_probe.probe("acme.com", service)
    assert result.provider is None


async def _lead(db, domain: str | None, ext: str) -> None:
    db.add(
        RegisterDiscovery(
            source="sec_edgar", external_id=ext, company_name="Acme", country="US", domain=domain
        )
    )
    await db.flush()


async def test_due_domains_skip_fresh_checks_and_leads_without_a_domain(db_session):
    now = datetime.now(UTC)
    await _lead(db_session, "new.com", "1")
    await _lead(db_session, "fresh.com", "2")
    await _lead(db_session, "stale.com", "3")
    await _lead(db_session, None, "4")
    await ats_db.save_result(
        db_session, domain="fresh.com", provider=None, slug=None, job_count=None, checked_at=now
    )
    await ats_db.save_result(
        db_session,
        domain="stale.com",
        provider=None,
        slug=None,
        job_count=None,
        checked_at=now - timedelta(days=8),
    )
    due = await ats_db.due_domains(db_session, checked_before=now - timedelta(days=7), limit=10)
    assert due == ["new.com", "stale.com"]


async def test_due_domains_skip_explore_only_leads(db_session):
    now = datetime.now(UTC)
    for source, domain, ext in (
        ("olostep_industry", "seeded.com", "climate:1"),
        ("wikidata_industry", "wiki.com", "climate:2"),
        ("company_dataset", "loaded.com", "3"),
        ("company_dataset", "both.com", "4"),
        ("sec_edgar", "both.com", "5"),
    ):
        db_session.add(
            RegisterDiscovery(
                source=source, external_id=ext, company_name="Acme", country="US", domain=domain
            )
        )
    await db_session.flush()
    due = await ats_db.due_domains(db_session, checked_before=now - timedelta(days=7), limit=10)
    assert due == ["both.com"]


async def test_saving_again_replaces_the_row(db_session):
    now = datetime.now(UTC)
    for count in (2, 5):
        await ats_db.save_result(
            db_session,
            domain="acme.com",
            provider="lever",
            slug="acme",
            job_count=count,
            checked_at=now,
        )
    rows = (await db_session.scalars(select(AtsBoard))).all()
    assert [(r.provider, r.job_count) for r in rows] == [("lever", 5)]


@contextlib.contextmanager
def _noop():
    yield


async def test_refresh_does_nothing_while_disabled(monkeypatch):
    monkeypatch.setattr(settings, "ats_refresh_enabled", False)

    def boom():
        raise AssertionError("must not open a session")

    monkeypatch.setattr(ats_refresh, "async_session_factory", boom)
    await ats_refresh.refresh_ats_boards({})


class _Session:
    def __init__(self, db):
        self._db = db

    async def __aenter__(self):
        return self._db

    async def __aexit__(self, *exc):
        return False


async def test_refresh_records_found_and_missing_boards(db_session, monkeypatch):
    monkeypatch.setattr(settings, "ats_refresh_enabled", True)
    monkeypatch.setattr(ats_refresh, "async_session_factory", lambda: _Session(db_session))
    await _lead(db_session, "acme.com", "1")
    await _lead(db_session, "ghost.com", "2")
    service, _ = _service({"/boards/acme/jobs": 2})
    await ats_refresh.refresh_ats_boards({}, service=service, pause=0)
    rows = {r.domain: r for r in (await db_session.scalars(select(AtsBoard))).all()}
    assert (rows["acme.com"].provider, rows["acme.com"].job_count) == ("greenhouse", 2)
    assert rows["ghost.com"].provider is None


def test_refresh_runs_one_at_a_time():
    job = ats_refresh.cron_job()
    assert job.unique is True
    assert job.job_id == ats_refresh.JOB_ID
    assert job.hour == {6} and job.minute == {0}
