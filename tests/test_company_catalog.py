"""GET /v1/companies/search and /v1/companies/{domain}: what we already hold
about companies (register leads, open postings, signals), with no crawl and
no research run. Research-read scope."""

from __future__ import annotations

import pytest
from httpx import ASGITransport, AsyncClient

from app.core.database import get_db
from app.core.service_auth import get_service_auth
from app.core.service_auth_keys import build_binding
from app.core.settings import settings
from app.db import register_discoveries as register_db
from app.domain.register_discovery import RegisterEntry
from app.main import app
from tests.a03_helpers import Issuer, trusted

AGENTS = Issuer("inroad-agents", "k-agents")


def _headers(scope: str = "research:read") -> dict[str, str]:
    return {"Authorization": "Bearer " + AGENTS.token(scope)}


@pytest.fixture
async def client(db_session, monkeypatch):
    app.dependency_overrides[get_service_auth] = lambda: build_binding(trusted(AGENTS.entry()))
    app.dependency_overrides[get_db] = lambda: db_session
    monkeypatch.setattr(settings, "research_read_callers", ["inroad-agents"])
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            yield c
    finally:
        app.dependency_overrides.clear()


async def _lead(
    db,
    source: str,
    key: str,
    name: str,
    domain: str | None,
    country: str = "GB",
    industry: str | None = None,
) -> None:
    await register_db.insert_batch(
        db, [RegisterEntry(source, key, name, country, None, industry, {}, domain)]
    )


async def test_search_matches_name_or_industry_and_filters_country(client, db_session):
    await _lead(
        db_session, "s1", "1", "Ledger Fintech Ltd", "ledgerzz.example", "GB", "Payments software"
    )
    await _lead(db_session, "s1", "2", "Clinic Care", "cliniczz.example", "PK", "Health clinics")
    await _lead(db_session, "s1", "3", "Payzz Labs", "payzz.example", "US", "Payments software")

    body = (
        await client.get(
            "/v1/companies/search", params={"q": "payments", "country": "GB"}, headers=_headers()
        )
    ).json()

    assert [c["domain"] for c in body["items"]] == ["ledgerzz.example"]
    first = body["items"][0]
    assert first["name"] == "Ledger Fintech Ltd"
    assert first["sources"] == ["s1"]
    assert first["open_jobs"] == 0


async def test_search_merges_one_domain_across_sources(client, db_session):
    await _lead(db_session, "yc", "a", "Acmezz", "acmezz.example")
    await _lead(db_session, "sec_edgar", "b", "ACMEZZ INC", "acmezz.example")
    body = (
        await client.get("/v1/companies/search", params={"q": "acmezz"}, headers=_headers())
    ).json()
    assert len(body["items"]) == 1
    assert sorted(body["items"][0]["sources"]) == ["sec_edgar", "yc"]


async def test_search_pages_by_cursor(client, db_session):
    for i in range(3):
        await _lead(db_session, "s1", str(i), f"Pagezz {i}", f"pagezz{i}.example")
    first = (
        await client.get(
            "/v1/companies/search", params={"q": "pagezz", "limit": 2}, headers=_headers()
        )
    ).json()
    assert len(first["items"]) == 2 and first["next_cursor"]
    second = (
        await client.get(
            "/v1/companies/search",
            params={"q": "pagezz", "limit": 2, "cursor": first["next_cursor"]},
            headers=_headers(),
        )
    ).json()
    assert [c["domain"] for c in second["items"]] == ["pagezz2.example"]
    assert second["next_cursor"] is None


async def test_search_needs_a_filter(client):
    response = await client.get("/v1/companies/search", headers=_headers())
    assert response.status_code == 422


async def test_company_by_domain(client, db_session):
    await _lead(db_session, "yc", "a", "Readzz", "readzz.example", "US", "Developer tools")
    body = (await client.get("/v1/companies/readzz.example", headers=_headers())).json()
    assert body["domain"] == "readzz.example"
    assert body["names"] == ["Readzz"]
    assert body["leads"][0]["source"] == "yc"
    assert body["open_jobs"] == []
    assert body["signals"] == []


async def test_unknown_domain_is_404(client):
    response = await client.get("/v1/companies/nothing-here.example", headers=_headers())
    assert response.status_code == 404


async def test_needs_research_read_scope(client):
    response = await client.get(
        "/v1/companies/search", params={"q": "x"}, headers=_headers("signals:read")
    )
    assert response.status_code == 403


async def test_hiring_search_returns_only_companies_with_open_roles(client, db_session):
    await _lead(db_session, "s1", "h1", "Hirezz", "hirezz.example", "GB", "Payments")
    await _lead(db_session, "s1", "h2", "Quietzz", "quietzz.example", "GB", "Payments")
    await _open_posting(db_session, "hirezz.example")

    body = (
        await client.get(
            "/v1/companies/search", params={"hiring": "true", "q": "zz"}, headers=_headers()
        )
    ).json()
    assert [(c["domain"], c["open_jobs"]) for c in body["items"]] == [("hirezz.example", 1)]


async def test_internationalised_domain_is_accepted(client, db_session):
    await _lead(db_session, "s1", "i1", "Lähijunat", "lähijunat.fi", "FI")
    response = await client.get("/v1/companies/lähijunat.fi", headers=_headers())
    assert response.status_code == 200


async def _open_posting(db, domain: str) -> None:
    from datetime import UTC, datetime

    from sqlalchemy import text

    now = datetime.now(UTC)
    board_id = (
        await db.execute(
            text(
                "INSERT INTO sourcing.job_boards (provider, region, board_token, board_token_key) "
                "VALUES ('greenhouse', 'us', :t, :t) RETURNING id"
            ),
            {"t": f"tok-{domain}"},
        )
    ).scalar_one()
    await db.execute(
        text(
            "INSERT INTO sourcing.domain_job_boards (domain, board_id, first_discovered_at, "
            "last_discovered_at, discovery_source) VALUES (:d, :b, :n, :n, 'site_link')"
        ),
        {"d": domain, "b": board_id, "n": now},
    )
    await db.execute(
        text(
            "INSERT INTO sourcing.job_postings (board_id, external_id, title, source_url, "
            "content_hash, first_seen_at, last_seen_at) "
            "VALUES (:b, '1', 'Engineer', 'https://boards.example/1', 'h', :n, :n)"
        ),
        {"b": board_id, "n": now},
    )


async def test_every_word_must_match_somewhere_not_the_whole_phrase(client, db_session):
    await _lead(db_session, "s1", "w1", "Ledgerzz", "wordzz.example", "GB", "Fintech")
    await _lead(db_session, "s1", "w2", "Otherzz", "otherzz.example", "GB", "Retail")
    body = (
        await client.get("/v1/companies/search", params={"q": "fintech wordzz"}, headers=_headers())
    ).json()
    assert [c["domain"] for c in body["items"]] == ["wordzz.example"]


async def test_generic_words_do_not_have_to_match(client, db_session):
    await _lead(db_session, "s1", "g1", "Genzz", "genzz.example", "GB", "Fintech")
    body = (
        await client.get(
            "/v1/companies/search", params={"q": "genzz fintech startups"}, headers=_headers()
        )
    ).json()
    assert [c["domain"] for c in body["items"]] == ["genzz.example"]


async def test_remote_job_search_keeps_postings_that_do_not_say(client, db_session):
    from sqlalchemy import text

    await _open_posting(db_session, "remotezz.example")
    response = await client.get(
        "/v1/jobs/search", params={"q": "Engineer", "remote": "true"}, headers=_headers()
    )
    assert "remotezz.example" in [j["domain"] for j in response.json()["items"]]
    await db_session.execute(
        text(
            "UPDATE sourcing.job_postings SET workplace_type = 'onsite' "
            "WHERE source_url = 'https://boards.example/1'"
        )
    )
    response = await client.get(
        "/v1/jobs/search", params={"q": "Engineer", "remote": "true"}, headers=_headers()
    )
    assert "remotezz.example" not in [j["domain"] for j in response.json()["items"]]


async def test_job_titles_match_word_by_word(client, db_session):
    from sqlalchemy import text

    await _open_posting(db_session, "wordjobzz.example")

    async def found(title: str, q: str) -> bool:
        await db_session.execute(
            text(
                "UPDATE sourcing.job_postings SET title = :t "
                "WHERE source_url = 'https://boards.example/1'"
            ),
            {"t": title},
        )
        response = await client.get("/v1/jobs/search", params={"q": q}, headers=_headers())
        return "wordjobzz.example" in [j["domain"] for j in response.json()["items"]]

    assert await found("Backend Software Engineer - Python", "backend engineer")
    assert await found("Full-Stack Developer", "full stack developer")
    assert await found("Senior C++ Engineer", "c++ engineer")
    assert await found("AI Engineer", "AI engineer")
    assert not await found("Maintenance Engineer", "AI engineer")
    assert not await found("Backend Developer", "backend engineer")


async def test_job_search_reads_far_enough_to_be_filtered(client):
    async def status(limit: int) -> int:
        response = await client.get("/v1/jobs/search", params={"limit": limit}, headers=_headers())
        return response.status_code

    assert await status(500) == 200
    assert await status(501) == 422
