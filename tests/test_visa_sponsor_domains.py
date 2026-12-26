"""GET /v1/visa-sponsors/domains: known companies on a sponsor register,
matched by name against the register's keys."""

from __future__ import annotations

import pytest
from httpx import ASGITransport, AsyncClient

from app.core.database import get_db
from app.core.service_auth import get_service_auth
from app.core.service_auth_keys import build_binding
from app.core.settings import settings
from app.db import register_discoveries as register_db
from app.db import uk_sponsors as uk_db
from app.discovery.uk_sponsor_register import parse
from app.domain.register_discovery import RegisterEntry
from app.main import app
from tests.a03_helpers import Issuer, trusted

API = Issuer("inroad-api", "k-api")
PATH = "/v1/visa-sponsors/domains"
REGISTER = (
    "Organisation Name,Town/City,County,Type & Rating,Route\n"
    "Monzo Bank Limited,London,,,\n"
    "Acme Robotics Ltd,Leeds,,,\n"
)


def _headers(scope: str = "signals:read") -> dict[str, str]:
    return {"Authorization": "Bearer " + API.token(scope)}


@pytest.fixture
async def client(db_session, monkeypatch):
    app.dependency_overrides[get_service_auth] = lambda: build_binding(trusted(API.entry()))
    app.dependency_overrides[get_db] = lambda: db_session
    monkeypatch.setattr(settings, "signal_read_callers", ["inroad-api"])
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            yield c
    finally:
        app.dependency_overrides.clear()


async def _lead(db, key: str, name: str, domain: str | None) -> None:
    await register_db.insert_batch(db, [RegisterEntry("sec_edgar", key, name, "US")])
    row = (await register_db.claim_unprocessed(db, "sec_edgar", 50))[-1]
    await register_db.mark_processed(db, row.id, domain)


async def _seed(db) -> None:
    await uk_db.replace_register(db, rows=parse(REGISTER), register_date=None)
    await _lead(db, "1", "Unrelated Name Inc", "monzo.com")
    await _lead(db, "2", "ACME ROBOTICS LIMITED", "acme-robotics.io")
    await _lead(db, "3", "Plain Co", "plain.com")
    await _lead(db, "4", "Acme Robotics Ltd", None)


async def test_domains_match_by_domain_label_and_by_lead_name(client, db_session):
    await _seed(db_session)

    body = (await client.get(PATH, params={"register": "uk_sponsor"}, headers=_headers())).json()

    assert body == {"domains": ["acme-robotics.io", "monzo.com"], "register": "uk_sponsor"}


async def test_explore_only_leads_are_never_matched(client, db_session):
    await uk_db.replace_register(db_session, rows=parse(REGISTER), register_date=None)
    for source, key in (("olostep_industry", "fintech:1"), ("company_dataset", "2")):
        await register_db.insert_batch(
            db_session, [RegisterEntry(source, key, "Acme Robotics Ltd", "GB", domain="monzo.com")]
        )
    await db_session.flush()

    body = (await client.get(PATH, params={"register": "uk_sponsor"}, headers=_headers())).json()

    assert body["domains"] == []


async def test_limit_caps_the_domains(client, db_session):
    await _seed(db_session)

    body = (
        await client.get(PATH, params={"register": "uk_sponsor", "limit": 1}, headers=_headers())
    ).json()

    assert body["domains"] == ["acme-robotics.io"]


async def test_an_empty_register_matches_nothing(client, db_session):
    await _lead(db_session, "1", "Monzo", "monzo.com")

    body = (await client.get(PATH, params={"register": "uk_sponsor"}, headers=_headers())).json()

    assert body["domains"] == []


async def test_nl_has_no_data_yet_and_answers_empty(client, db_session):
    await _seed(db_session)

    body = (await client.get(PATH, params={"register": "nl_sponsor"}, headers=_headers())).json()

    assert body == {"domains": [], "register": "nl_sponsor"}


async def test_bad_params_are_refused(client):
    for params in ({}, {"register": "us_sponsor"}, {"register": "uk_sponsor", "limit": 0}):
        assert (await client.get(PATH, params=params, headers=_headers())).status_code == 422


async def test_needs_a_read_token(client):
    assert (await client.get(PATH, params={"register": "uk_sponsor"})).status_code in (401, 403)
    wrong = await client.get(
        PATH, params={"register": "uk_sponsor"}, headers=_headers("signals:collect")
    )
    assert wrong.status_code in (401, 403)
