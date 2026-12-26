"""YC founder names reach a package only through the same suppression and
erasure ledger as the company-site read, and fail closed without a keyring."""

from __future__ import annotations

from datetime import date

import pytest
from pydantic import SecretStr

from app.core.settings import settings
from app.domain.people_keys import name_key, name_key_form
from app.domain.people_suppression import SuppressionKind, SuppressionSet, write_key
from app.pipelines.industry_explore.core.policy import IndustryRefreshPolicy
from app.pipelines.industry_explore.core.state import RefreshState
from app.pipelines.industry_explore.db import companies as companies_db
from app.pipelines.industry_explore.schemas.package import Company
from app.pipelines.industry_explore.steps.people import stage as people_stage
from app.services import people_api
from app.services.people_config import load_keyring
from tests.industry_explore import core_seed
from tests.people_helpers import TEST_KEY_V1, b64

KEYS = f"1:active:{b64(TEST_KEY_V1)}"


@pytest.fixture
def ledger(monkeypatch):
    """A suppression ledger with what each test puts in it."""
    found = {"set": SuppressionSet()}

    async def versions_in_use(db):
        return {1}

    async def load_matches(db, keys):
        return found["set"]

    monkeypatch.setattr(people_api.ledger, "versions_in_use", versions_in_use)
    monkeypatch.setattr(people_api.ledger, "load_matches", load_matches)
    return found


def _suppressed(*, person: tuple[str, str] | None = None, any_domain: str | None = None,
                domain: str | None = None) -> SuppressionSet:  # fmt: skip
    keyring = load_keyring(settings)
    macs = set()
    if person is not None:
        key = write_key(SuppressionKind.PERSON, (person[0], name_key(person[1])), keyring)
        macs.add((key.kind, key.key_version, key.key_hmac))
    if any_domain is not None:
        key = write_key(SuppressionKind.PERSON_ANY_DOMAIN, (name_key_form(any_domain),), keyring)
        macs.add((key.kind, key.key_version, key.key_hmac))
    return SuppressionSet(domains=frozenset({domain} if domain else set()), macs=frozenset(macs))


async def test_without_a_keyring_no_name_passes(monkeypatch, ledger):
    monkeypatch.setattr(settings, "people_suppression_keys", None)
    assert await people_api.unsuppressed_names(None, [("volt.io", "Ada Volt")]) == set()


async def test_suppressed_people_and_domains_are_dropped(monkeypatch, ledger):
    monkeypatch.setattr(settings, "people_suppression_keys", SecretStr(KEYS))
    ledger["set"] = _suppressed(
        person=("volt.io", "Ada Volt"), any_domain="Bo Erased", domain="optout.io"
    )
    names = [
        ("volt.io", "Ada Volt"),
        ("volt.io", "Cy Kept"),
        ("cool.io", "Bo Erased"),
        ("optout.io", "Di Anyone"),
        ("cool.io", "Ada Volt"),
    ]
    assert await people_api.unsuppressed_names(None, names) == {
        ("volt.io", "Cy Kept"),
        ("cool.io", "Ada Volt"),
    }


async def test_a_suppressed_yc_founder_is_not_published(monkeypatch, ledger):
    monkeypatch.setattr(settings, "people_suppression_keys", SecretStr(KEYS))
    monkeypatch.setattr(settings, "people_read_enabled", False)
    ledger["set"] = _suppressed(person=("volt.io", "Ada Volt"))

    async def listed_founders(db, *, domains, per_company):
        return [
            companies_db.ListedFounder("volt.io", "Ada Volt", "CEO", None),
            companies_db.ListedFounder("volt.io", "Cy Kept", "CTO", None),
        ]

    async def portfolio_listings(db, *, domains):
        return {}

    monkeypatch.setattr(companies_db, "listed_founders", listed_founders)
    monkeypatch.setattr(companies_db, "portfolio_listings", portfolio_listings)

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def sessions():
        yield None

    state = RefreshState(
        industry=core_seed.BY_SLUG["climate-tech"],
        policy=IndustryRefreshPolicy(),
        run_date=date(2026, 12, 26),
    )
    state.companies = [
        Company.model_construct(domain="volt.io", name="Volt", problem="Grid storage")
    ]
    await people_stage.PeopleStage(sessions).run(state)
    assert [p.name for p in state.people] == ["Cy Kept"]
