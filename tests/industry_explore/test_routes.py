"""POST /v1/industries/requests passes every field of the body to the
service: allow_new=false never defines a new industry."""

from __future__ import annotations

import pytest
from httpx import ASGITransport, AsyncClient

from app.core.database import get_db
from app.core.service_auth import ServiceCaller, ServiceScope
from app.main import app
from app.pipelines.industry_explore.api import routes
from app.pipelines.industry_explore.db import definitions as definitions_db
from app.pipelines.industry_explore.jobs import refresh_industries as job
from tests.industry_explore.test_custom_industries import Redis

PATH = "/v1/industries/requests"


@pytest.fixture
async def client(db_session, monkeypatch):
    async def override_get_db():
        yield db_session

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[routes._collect_caller] = lambda: ServiceCaller(
        "inroad-api", ServiceScope.RESEARCH_COLLECT
    )
    redis = Redis()
    monkeypatch.setattr(routes, "get_redis_pool", lambda: redis)
    monkeypatch.setattr(job.settings, "industry_explore_enabled", True)
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            yield c, redis
    finally:
        app.dependency_overrides.clear()


async def test_allow_new_false_is_honoured(client, db_session):
    c, redis = client
    response = await c.post(PATH, json={"words": "Product design", "allow_new": False})
    assert response.status_code == 200 and response.json()["status"] == "not_found"
    assert await definitions_db.by_asked(db_session, "product design") is None
    assert redis.jobs == []


async def test_allow_new_true_reaches_the_model_step(client):
    # No model is set up in tests: "unavailable" shows the ask went past the
    # allow_new check that a false value stops at.
    c, _ = client
    response = await c.post(PATH, json={"words": "Product design", "allow_new": True})
    assert response.json()["status"] == "unavailable"
