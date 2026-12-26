"""HTTP layer for /v1/industries: the published Explore packages, read by
inroad-api with the signals read scope (public company facts only)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Path
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_db
from app.core.redis import get_redis_pool
from app.core.service_auth import ServiceCaller, ServiceScope, require_service_caller
from app.core.settings import settings
from app.pipelines.industry_explore.api import requests as industry_requests
from app.pipelines.industry_explore.api import service as industries
from app.pipelines.industry_explore.schemas.package import (
    IndustryDetail,
    IndustryRequestIn,
    IndustryRequestOut,
    IndustryStatusOut,
    IndustryVersionList,
)

router = APIRouter(prefix="/v1/industries", tags=["industries"])

_read_caller = require_service_caller(
    ServiceScope.SIGNALS_READ, lambda: settings.signal_read_callers
)

_collect_caller = require_service_caller(
    ServiceScope.RESEARCH_COLLECT, lambda: settings.research_collect_callers
)
SLUG = r"^[a-z0-9-]+$"


@router.post("/requests", response_model=IndustryRequestOut)
async def request_industry(
    body: IndustryRequestIn,
    caller: ServiceCaller = Depends(_collect_caller),
    db: AsyncSession = Depends(get_db),
) -> IndustryRequestOut:
    """An industry a person typed: the one we have, or a new one defined now
    and built in the background. Public words only, never who asked."""
    return await industry_requests.request_industry(
        db,
        words=body.words,
        location=body.location,
        allow_new=body.allow_new,
        redis=get_redis_pool(),
    )


@router.get("/{slug}/status", response_model=IndustryStatusOut)
async def industry_status(
    slug: str = Path(..., min_length=1, max_length=64, pattern=SLUG),
    caller: ServiceCaller = Depends(_read_caller),
    db: AsyncSession = Depends(get_db),
) -> IndustryStatusOut:
    return await industry_requests.industry_status(db, slug=slug, redis=get_redis_pool())


@router.get("", response_model=IndustryVersionList)
async def list_industries(
    caller: ServiceCaller = Depends(_read_caller),
    db: AsyncSession = Depends(get_db),
) -> IndustryVersionList:
    """The newest published version of every industry, with its totals:
    inroad-api compares versions to know when to copy a package."""
    return await industries.list_industries(db)


@router.get("/{slug}", response_model=IndustryDetail)
async def get_industry(
    slug: str = Path(..., min_length=1, max_length=64, pattern=r"^[a-z0-9-]+$"),
    caller: ServiceCaller = Depends(_read_caller),
    db: AsyncSession = Depends(get_db),
) -> IndustryDetail:
    """The newest published package of one industry."""
    return await industries.get_industry(db, slug=slug)
