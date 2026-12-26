"""HTTP layer for /v1/companies and /v1/jobs: reads over the companies and
postings sourcing already holds. Research-read scope. No business logic
here; see services/company_catalog.py."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Path, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_db
from app.core.service_auth import ServiceCaller, ServiceScope, require_service_caller
from app.core.settings import settings
from app.schemas.company_catalog import CompanyRecord, CompanySearchResponse, JobSearchResponse
from app.services import company_catalog

router = APIRouter(tags=["companies"])

_read_caller = require_service_caller(
    ServiceScope.RESEARCH_READ, lambda: settings.research_read_callers
)
# Stored domains include internationalised ones (e.g. lähijunat.fi).
_DOMAIN = r"^[^\s/?#,]{3,253}$"


@router.get("/v1/companies/search", response_model=CompanySearchResponse)
async def search_companies(
    q: str | None = Query(None, min_length=2, max_length=100),
    country: str | None = Query(None, pattern=r"^[A-Z]{2}$"),
    source: str | None = Query(None, pattern=r"^[a-z0-9_]{1,40}$"),
    hiring: bool = False,
    cursor: str | None = Query(None, pattern=_DOMAIN),
    limit: int = Query(20, ge=1, le=100),
    caller: ServiceCaller = Depends(_read_caller),
    db: AsyncSession = Depends(get_db),
) -> CompanySearchResponse:
    if not (q or country or source or hiring):
        raise HTTPException(status_code=422, detail="Give q, country, source or hiring")
    return await company_catalog.search(
        db, q=q, country=country, source=source, hiring=hiring, cursor=cursor, limit=limit
    )


@router.get("/v1/jobs/search", response_model=JobSearchResponse)
async def search_jobs(
    q: str | None = Query(None, min_length=2, max_length=100),
    country: str | None = Query(None, pattern=r"^[A-Z]{2}$"),
    remote: bool = False,
    # Higher than the other searches: the caller filters by where the person can
    # work, which drops most rows, and an older opening must still be reached.
    limit: int = Query(20, ge=1, le=500),
    caller: ServiceCaller = Depends(_read_caller),
    db: AsyncSession = Depends(get_db),
) -> JobSearchResponse:
    return await company_catalog.jobs(db, q=q, country=country, remote=remote, limit=limit)


@router.get("/v1/companies/{domain}", response_model=CompanyRecord)
async def get_company(
    domain: str = Path(..., pattern=_DOMAIN),
    caller: ServiceCaller = Depends(_read_caller),
    db: AsyncSession = Depends(get_db),
) -> CompanyRecord:
    record = await company_catalog.company(db, domain.lower())
    if record is None:
        raise HTTPException(status_code=404, detail="No data held for this domain")
    return record
