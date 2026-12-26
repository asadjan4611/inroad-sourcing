"""Reads for /v1/industries: only published versions, never a held one."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import AppError
from app.pipelines.industry_explore.db import refresh as refresh_db
from app.pipelines.industry_explore.schemas.package import (
    IndustryDetail,
    IndustryPackage,
    IndustryVersion,
    IndustryVersionList,
    Totals,
)


def _version(
    slug: str, name: str | None, version: int | None, published_at: datetime, totals: dict | None
) -> IndustryVersion:
    totals = totals or {}
    return IndustryVersion(
        slug=slug,
        name=name or slug,
        version=version or 0,
        published_at=published_at,
        totals=Totals(
            companies=totals.get("companies", 0),
            funding_rounds_12m=totals.get("funding_rounds_12m", 0),
            problems=totals.get("problems", 0),
        ),
    )


async def list_industries(db: AsyncSession) -> IndustryVersionList:
    rows = await refresh_db.latest_published_all(db)
    return IndustryVersionList(
        industries=[
            _version(r.industry_slug, r.name, r.version, r.published_at, r.totals) for r in rows
        ]
    )


async def get_industry(db: AsyncSession, *, slug: str) -> IndustryDetail:
    row = await refresh_db.latest_published(db, industry_slug=slug)
    if row is None or row.result is None:
        raise AppError(
            "industry_not_found", "No published version of this industry.", status_code=404
        )
    version = _version(
        row.industry_slug,
        row.result.get("name"),
        row.version,
        row.published_at or row.completed_at or row.created_at,
        row.totals,
    )
    return IndustryDetail(
        **version.model_dump(), package=IndustryPackage.model_validate(row.result)
    )
