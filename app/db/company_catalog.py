"""Reads over what sourcing already holds about companies: register leads,
open postings on linked boards, and signals. No crawl, no research run."""

from __future__ import annotations

import re
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

# With `hiring`, start from domains that have open postings (a few thousand)
# instead of grouping every lead (hundreds of thousands) and probing each one.
_HIRING_SEARCH = text(
    """
    WITH hiring AS (
      SELECT d.domain, count(*)::int AS open_jobs
      FROM sourcing.domain_job_boards d
      JOIN sourcing.job_postings p ON p.board_id = d.board_id AND p.status = 'open'
      WHERE CAST(:cursor AS text) IS NULL OR d.domain > :cursor
      GROUP BY d.domain
    )
    SELECT h.domain,
           coalesce((array_agg(r.company_name ORDER BY r.discovered_at DESC))[1], h.domain) AS name,
           coalesce(array_agg(DISTINCT r.source) FILTER (WHERE r.source IS NOT NULL), '{}')
             AS sources,
           (array_agg(r.country ORDER BY r.discovered_at DESC))[1] AS country,
           (array_agg(r.industry_hint ORDER BY r.discovered_at DESC)
              FILTER (WHERE r.industry_hint IS NOT NULL))[1] AS industry,
           h.open_jobs
    FROM hiring h
    LEFT JOIN sourcing.register_discoveries r ON r.domain = h.domain
    GROUP BY h.domain, h.open_jobs
    HAVING (CAST(:patterns AS text[]) IS NULL
            OR (h.domain || ' ' || coalesce(string_agg(r.company_name || ' '
                || coalesce(r.industry_hint, ''), ' '), ''))
               ILIKE ALL (CAST(:patterns AS text[])))
       AND (CAST(:country AS text) IS NULL OR bool_or(r.country = :country))
       AND (CAST(:source AS text) IS NULL OR bool_or(r.source = :source))
    ORDER BY h.domain
    LIMIT :limit
    """
)

_SEARCH = text(
    """
    WITH grouped AS (
      SELECT domain,
             (array_agg(company_name ORDER BY discovered_at DESC))[1] AS name,
             array_agg(DISTINCT source ORDER BY source) AS sources,
             (array_agg(country ORDER BY discovered_at DESC))[1] AS country,
             (array_agg(industry_hint ORDER BY discovered_at DESC)
                FILTER (WHERE industry_hint IS NOT NULL))[1] AS industry
      FROM sourcing.register_discoveries
      WHERE domain IS NOT NULL
        AND (CAST(:patterns AS text[]) IS NULL
             OR NOT EXISTS (
               SELECT 1 FROM unnest(CAST(:patterns AS text[])) AS w(p)
               WHERE NOT (company_name ILIKE w.p OR coalesce(industry_hint, '') ILIKE w.p
                          OR domain ILIKE w.p)))
        AND (CAST(:country AS text) IS NULL OR country = :country)
        AND (CAST(:source AS text) IS NULL OR source = :source)
        AND (CAST(:cursor AS text) IS NULL OR domain > :cursor)
      GROUP BY domain
    )
    SELECT g.domain, g.name, g.sources, g.country, g.industry, j.open_jobs
    FROM grouped g
    CROSS JOIN LATERAL (
      SELECT count(*)::int AS open_jobs
      FROM sourcing.domain_job_boards d
      JOIN sourcing.job_postings p ON p.board_id = d.board_id AND p.status = 'open'
      WHERE d.domain = g.domain
    ) j
    ORDER BY g.domain
    LIMIT :limit
    """
)

_JOBS = text(
    """
    SELECT d.domain, p.title, p.source_url, p.locations, p.workplace_type, p.country,
           p.posted_at
    FROM sourcing.job_postings p
    JOIN sourcing.domain_job_boards d ON d.board_id = p.board_id
    WHERE p.status = 'open'
      AND (CAST(:words AS text[]) IS NULL OR p.title ~* ALL(CAST(:words AS text[])))
      AND (CAST(:country AS text) IS NULL OR p.country = :country)
      -- Most boards don't say: unknown is not "not remote", so only known
      -- onsite or hybrid postings are dropped.
      AND (NOT CAST(:remote AS boolean) OR p.workplace_type IS NULL
           OR p.workplace_type = 'remote')
    -- Titles with the words as typed come first, then the other matches.
    ORDER BY COALESCE(p.title ILIKE :pattern, false) DESC, p.posted_at DESC NULLS LAST, p.id
    LIMIT :limit
    """
)


# Words that say what kind of thing, not what it does: never required to match.
_GENERIC = frozenset(
    {
        "startup",
        "startups",
        "company",
        "companies",
        "business",
        "businesses",
        "firm",
        "firms",
        "provider",
        "providers",
        "the",
        "and",
        "for",
        "with",
        "in",
        "of",
        "uk",
        "us",
    }
)


def _patterns(q: str | None) -> list[str] | None:
    """One ILIKE pattern per word (at most 5): every word must match the name,
    the industry or the domain, so "fintech startups" finds Fintech companies."""
    words = [w for w in (q or "").split() if len(w) >= 2 and w.lower() not in _GENERIC][:5]
    return [p for w in words if (p := _pattern(w))] or None


def _pattern(q: str | None) -> str | None:
    if not q:
        return None
    escaped = q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def _title_words(q: str | None) -> list[str] | None:
    """One regex per word (at most 6), all of which the title must match, so
    "backend engineer" finds "Backend Software Engineer". A word matches where a
    word starts; a short one must be the whole word ("AI" is not "Aide")."""
    patterns = []
    for word in [w for w in re.split(r"[\s,()/|]+", q or "") if w][:6]:
        start = r"\m" if word[0].isalnum() else ""
        end = r"\M" if len(word) <= 3 and word[-1].isalnum() else ""
        patterns.append(f"{start}{re.escape(word)}{end}")
    return patterns or None


async def search(
    db: AsyncSession,
    *,
    q: str | None,
    country: str | None,
    source: str | None,
    hiring: bool,
    cursor: str | None,
    limit: int,
) -> list[dict[str, Any]]:
    rows = await db.execute(
        _HIRING_SEARCH if hiring else _SEARCH,
        {
            "patterns": _patterns(q),
            "country": country,
            "source": source,
            "cursor": cursor,
            "limit": limit,
        },
    )
    return [dict(r._mapping) for r in rows]


async def jobs(
    db: AsyncSession, *, q: str | None, country: str | None, remote: bool, limit: int
) -> list[dict[str, Any]]:
    rows = await db.execute(
        _JOBS,
        {
            "words": _title_words(q),
            "pattern": _pattern(q),
            "country": country,
            "remote": remote,
            "limit": limit,
        },
    )
    return [dict(r._mapping) for r in rows]


async def leads(db: AsyncSession, domain: str) -> list[dict[str, Any]]:
    rows = await db.execute(
        text(
            "SELECT source, company_name, country, region, industry_hint, discovered_at "
            "FROM sourcing.register_discoveries WHERE domain = :domain "
            "ORDER BY discovered_at DESC LIMIT 50"
        ),
        {"domain": domain},
    )
    return [dict(r._mapping) for r in rows]


async def open_jobs(db: AsyncSession, domain: str, limit: int = 20) -> list[dict[str, Any]]:
    rows = await db.execute(
        text(
            "SELECT p.title, p.source_url, p.locations, p.workplace_type, p.country, p.posted_at "
            "FROM sourcing.domain_job_boards d "
            "JOIN sourcing.job_postings p ON p.board_id = d.board_id AND p.status = 'open' "
            "WHERE d.domain = :domain ORDER BY p.posted_at DESC NULLS LAST LIMIT :limit"
        ),
        {"domain": domain, "limit": limit},
    )
    return [dict(r._mapping) for r in rows]


async def signals(db: AsyncSession, domain: str, limit: int = 10) -> list[dict[str, Any]]:
    rows = await db.execute(
        text(
            "SELECT signal_type, title, event_date, created_at FROM sourcing.company_signals "
            "WHERE domain = :domain ORDER BY created_at DESC LIMIT :limit"
        ),
        {"domain": domain, "limit": limit},
    )
    return [dict(r._mapping) for r in rows]
