"""Every limit of the industry refresh in one place, and its error codes.
Numbers here are proposals until the team agrees them (industry-explore-lld.pdf)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

REFRESH_JOB_NAME = "refresh_industry"
START_JOB_NAME = "start_industry_refreshes"
REFRESH_MAX_ATTEMPTS = 3


@dataclass(frozen=True)
class IndustryRefreshPolicy:
    # One industry, every step included. The first day of an industry is the
    # big one (every candidate sorted); later days only see new companies.
    deadline_seconds: float = 1800.0

    # Step 2, collect.
    max_candidates: int = 6000  # rows the hint filter may return per industry
    max_description_chars: int = 600
    homepage_reads_per_run: int = 300
    homepage_concurrency: int = 32
    homepage_seconds: float = 600.0
    recheck_days: int = 30  # a site is read again after this many days

    # Step 3, sort. Batches are cut by bytes, never only by count.
    sort_batch_size: int = 18
    sort_concurrency: int = 4
    sort_max_input_bytes: int = 24_000
    sort_max_output_tokens: int = 8_000
    max_sort_calls: int = 160
    max_quote_chars: int = 240
    max_problem_chars: int = 160
    max_one_line_chars: int = 200
    rate_limit_wait_seconds: float = 20.0

    # Step 4, count, moving and people.
    funding_window_days: int = 365
    hiring_window_days: int = 90
    active_companies_per_day: int = 30
    rotation_companies_per_day: int = 30
    max_events_per_company: int = 10
    max_people_per_company: int = 5

    # Step 5, problems.
    shared_problem_min_companies: int = 3
    problems_shown_first: int = 6
    problems_chunk_companies: int = 250
    max_problem_calls: int = 12
    problems_max_input_bytes: int = 60_000
    problems_max_output_tokens: int = 12_000

    # Step 6, primer.
    primer_refresh_days: int = 7
    primer_max_sources: int = 20
    primer_min_sources: int = 5
    primer_max_input_bytes: int = 40_000
    primer_max_output_tokens: int = 4_000

    # Step 7, publish: a fall to under this share of the last published total
    # holds the new version.
    hold_below_share: float = 0.5
    # A total that was below this never holds: a fall from 1 to 0 is noise.
    hold_min_total: int = 10
    # A fall still there on this many refreshes in a row is the new level,
    # not a broken source: that run publishes with no one approving it.
    hold_release_after_runs: int = 3
    # Packages kept per industry: the newest published versions. Older ones
    # keep their row and totals, not the package.
    packages_kept: int = 5
    # An industry a person asked for goes live with no one approving it, so
    # its first version needs at least this many sorted, quoted companies.
    custom_first_publish_min_companies: int = 5
    # Seeding a new industry, once: Olostep searches (about 15 credits each)
    # and the most companies one Wikidata query returns.
    seed_max_searches: int = 6
    seed_wikidata_limit: int = 500


DEFAULT_POLICY = IndustryRefreshPolicy()


class RefreshErrorCode(StrEnum):
    DISABLED = "industry_explore_disabled"
    UNKNOWN_INDUSTRY = "unknown_industry"
    DEADLINE_EXCEEDED = "deadline_exceeded"
    ABANDONED = "abandoned"
    DISPATCH_FAILED = "dispatch_failed"
    DISPATCH_LOST = "dispatch_lost"
    UNEXPECTED_ERROR = "unexpected_error"


REFRESH_ERROR_MESSAGES = {
    RefreshErrorCode.DISABLED: "Industry explore is turned off.",
    RefreshErrorCode.UNKNOWN_INDUSTRY: "The industry is not in the approved list.",
    RefreshErrorCode.DEADLINE_EXCEEDED: "The refresh did not finish in time.",
    RefreshErrorCode.ABANDONED: "The refresh was interrupted too many times.",
    RefreshErrorCode.DISPATCH_FAILED: "The refresh could not be queued.",
    RefreshErrorCode.DISPATCH_LOST: "The refresh was queued but never started.",
    RefreshErrorCode.UNEXPECTED_ERROR: "The refresh failed unexpectedly.",
}


def refresh_job_id(refresh_id: object, attempt: int) -> str:
    return f"industry-refresh:{refresh_id}:{attempt}"
