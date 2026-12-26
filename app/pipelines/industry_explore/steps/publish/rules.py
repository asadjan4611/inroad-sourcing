"""When a new package goes live by itself, and when a person looks first.
Pure. A first version goes live once it has enough companies; after
that a package is held only when a total drops below half of the last
published one, which means a source broke, not that the industry shrank.
Small totals never hold (1 to 0 is noise, not a broken source), and a
fall that lasts several runs in a row is the new level, not a broken
source, so it goes live by itself: the baseline only moves on publish."""

from __future__ import annotations

from collections.abc import Mapping

FIRST_VERSION = "first_version"
TOO_FEW_COMPANIES = "too_few_companies"


def decide(
    totals: Mapping[str, object],
    previous: Mapping[str, object] | None,
    *,
    hold_below_share: float,
    first_version_min_companies: int | None = None,
    hold_min_total: int = 0,
    held_runs: int = 0,
    release_after_runs: int | None = None,
) -> tuple[bool, str | None]:
    """(publish, hold_reason). With `first_version_min_companies` (an
    industry a person asked for) a first version goes live by itself once it
    has that many companies, and waits for more otherwise. A total that was
    under `hold_min_total` never holds. `held_runs` is how many refreshes
    since the last published one were held for a fall; with
    `release_after_runs`, the run that would be that many-th hold publishes."""
    if previous is None:
        if first_version_min_companies is None:
            return False, FIRST_VERSION
        companies = totals.get("companies", 0)
        if isinstance(companies, int) and companies >= first_version_min_companies:
            return True, None
        return False, TOO_FEW_COMPANIES
    # A stored refresh's totals also carry run details (candidates, usage,
    # timings): only the published counts in `totals` are compared.
    for key, now in totals.items():
        before = previous.get(key, 0)
        if not isinstance(before, int) or not isinstance(now, int):
            continue
        if before > 0 and before >= hold_min_total and now < before * hold_below_share:
            if release_after_runs is not None and held_runs + 1 >= release_after_runs:
                return True, None
            return False, f"{key}_dropped:{before}->{now}"
    return True, None
