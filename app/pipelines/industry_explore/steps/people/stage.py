"""Step 4c: people worth following, with one line that says why. Three
public sources, no contact channel from any of them (Explore is for
learning, not reaching out), the same list for every user:
- founders a company's YC page names (stored by lead enrichment), each
  checked against the suppression ledger like the site read;
- investors whose own portfolio page lists companies of this industry;
- founders and leaders a company's own site names, read through the people
  collector's read path (opt-outs, suppression and currency rules apply),
  only for today's watch list and only while people reads are on.
A person named by both the site and YC is listed once, the site first."""

from __future__ import annotations

import logging
from collections import defaultdict

from app.core.errors import AppError
from app.core.logging import exception_fields
from app.core.settings import settings
from app.domain.investors import BY_SLUG as INVESTORS
from app.pipelines.industry_explore.core.state import RefreshState
from app.pipelines.industry_explore.db import companies as companies_db
from app.pipelines.industry_explore.db.sessions import Sessions
from app.pipelines.industry_explore.schemas.package import Company, Person
from app.pipelines.industry_explore.shared.text import stable_key
from app.pipelines.industry_explore.steps.moving.rules import watch_list
from app.pipelines.industry_explore.steps.people.rules import investor_why, pick, why
from app.services import people_api
from app.services.people_config import PeopleFlags

logger = logging.getLogger(__name__)
PEOPLE_PAGE = 50
MAX_BACKS_SHOWN = 3


class PeopleStage:
    name = "people"
    required = False

    def __init__(self, sessions: Sessions) -> None:
        self._sessions = sessions

    async def run(self, state: RefreshState) -> None:
        by_domain = {c.domain: c for c in state.companies}
        domains = sorted(by_domain)
        per_company = state.policy.max_people_per_company
        async with self._sessions() as db:
            site = await self._from_sites(state, by_domain)
            founders = await companies_db.listed_founders(
                db, domains=domains, per_company=per_company
            )
            # The same suppression and erasure check as the site read.
            allowed = await people_api.unsuppressed_names(
                db, [(f.domain, f.name) for f in founders]
            )
            listings = await companies_db.portfolio_listings(db, domains=domains)

        people = list(site)
        named = {(p.domain, p.name.casefold()) for p in site}
        for f in founders:
            company = by_domain[f.domain]
            if (f.domain, f.name) not in allowed or (f.domain, f.name.casefold()) in named:
                continue
            named.add((f.domain, f.name.casefold()))
            people.append(
                Person(
                    key=stable_key("person", f.domain, f.name.casefold()),
                    name=f.name,
                    role=f.role,
                    kind="founder",
                    domain=f.domain,
                    company_name=company.name,
                    why=why("founder", f.role, company.name, company.problem),
                    source_url=f.url,
                    source="yc",
                )
            )
        people += _investors(state, listings, by_domain)
        state.people = people

    async def _from_sites(self, state: RefreshState, by_domain: dict[str, Company]) -> list[Person]:
        if not PeopleFlags.from_settings(settings).read:
            state.notes.append("People reads are off: people come from YC pages and portfolios.")
            return []
        watched = state.watched or watch_list(
            state.companies,
            run_date=state.run_date,
            active=state.policy.active_companies_per_day,
            rotation=state.policy.rotation_companies_per_day,
        )
        people: list[Person] = []
        async with self._sessions() as db:
            for domain in watched:
                company = by_domain.get(domain)
                if company is None:
                    continue
                try:
                    page = await people_api.read_company_people(
                        db, domain=domain, limit=PEOPLE_PAGE, cursor=None
                    )
                except AppError:
                    continue  # suppressed, unreadable, or reads paused
                except Exception as exc:  # noqa: BLE001 - one company never stops the rest
                    logger.warning(
                        "industry_refresh.people_failed",
                        extra={
                            "extra_fields": {
                                "industry": state.industry.slug,
                                **exception_fields(exc),
                            }
                        },
                    )
                    continue
                kept = 0
                for person in page.people:
                    picked = pick(person)
                    if picked is None:
                        continue
                    kind, role, url = picked
                    people.append(
                        Person(
                            key=stable_key("person", domain, person.display_name.casefold()),
                            name=person.display_name,
                            role=role,
                            kind=kind,
                            domain=domain,
                            company_name=company.name,
                            why=why(kind, role, company.name, company.problem),
                            source_url=url,
                            source="company_site",
                        )
                    )
                    kept += 1
                    if kept >= state.policy.max_people_per_company:
                        break
        return people


def _investors(
    state: RefreshState, listings: dict[str, list[str]], by_domain: dict[str, Company]
) -> list[Person]:
    """One entry per investor in our reviewed list whose own portfolio page
    lists companies of this industry, the ones backing most first."""
    backs: dict[str, list[str]] = defaultdict(list)
    for domain, slugs in listings.items():
        for slug in slugs:
            backs[slug].append(domain)
    people = []
    for slug, domains in sorted(backs.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        investor = INVESTORS.get(slug)
        if investor is None:
            continue
        names = [by_domain[d].name for d in sorted(domains)[:MAX_BACKS_SHOWN]]
        people.append(
            Person(
                key=stable_key("investor", slug),
                name=investor.name,
                role=f"Investor, {investor.stage}",
                kind="investor",
                why=investor_why(len(domains), names, state.industry.name),
                source_url=investor.portfolio_url,
                source="portfolio",
                backs=sorted(domains),
            )
        )
    return people
