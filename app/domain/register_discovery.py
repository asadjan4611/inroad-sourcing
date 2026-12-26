"""Types shared by the company-register discovery sources. Pure."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any
from urllib.parse import urlsplit


class RegisterSource(StrEnum):
    SEC_EDGAR = "sec_edgar"
    IRELAND_CRO = "ireland_cro"
    SINGAPORE_ACRA = "singapore_acra"
    CANADA_CORPORATIONS = "canada_corporations"
    BLUESKY = "bluesky"
    UK_COMPANIES_HOUSE = "uk_companies_house"
    GITHUB_ORG = "github_org"
    NL_IND = "nl_ind"
    SBIR = "sbir"
    YC = "yc"
    BETALIST = "betalist"
    # Free open-data sources (app/discovery/open_sources/).
    NORWAY_BRREG = "norway_brreg"
    FINLAND_PRH = "finland_prh"
    CZECH_ARES = "czech_ares"
    ESTONIA_ARIREGISTER = "estonia_ariregister"
    GLEIF_LEI = "gleif_lei"
    EU_CORDIS = "eu_cordis"
    US_USASPENDING = "us_usaspending"
    EU_TED = "eu_ted"
    FRANCE_SIRENE = "france_sirene"
    ISRAEL_COMPANIES = "israel_companies"
    EIC_ACCELERATOR = "eic_accelerator"
    ATS_BOARD_LIST = "ats_board_list"
    NIH_REPORTER = "nih_reporter"
    INNOVATE_UK = "innovate_uk"
    WIKIDATA_FOUNDERS = "wikidata_founders"
    REMOTIVE_JOBS = "remotive_jobs"
    REMOTEOK_JOBS = "remoteok_jobs"
    HN_HIRING_CONTACTS = "hn_hiring_contacts"
    JOBBOARD_DEUTSCHLAND = "jobboard_deutschland"
    WORKINLUXEMBOURG_JOBS = "workinluxembourg_jobs"
    JOBTECH_SE = "jobtech_se"
    WEWORKREMOTELY = "weworkremotely"
    HIMALAYAS = "himalayas"
    JOBICY = "jobicy"
    WORKINGNOMADS = "workingnomads"
    MYJOBMAG = "myjobmag"
    NODESK = "nodesk"
    LANDINGJOBS = "landingjobs"
    # Seeds for an industry a person asked for (app/pipelines/industry_explore/
    # steps/seed/): one Olostep search run and Wikidata's industry field.
    OLOSTEP_INDUSTRY = "olostep_industry"
    WIKIDATA_INDUSTRY = "wikidata_industry"
    # The merged company CSV, loaded by hand (scripts/load_company_dataset.py).
    COMPANY_DATASET = "company_dataset"


# Leads only Industry Explore reads: its seeds and the loaded company file.
# Register processing, ATS probing and the visa sponsor match skip them, so
# they never get paid research or push other sources' leads out.
EXPLORE_ONLY_SOURCES: tuple[str, ...] = (
    RegisterSource.OLOSTEP_INDUSTRY.value,
    RegisterSource.WIKIDATA_INDUSTRY.value,
    RegisterSource.COMPANY_DATASET.value,
)


@dataclass(frozen=True)
class RegisterEntry:
    """One raw lead: a company named by a public register.

    `domain` is filled only when the source itself publishes the company's
    website (normalised with company_host); it is never guessed from a name."""

    source: str
    external_id: str
    company_name: str
    country: str
    region: str | None = None
    industry_hint: str | None = None
    raw_data: dict[str, Any] = field(default_factory=dict)
    domain: str | None = None  # set when the register already names the website


# Registers carry no industry field, so a name word is only a cheap first
# filter. Whole words match exactly; the stems match as word prefixes.
_TECH_WORDS = frozenset({"ai", "data", "labs", "systems", "tech", "saas"})
_TECH_STEMS = ("software", "technolog", "digital", "cloud", "cyber", "robot", "analytic", "fintech")


def looks_like_tech(name: str) -> bool:
    words = [w.strip(".,&()'\"").lower() for w in name.replace("-", " ").split()]
    return any(w in _TECH_WORDS or w.startswith(_TECH_STEMS) for w in words)


# Hosts that are never a company's own site.
_NOT_COMPANY_HOSTS = frozenset(
    {
        "bsky.app",
        "bsky.social",
        "twitter.com",
        "x.com",
        "linkedin.com",
        "github.com",
        "github.io",
        "youtube.com",
        "youtu.be",
        "instagram.com",
        "facebook.com",
        "medium.com",
        "substack.com",
        "t.co",
        "bit.ly",
        "lnkd.in",
        "indeed.com",
        "glassdoor.com",
        "npmjs.com",
        "pypi.org",
    }
)


def company_host(url: str) -> str | None:
    """The link's host when it could be a company site, else None."""
    host = (urlsplit(url).hostname or "").lower().removeprefix("www.")
    if not host or "." not in host:
        return None
    if host in _NOT_COMPANY_HOSTS or any(host.endswith("." + h) for h in _NOT_COMPANY_HOSTS):
        return None
    return host
