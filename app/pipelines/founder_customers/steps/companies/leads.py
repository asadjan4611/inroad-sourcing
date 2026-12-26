"""Customer leads: what each source found, merged into one candidate
per company, filtered and scored. Pure: no network, no model, no database.

A lead is one source saying "this company may be a customer of this type,
because it matched this". Leads merge by website, or by name when a source
gave no website. The score counts how many sources found a company and how
specific the matches were; company words and funding only add to it."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field, replace

from app.pipelines.founder_customers.core.removed import (
    REMOVED_ALREADY_FOUND,
    REMOVED_COMPETITOR,
    REMOVED_EXCLUDED,
    REMOVED_NOT_COMPANY,
    REMOVED_OWN,
)
from app.pipelines.founder_customers.shared.site_lists import NOT_COMPETITOR_DOMAINS
from app.pipelines.founder_customers.shared.text import domain_of, name_key

# Sources, as the founder sees them in found_by.
JOB_POSTS = "job_posts"
HN_POSTS = "hn_posts"
COMPANY_DISCOVERY = "company_discovery"
WEB_SEARCH = "web_search"
COMPETITOR_CUSTOMERS = "competitor_customers"
GITHUB = "github"
YC = "yc"
BETALIST = "betalist"
# The group of our own-data searches, as it appears in notes.
OWN_DATA = "own_data"

SOURCE_NAMES = {
    JOB_POSTS: "job posts",
    HN_POSTS: "Hacker News hiring posts",
    COMPANY_DISCOVERY: "company discovery",
    WEB_SEARCH: "web search",
    COMPETITOR_CUSTOMERS: "a competitor's customer page",
    GITHUB: "GitHub",
    YC: "the YC directory",
    BETALIST: "BetaList",
    OWN_DATA: "our saved job posts, Hacker News posts and YC/BetaList companies",
}

# What a lead matched, and how much that says about a need.
NEED = "need"  # a need phrase
COMPETITOR = "competitor"  # names a competitor: already pays for this kind of product
ROLE = "role"  # hiring a role the need brings
ROLE_WORD = "role_word"  # hiring a job that shares only a word about the work with a role
NAMED = "named"  # named by a web result
CUSTOMER_OF = "customer_of"  # on a competitor's customer page: already buys
TECH = "tech"  # uses a technology (GitHub)

MATCH_POINTS = {CUSTOMER_OF: 4, COMPETITOR: 4, NEED: 2, ROLE: 2, ROLE_WORD: 1, NAMED: 2, TECH: 1}
SOURCE_POINTS = 3
# GitHub finds companies by the technology they use, which says little about
# a need, so it counts for less than the other sources.
WEAK_SOURCE_POINTS = {GITHUB: 1}
MAX_MATCH_POINTS = 8
FUNDED_POINTS = 2
PORTFOLIO_POINTS = 1
COMPANY_WORD_POINTS = 1


@dataclass(frozen=True)
class LeadProof:
    """Text exactly as the source gave it, and where it was read."""

    quote: str
    url: str
    date: str | None = None


@dataclass(frozen=True)
class Lead:
    source: str
    type_id: str
    name: str | None
    domain: str | None
    match: str
    match_kind: str
    proof: LeadProof | None = None


@dataclass
class Candidate:
    key: str
    name: str | None
    domain: str | None
    types: Counter[str] = field(default_factory=Counter)
    sources: set[str] = field(default_factory=set)
    # match text (casefolded) -> (kind, text as found)
    matches: dict[str, tuple[str, str]] = field(default_factory=dict)
    proofs: list[LeadProof] = field(default_factory=list)
    funded: bool = False
    in_portfolio: bool = False
    company_words: bool = False
    # (source, exact query or word) for every lead, in the order found.
    found_with: list[tuple[str, str]] = field(default_factory=list)

    @property
    def customer_type(self) -> str:
        return self.types.most_common(1)[0][0]

    @property
    def score(self) -> int:
        sources = sum(WEAK_SOURCE_POINTS.get(s, SOURCE_POINTS) for s in self.sources)
        matches = min(MAX_MATCH_POINTS, sum(MATCH_POINTS[k] for k, _ in self.matches.values()))
        boosts = (
            FUNDED_POINTS * self.funded
            + PORTFOLIO_POINTS * self.in_portfolio
            + COMPANY_WORD_POINTS * self.company_words
        )
        return sources + matches + boosts


def _add(candidate: Candidate, lead: Lead, max_proofs: int) -> None:
    candidate.types[lead.type_id] += 1
    candidate.sources.add(lead.source)
    candidate.matches.setdefault(lead.match.casefold(), (lead.match_kind, lead.match))
    if (lead.source, lead.match) not in candidate.found_with:
        candidate.found_with.append((lead.source, lead.match))
    if candidate.name is None and lead.name:
        candidate.name = lead.name
    proof = lead.proof
    if (
        proof is not None
        and len(candidate.proofs) < max_proofs
        and all(p.url != proof.url for p in candidate.proofs)
    ):
        candidate.proofs.append(proof)


def merge(leads: Iterable[Lead], *, max_proofs: int) -> list[Candidate]:
    """One candidate per website. A lead with only a name joins other
    name-only leads with the same name, never a website: a website is never
    guessed from a name (CLAUDE.md, HN rules)."""
    found: dict[str, Candidate] = {}
    for lead in leads:
        domain = domain_of(lead.domain)
        if domain:
            key = domain
        else:
            name = name_key(lead.name or "")
            if not name:
                continue
            key = f"name:{name}"
        candidate = found.setdefault(key, Candidate(key=key, name=lead.name, domain=domain))
        _add(candidate, lead, max_proofs)
    return list(found.values())


def with_website(candidate: Candidate, domain: str) -> Candidate:
    """The same company, now known by its website."""
    return replace(candidate, key=domain, domain=domain)


def merge_same_site(candidates: Iterable[Candidate], *, max_proofs: int) -> list[Candidate]:
    """Rows that now have the same website become one row with both sources,
    both queries and both proofs. A row without a website stays as it is."""
    found: dict[str, Candidate] = {}
    for candidate in candidates:
        first = found.get(candidate.key)
        if first is None:
            found[candidate.key] = candidate
            continue
        first.types.update(candidate.types)
        first.sources |= candidate.sources
        for key, match in candidate.matches.items():
            first.matches.setdefault(key, match)
        first.found_with += [w for w in candidate.found_with if w not in first.found_with]
        for proof in candidate.proofs:
            if len(first.proofs) < max_proofs and all(p.url != proof.url for p in first.proofs):
                first.proofs.append(proof)
        first.name = first.name or candidate.name
    return list(found.values())


def remove_not_customers(
    candidates: Iterable[Candidate],
    *,
    own_domain: str | None,
    own_name: str,
    competitor_domains: Iterable[str],
    competitor_names: Iterable[str],
    excluded_names: Iterable[str],
    known_domains: Iterable[str] = (),
    known_names: Iterable[str] = (),
) -> tuple[list[Candidate], Counter[str]]:
    """Drops the founder's own product, competitors, companies the founder
    excluded, companies an earlier search already found, and sites that are
    never a company (social, news, job boards)."""
    known_sites = {d for d in (domain_of(x) for x in known_domains) if d}
    known_keys = {name_key(n) for n in known_names} - {""}
    competitor_domains = {d for d in (domain_of(x) for x in competitor_domains) if d}
    competitor_keys = {name_key(n) for n in competitor_names} - {""}
    excluded_keys = {name_key(n) for n in excluded_names} - {""}
    own_key = name_key(own_name)
    kept: list[Candidate] = []
    removed: Counter[str] = Counter()
    for candidate in candidates:
        key = name_key(candidate.name or "")
        if (own_domain and candidate.domain == own_domain) or (key and key == own_key):
            removed[REMOVED_OWN] += 1
        elif candidate.domain in competitor_domains or key in competitor_keys:
            removed[REMOVED_COMPETITOR] += 1
        elif key and key in excluded_keys:
            removed[REMOVED_EXCLUDED] += 1
        elif candidate.domain in known_sites or (key and key in known_keys):
            removed[REMOVED_ALREADY_FOUND] += 1
        elif candidate.domain in NOT_COMPETITOR_DOMAINS:
            removed[REMOVED_NOT_COMPANY] += 1
        else:
            kept.append(candidate)
    return kept, removed


_SHOWN = frozenset({NEED, COMPETITOR, ROLE, ROLE_WORD, TECH})


NOTHING_KNOWN = "Looks like your kind of customer."


def why(candidate: Candidate) -> str:
    """What is known about this company, never written by a model. The founder reads it
    as the reason to write now, so how the search found it is left out."""
    shown = [text for kind, text in candidate.matches.values() if kind in _SHOWN][:3]
    customer_of = [text for kind, text in candidate.matches.values() if kind == CUSTOMER_OF]
    parts = []
    if customer_of:
        parts.append("Listed as a customer of " + ", ".join(customer_of[:2]) + ".")
    if shown:
        parts.append("Mentions " + ", ".join(f'"{t}"' for t in shown) + ".")
    if candidate.funded:
        parts.append("Raised funding in the last year.")
    return " ".join(parts) or NOTHING_KNOWN


_STOP_WORDS = frozenset(
    {"a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is", "of", "on",
     "or", "our", "the", "to", "we", "with", "your"}
)  # fmt: skip
_WORD = re.compile(r"[a-z0-9]+")


def words_close(phrase: str, passage: str) -> bool:
    """Every word of the phrase (stop words aside) is in the passage, give or
    take an ending ("migrate" finds "migrating"). The passage is the ~35
    words around the match, so this keeps a post where the words are close,
    not one where "achieve" and "SOC 2" are paragraphs apart."""
    found = _WORD.findall(passage.casefold())
    for word in _WORD.findall(phrase.casefold()):
        if word in _STOP_WORDS or len(word) < 2:
            continue
        stem = word[:5]
        if not any(
            other.startswith(stem) or (len(other) >= 4 and word.startswith(other))
            for other in found
        ):
            return False
    return True


def names_it(name: str, passage: str) -> bool:
    """The passage writes the name as a name. Searches ignore capitals, so
    without this a competitor called "Constant" matches "constant learning"."""
    written = re.findall(rf"(?<!\w){re.escape(name)}(?!\w)", passage, re.IGNORECASE)
    return any(found == name or not found.islower() for found in written)


def searchable_names(names: Iterable[str]) -> list[str]:
    """Competitor names safe to look for in other text: up to 4 words (longer
    is a page title, not a name), and a one-word name at least 5 letters, so
    "Chef" or "Wiz" don't match every post about cooking or wizards."""
    kept: list[str] = []
    for name in names:
        words = name.split()
        if not 1 <= len(words) <= 4:
            continue
        if len(words) == 1 and len(name) < 5:
            continue
        kept.append(name)
    return kept
