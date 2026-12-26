"""Applies the deciding model's verdicts (step 6). The model proposes; these
rules hold: a customer it forgot stays, a kind the founder did not exclude is
never removed for its kind, and a quote counts only when those exact words
were in what was read. Pure."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence

from app.pipelines.founder_customers.core.removed import (
    REMOVED_AGENCY,
    REMOVED_CHAIN,
    REMOVED_CLOSED,
    REMOVED_COMPETITOR,
    REMOVED_GIANT,
    REMOVED_GOVERNMENT,
    REMOVED_NOT_A_FIT,
    REMOVED_NOT_COMPANY,
    REMOVED_WRONG_PLACE,
)
from app.pipelines.founder_customers.schemas.customer_search import (
    ContactRoute,
    FoundCustomer,
    Proof,
)
from app.pipelines.founder_customers.schemas.verdicts import Verdict
from app.pipelines.founder_customers.shared.text import clean_terms, quote_of
from app.pipelines.founder_customers.steps.companies.leads import NOTHING_KNOWN
from app.pipelines.founder_customers.steps.research.page_text import PageText
from app.pipelines.founder_customers.steps.research.people import CompanyStaff, Staff
from app.pipelines.founder_customers.steps.research.prompt import CustomerFacts
from app.pipelines.founder_customers.steps.research.titles import fit_of, level_of

REASONS = {
    "not_a_fit": REMOVED_NOT_A_FIT,
    "competitor": REMOVED_COMPETITOR,
    "giant": REMOVED_GIANT,
    "chain": REMOVED_CHAIN,
    "agency": REMOVED_AGENCY,
    "government": REMOVED_GOVERNMENT,
    "closed": REMOVED_CLOSED,
    "wrong_place": REMOVED_WRONG_PLACE,
    "not_real": REMOVED_NOT_COMPANY,
}
# Removed only when the founder asked for it (brief.exclude.kinds).
ONLY_IF_EXCLUDED = frozenset({REMOVED_GIANT, REMOVED_CHAIN, REMOVED_AGENCY, REMOVED_GOVERNMENT})
# What a group or a person can be removed for: the rest are about businesses.
GROUP_REASONS = frozenset(
    {REMOVED_NOT_A_FIT, REMOVED_NOT_COMPANY, REMOVED_WRONG_PLACE, REMOVED_CLOSED}
)
MAX_WHY_CHARS = 200
# Shorter is a name or a menu word, which shows nothing.
MIN_QUOTE_CHARS = 12
# Best first: shown by its own words, said but not shown, not checked.
STRONG, POSSIBLE, UNCHECKED = 0, 1, 2


def ordered_staff(
    staff: Iterable[Staff], buyer_titles: Iterable[str], *, limit: int
) -> tuple[Staff, ...]:
    """The wanted title itself first, then a senior person of the same team,
    then the leader of the company, then the rest by seniority; at most
    `limit`. Rank words alone never make a match."""
    wanted = list(buyer_titles)

    def key(person: Staff) -> tuple[int, int, int, str]:
        fit, position = fit_of(person.title, person.seniority, wanted)
        return (-fit, position, level_of(person.seniority), person.title)

    return tuple(sorted(staff, key=key)[:limit])


def with_people(customer: FoundCustomer, company: CompanyStaff | None) -> FoundCustomer:
    """What the search found of its people: only that someone was found."""
    if company is None or not company.found:
        return customer
    return customer.model_copy(update={"contact": ContactRoute(people_found=True)})


def _buyer(verdict: Verdict, facts: CustomerFacts) -> Staff | None:
    """The person the model chose, only when the number is on that customer's
    own PEOPLE line."""
    return facts.people[verdict.person - 1] if 1 <= verdict.person <= len(facts.people) else None


def _plain(text: str) -> str:
    return " ".join(text.split()).casefold()


def _read_proof(
    quote: str, facts: CustomerFacts, pages: Sequence[PageText], max_chars: int
) -> Proof | None:
    """The quote with the page it is on, when the model was shown those words
    in one line of it."""
    wanted = _plain(quote)
    if len(wanted) < MIN_QUOTE_CHARS or not any(wanted in _plain(x) for x in facts.lines):
        return None
    for page in pages:
        if wanted in _plain(f"{page.title} - {page.description}") or wanted in _plain(page.text):
            return Proof(quote=quote_of(quote, max_chars), url=page.url)
    return None


def _was_found_with(quote: str, customer: FoundCustomer) -> bool:
    wanted = _plain(quote)
    return len(wanted) >= MIN_QUOTE_CHARS and any(wanted in _plain(p.quote) for p in customer.proof)


def _kept(
    verdict: Verdict,
    facts: CustomerFacts,
    pages: Sequence[PageText],
    max_chars: int,
    max_proofs: int,
) -> tuple[int, FoundCustomer]:
    customer = facts.customer
    if (buyer := _buyer(verdict, facts)) is not None:
        customer = customer.model_copy(
            update={"contact": customer.contact.model_copy(update={"buyer_id": buyer.person_id})}
        )
    proof = _read_proof(verdict.quote, facts, pages, max_chars)
    shown = proof is not None or _was_found_with(verdict.quote, customer)
    if not shown:
        # Nothing read backs the model's sentence, so it isn't shown either.
        return POSSIBLE, customer
    [why] = clean_terms([verdict.why], limit=1, max_chars=MAX_WHY_CHARS) or [""]
    changes: dict[str, object] = {}
    if why:
        known = "" if customer.why == NOTHING_KNOWN else f" {customer.why}"
        changes["why"] = f"{why.rstrip('.')}.{known}"
    if proof is not None:
        changes["proof"] = [proof, *customer.proof][:max_proofs]
    fit = STRONG if verdict.fit.strip().casefold() == "strong" else POSSIBLE
    return fit, customer.model_copy(update=changes)


def _is_giant(verdict: Verdict, giant_staff: int) -> bool:
    return verdict.size.strip().casefold() == "giant" or verdict.staff >= giant_staff


def _removed_for(
    verdict: Verdict, customer: FoundCustomer, excluded: set[str], giant_staff: int
) -> str | None:
    """The reason that holds, or None when the customer stays."""
    looks_at_size = customer.kind == "company" and REMOVED_GIANT in excluded
    if looks_at_size and _is_giant(verdict, giant_staff):
        return REMOVED_GIANT
    if verdict.keep:
        return None
    reason = REASONS.get(verdict.reason.strip().casefold(), REMOVED_NOT_A_FIT)
    if customer.kind in ("community", "person") and reason not in GROUP_REASONS:
        return None
    return reason if reason not in ONLY_IF_EXCLUDED or reason in excluded else None


def decide(
    sent: Sequence[CustomerFacts],
    verdicts: Iterable[Verdict],
    *,
    pages: dict[int, list[PageText]],
    excluded_kinds: Iterable[str],
    max_quote_chars: int,
    max_proofs: int,
    giant_staff: int,
) -> tuple[list[FoundCustomer], Counter[str], int]:
    """(kept, removed by reason, how many the model gave no verdict for).
    Kept customers are ranked again: strong ones first, and within the same
    fit the earlier rank stands."""
    by_number: dict[int, Verdict] = {}
    for given in verdicts:
        by_number.setdefault(given.number, given)
    excluded = set(excluded_kinds)
    removed: Counter[str] = Counter()
    kept: list[tuple[int, int, FoundCustomer]] = []
    missing = 0
    for facts in sent:
        verdict = by_number.get(facts.number)
        if verdict is None:
            missing += 1
            kept.append((UNCHECKED, facts.customer.rank, facts.customer))
            continue
        reason = _removed_for(verdict, facts.customer, excluded, giant_staff)
        if reason is not None:
            removed[reason] += 1
            continue
        fit, customer = _kept(
            verdict, facts, pages.get(facts.number, []), max_quote_chars, max_proofs
        )
        kept.append((fit, customer.rank, customer))
    kept.sort(key=lambda entry: entry[:2])
    return (
        [c.model_copy(update={"rank": i + 1}) for i, (_, _, c) in enumerate(kept)],
        removed,
        missing,
    )
