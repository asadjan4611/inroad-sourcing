"""The one summary call: what the founder's site says about its product.
Shaped after findaly's understandProduct, with one change: every answer
gives the exact words it came from, so code can check them (rules.py)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, Field

from app.domain.extraction import ValidatedFact
from app.domain.website_crawl import CleanDocument


class Quoted(BaseModel):
    text: str = Field(max_length=300, description="The answer, in plain words")
    quote: str = Field(
        max_length=300,
        description="Exact words copied from one page above that show the answer. Empty if none",
    )


class Segment(BaseModel):
    name: str = Field(
        max_length=120,
        description=(
            "A kind of business that would buy and use this product, named by what that business "
            "does so a stranger could search for it. Never a business that sells this kind of "
            'product: for a booking tool "recruiting agencies", never "scheduling software" and '
            'never "SaaS companies"'
        ),
    )
    why: str = Field(max_length=200, description="Why they need it, in one short sentence")
    quote: str = Field(
        max_length=300, description="Exact words from a page that support it, or empty"
    )


class ProductAnswer(BaseModel):
    name: Quoted | None = None
    one_liner: Quoted | None = Field(
        default=None, description="What it does and for whom, in at most 2 short sentences"
    )
    category: Quoted | None = Field(
        default=None, description='2 to 5 words a buyer would search, like "web scraping API"'
    )
    kind: Literal["software", "physical", "service"] | None = None
    price: Quoted | None = Field(
        default=None, description="The starting price or plans, as written"
    )
    who_pays: list[Quoted] = Field(
        default_factory=list, max_length=5, description="Job titles of the people who buy it"
    )
    features: list[Quoted] = Field(default_factory=list, max_length=8)
    works_with: list[Quoted] = Field(
        default_factory=list, max_length=8, description="Tools or platforms it connects to"
    )
    strongest_claim: Quoted | None = Field(
        default=None, description="The one result or number the site is proudest of"
    )
    customers_named: list[str] = Field(
        default_factory=list,
        max_length=20,
        description="Companies the site names as customers or shows as logos",
    )
    segments: list[Segment] = Field(default_factory=list, max_length=4)


SYSTEM_PROMPT = """You read a company's own website and describe its product
for a founder who will check every line.
Use only the pages given. Copy each quote exactly as written on one page, so it can be found again.
Leave an answer out when the pages do not say it. Never guess a price or a customer name.
Segments may be your own judgement; give a quote when a page supports them."""

_ORDER = {"home": 0, "product": 1, "products": 1, "customers": 2, "about": 3, "company": 3}


def source_data(
    documents: Sequence[CleanDocument], facts: Sequence[ValidatedFact], *, room: int
) -> str:
    """The checked facts first, then each page, best first, cut to fit."""
    lines = ["Facts already checked on the site:"]
    for fact in facts:
        value = fact.value.get("text") or fact.value.get("name") or ""
        if value:
            lines.append(f"- {fact.fact_type.value}: {value}")
    head = "\n".join(lines) + "\n\n"
    pages = sorted(documents, key=lambda d: _ORDER.get(d.page_type.value, 9))
    share = max(0, (room - len(head.encode())) // max(1, len(pages)))
    cut = max(0, share - 200)
    parts = [
        f'<page url="{d.final_url}" title="{d.title or ""}">\n{d.clean_text[:cut]}\n</page>'
        for d in pages
    ]
    return head + "\n".join(parts)
