"""Customer search, stage 3: company candidates from every source,
merged into one per company, filtered and ranked."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime

import pytest

from app.models.domain_job_board import DomainJobBoard
from app.models.job_board import JobBoard
from app.models.job_posting import JobPosting
from app.models.portfolio import PortfolioEntry
from app.models.register_discovery import RegisterDiscovery
from app.pipelines.founder_customers.core.policy import CustomerSearchPolicy
from app.pipelines.founder_customers.core.state import SearchState
from app.pipelines.founder_customers.db import company_leads as leads_db
from app.pipelines.founder_customers.schemas.company_leads import LeadPick
from app.pipelines.founder_customers.schemas.customer_search import (
    CustomerSearchBrief,
    FoundCompetitor,
)
from app.pipelines.founder_customers.schemas.plan import SearchPlan
from app.pipelines.founder_customers.shared.result_items import ResultItem
from app.pipelines.founder_customers.steps.companies.customer_pages import (
    customer_names,
    customers_link,
)
from app.pipelines.founder_customers.steps.companies.leads import (
    COMPANY_DISCOVERY,
    COMPETITOR,
    COMPETITOR_CUSTOMERS,
    CUSTOMER_OF,
    GITHUB,
    JOB_POSTS,
    NEED,
    ROLE,
    TECH,
    WEB_SEARCH,
    Lead,
    LeadProof,
    merge,
    names_it,
    remove_not_customers,
    searchable_names,
    why,
    words_close,
)
from app.pipelines.founder_customers.steps.companies.rules import PageItem, leads_from_picks
from app.pipelines.founder_customers.steps.companies.sources.base import LeadContext
from app.pipelines.founder_customers.steps.companies.sources.competitor_customers import (
    CompetitorCustomers,
)
from app.pipelines.founder_customers.steps.companies.sources.discovery import discovery_request
from app.pipelines.founder_customers.steps.companies.sources.own_data import (
    JobPostLeads,
    OwnDataLeads,
    RegisterLeads,
)
from app.pipelines.founder_customers.steps.companies.sources.web_results import (
    WebResults,
    web_queries,
)
from app.pipelines.founder_customers.steps.companies.stage import (
    SOURCE_FAILED_NOTE,
    CandidateStage,
    company_types,
)
from app.pipelines.founder_customers.steps.one_list.rules import choose
from app.pipelines.founder_customers.steps.one_list.stage import (
    NONE_FOUND_NOTE,
    OneListStage,
    OwnDataBoosts,
)
from tests.founder_customers.test_plan import BRIEF, GOOD

POLICY = CustomerSearchPolicy()
TYPE = "moving-to-containers"


def lead(
    source=JOB_POSTS,
    domain="acme.io",
    name=None,
    match="migrate to Kubernetes",
    kind=NEED,
    url="https://boards.example/acme/1",
) -> Lead:
    return Lead(source, TYPE, name, domain, match, kind, LeadProof("We migrate to Kubernetes", url))


def brief(**product) -> CustomerSearchBrief:
    data = {**BRIEF, "product": {**BRIEF["product"], **product}}
    return CustomerSearchBrief.model_validate(data)


def state_with_plan() -> SearchState:
    return SearchState(brief=brief(website="https://labsprint.example"), plan=SearchPlan(**GOOD))


def context(**overrides) -> LeadContext:
    state = state_with_plan()
    values = dict(
        brief=state.brief,
        types=company_types(state),
        competitors=[FoundCompetitor(name="KodeKloud", website="https://kodekloud.com", about="x")],
        countries=[],
        policy=POLICY,
    )
    return LeadContext(**{**values, **overrides})


# --- merging, filtering, ranking ----------------------------------------------------------


def test_leads_for_the_same_website_become_one_candidate_with_every_source():
    candidates = merge(
        [
            lead(),
            lead(
                source=COMPANY_DISCOVERY,
                domain="https://www.acme.io/jobs",
                match="Platform Engineer",
                kind=ROLE,
                url="https://x/2",
            ),
        ],
        max_proofs=3,
    )

    [acme] = candidates
    assert acme.domain == "acme.io"
    assert acme.sources == {JOB_POSTS, COMPANY_DISCOVERY}
    assert len(acme.proofs) == 2


def test_a_name_only_lead_never_gets_a_website_from_its_name():
    candidates = merge(
        [lead(), lead(source=COMPETITOR_CUSTOMERS, domain=None, name="Acme", kind=CUSTOMER_OF)],
        max_proofs=3,
    )

    assert sorted((c.name or "", c.domain or "") for c in candidates) == [
        ("", "acme.io"),
        ("Acme", ""),
    ]


def everyone(candidates):
    return choose(candidates, limit=10, per_search=50, max_from_customer_pages=10)


def test_more_sources_and_stronger_matches_rank_first_and_github_counts_less():
    candidates = merge(
        [
            lead(domain="one-source.io"),
            lead(domain="two-sources.io"),
            lead(
                source=COMPANY_DISCOVERY,
                domain="two-sources.io",
                match="DevOps Engineer",
                kind=ROLE,
            ),
            lead(source=GITHUB, domain="github-only.io", match="docker", kind=TECH),
        ],
        max_proofs=3,
    )

    assert [c.domain for c in everyone(candidates)] == [
        "two-sources.io",
        "one-source.io",
        "github-only.io",
    ]


def test_famous_names_from_customer_pages_do_not_crowd_out_companies_with_a_need():
    def from_page(name: str) -> Lead:
        return lead(COMPETITOR_CUSTOMERS, None, name, "Datadog", CUSTOMER_OF)

    candidates = merge(
        [
            *(from_page(f"Famous {n}") for n in range(5)),
            from_page("Both"),
            lead(WEB_SEARCH, None, "Both"),
            lead(domain="need-1.io"),
            lead(domain="need-2.io"),
        ],
        max_proofs=3,
    )

    def names(limit: int) -> list[str]:
        best = choose(candidates, limit=limit, per_search=50, max_from_customer_pages=2)
        return [c.domain or c.name for c in best]

    # "Both" has a second source, so it is not held to the limit.
    top = ["Both", "Famous 0", "Famous 1", "need-1.io", "need-2.io"]
    assert names(5) == top
    # With room left, the ones that waited still come.
    assert names(7) == [*top, "Famous 2", "Famous 3"]


def test_own_product_competitors_excluded_companies_and_non_companies_are_removed():
    candidates = merge(
        [
            lead(domain="labsprint.example"),
            lead(domain="kodekloud.com"),
            lead(domain="udemy.com"),
            lead(domain="reddit.com"),
            lead(domain="acme.io"),
        ],
        max_proofs=3,
    )
    for c in candidates:
        c.name = {"udemy.com": "Udemy"}.get(c.domain, c.name)

    kept, removed = remove_not_customers(
        candidates,
        own_domain="labsprint.example",
        own_name="LabSprint",
        competitor_domains=["https://kodekloud.com"],
        competitor_names=["KodeKloud"],
        excluded_names=["Udemy"],
    )

    assert [c.domain for c in kept] == ["acme.io"]
    assert removed == {"own_product": 1, "competitors": 1, "excluded": 1, "not_companies": 1}


def test_the_why_line_says_what_is_known_not_how_it_was_found():
    [candidate] = merge(
        [lead(), lead(source=COMPETITOR_CUSTOMERS, match="Vanta", kind=CUSTOMER_OF)],
        max_proofs=3,
    )
    candidate.funded = True

    assert why(candidate) == (
        "Listed as a customer of Vanta. "
        'Mentions "migrate to Kubernetes". Raised funding in the last year.'
    )


def test_a_need_phrase_counts_only_when_its_words_are_close():
    assert words_close("migrate to Kubernetes", "we are migrating our services to Kubernetes")
    assert not words_close("achieve SOC 2", "About us. We build security tools for SOC 2 teams")


def test_a_competitor_named_like_an_ordinary_word_must_be_written_as_a_name():
    assert not names_it("Constant", "You enjoy constant learning.")
    assert names_it("Constant", "Experience with Vanta or Constant.")
    assert names_it("NetData", "We run Netdata on every host.")
    assert names_it("dbt", "You know dbt well.")
    assert not names_it("Scrut", "Scrutiny of every change.")


def test_short_or_title_like_competitor_names_are_not_searched():
    assert searchable_names(
        ["Wiz", "Chef", "Vanta", "New Relic", "Practice Docker With Our Free Labs"]
    ) == ["Vanta", "New Relic"]


# --- competitors' customer pages ------------------------------------------------------------

HOME = """[Product](/product) [Customers](/customers) [Blog](https://vanta.com/blog)
[Case study: Acme](https://vanta.com/case-studies/acme)"""

PAGE = """# Trusted by 10,000 companies
![Acme logo](https://cdn.vanta.com/acme.svg) ![Beta Corp](https://cdn/beta.png)
![logo](https://cdn/x.png) ![Vanta logo](https://cdn/v.png) ![G2 badge](https://cdn/g2.png)
[Gamma](https://gamma.io) [Pricing](/pricing) [Read the story](/customers/acme)"""


def test_the_customers_page_is_found_on_the_competitors_own_site():
    assert customers_link(HOME, "https://www.vanta.com") == "https://www.vanta.com/customers"
    assert (
        customers_link(
            "[About](/about) [Elsewhere](https://other.com/customers)", "https://vanta.com"
        )
        is None
    )


def test_names_come_from_logo_texts_and_links_to_other_sites_without_noise():
    names = customer_names(PAGE, "https://vanta.com/customers", competitor="Vanta", limit=40)

    assert names == ["Acme", "Beta Corp", "Gamma"]


# --- the model's picks ----------------------------------------------------------------------

RESULTS = [
    ResultItem(
        number=1,
        type_id=TYPE,
        query="q",
        domain="news.example",
        url="https://news.example/a",
        title="Acme moves to Kubernetes",
        snippet="...",
    ),
    ResultItem(
        number=2,
        type_id=TYPE,
        query="q",
        domain="beta.io",
        url="https://beta.io/",
        title="Beta | Cloud platform",
        snippet="We run on k8s",
    ),
]
PAGES = [PageItem(1, "Vanta", "https://vanta.com/customers", ("Acme", "Gamma"))]


def picks(*items: dict) -> list[Lead]:
    return leads_from_picks(
        [LeadPick(**item) for item in items],
        results=RESULTS,
        pages=PAGES,
        type_ids={TYPE},
        max_quote_chars=300,
    )


def test_a_pick_must_be_written_in_its_result_or_listed_on_its_page():
    found = picks(
        {"name": "Acme", "type": TYPE, "result": 1},
        {"name": "Invented Co", "type": TYPE, "result": 1},
        {"name": "Gamma", "type": TYPE, "page": 1},
        {"name": "Delta", "type": TYPE, "page": 1},
        {"name": "Acme", "type": "not-a-type", "result": 1},
    )

    assert [(lead.source, lead.name) for lead in found] == [
        (WEB_SEARCH, "Acme"),
        (COMPETITOR_CUSTOMERS, "Gamma"),
    ]


def test_a_website_comes_only_from_a_result_that_is_the_companys_own_site():
    [news, own] = picks(
        {"name": "Acme", "type": TYPE, "result": 1},
        {"name": "Beta", "type": TYPE, "result": 2, "own_site": True},
    )

    assert (news.domain, own.domain) == (None, "beta.io")
    assert own.proof.quote == "Beta | Cloud platform"


# --- what each source is asked ----------------------------------------------------------------


def test_discovery_gets_the_types_roles_and_tech_terms_and_skips_competitors():
    request = discovery_request(context(), exclude=["kodekloud.com"])

    assert request.roles == ("Platform Engineer",)
    assert request.keywords == ("kubernetes", "docker")
    assert request.locations == ("Lahore", "Pakistan")
    assert request.exclude_domains == ("kodekloud.com",)


def test_web_searches_are_capped_by_the_policy():
    assert web_queries(context()) == [(TYPE, "companies migrating to Kubernetes")]


# --- our own data -------------------------------------------------------------------------------


async def _seed_post(db, *, domain: str, title: str, text: str, country: str | None = "US"):
    now = datetime.now(UTC)
    board = JobBoard(provider="greenhouse", region="us", board_token=domain, board_token_key=domain)
    db.add(board)
    await db.flush()
    db.add(
        DomainJobBoard(
            domain=domain,
            board_id=board.id,
            first_discovered_at=now,
            last_discovered_at=now,
            discovery_source="site_link",
        )
    )
    db.add(
        JobPosting(
            board_id=board.id,
            external_id=str(uuid.uuid4()),
            title=title,
            source_url=f"https://boards.example/{domain}",
            content_hash="h",
            description_text=text,
            country=country,
            first_seen_at=now,
            last_seen_at=now,
        )
    )
    await db.flush()


@pytest.fixture
def sessions(db_session):
    @asynccontextmanager
    async def factory():
        yield db_session

    return factory


async def test_job_posts_with_the_need_phrase_close_together_are_leads(db_session, sessions):
    await _seed_post(
        db_session,
        domain="acme.io",
        title="Platform Engineer",
        text="You will help us migrate to Kubernetes across all services.",
    )
    await _seed_post(
        db_session,
        domain="far.io",
        title="Engineer",
        text="We migrate data. " + "Other work. " * 40 + "Kubernetes is a plus.",
    )

    leads = await OwnDataLeads(sessions, [JobPostLeads()]).find(context())

    found = {(lead.domain, lead.match) for lead in leads}
    assert ("acme.io", "migrate to Kubernetes") in found
    assert not any(domain == "far.io" for domain, _ in found)
    [acme] = [lead for lead in leads if lead.domain == "acme.io"]
    assert "migrate to Kubernetes" in acme.proof.quote


async def test_a_job_post_naming_a_competitor_is_a_lead(db_session, sessions):
    await _seed_post(
        db_session, domain="beta.io", title="DevOps", text="We train on KodeKloud labs."
    )

    leads = await OwnDataLeads(sessions, [JobPostLeads()]).find(context())

    assert [(lead.domain, lead.match_kind) for lead in leads] == [("beta.io", COMPETITOR)]


async def test_job_posts_outside_the_founders_countries_are_skipped(db_session, sessions):
    await _seed_post(
        db_session, domain="de.io", title="x", text="migrate to Kubernetes", country="DE"
    )

    assert await OwnDataLeads(sessions, [JobPostLeads()]).find(context(countries=["PK"])) == []


async def test_yc_companies_whose_description_has_a_need_phrase_are_leads(db_session, sessions):
    db_session.add(
        RegisterDiscovery(
            source="yc",
            external_id="acme",
            company_name="Acme",
            country="US",
            domain="acme.io",
            raw_data={"one_liner": "Helps teams migrate to Kubernetes"},
        )
    )
    await db_session.flush()

    [found] = await OwnDataLeads(sessions, [RegisterLeads()]).find(context())

    assert (found.source, found.domain, found.proof.url) == (
        "yc",
        "acme.io",
        "https://www.ycombinator.com/companies/acme",
    )


async def test_portfolio_companies_get_a_boost(db_session):
    now = datetime.now(UTC)
    db_session.add(
        PortfolioEntry(
            investor_slug="a16z",
            domain="acme.io",
            url="https://acme.io",
            baseline=True,
            first_seen_at=now,
            last_seen_at=now,
        )
    )
    await db_session.flush()

    assert await leads_db.in_portfolios(db_session, domains=["acme.io", "other.io"]) == {"acme.io"}


# --- the stage ----------------------------------------------------------------------------------


class FakeSource:
    def __init__(self, name: str, leads: list[Lead], failed: bool = False) -> None:
        self.name = name
        self._leads = leads
        self.failed = failed

    async def find(self, context: LeadContext) -> list[Lead]:
        return self._leads


async def collect(sources, state, boosts=None):
    """The company searches, then the one list."""
    await CandidateStage(sources, POLICY).run(state)
    await OneListStage(boosts, None, None, POLICY).run(state)


async def test_the_stage_lists_ranked_customers_with_their_sources_and_proof():
    state = state_with_plan()
    state.competitors = [
        FoundCompetitor(name="KodeKloud", website="https://kodekloud.com", about="x")
    ]
    sources = [
        FakeSource(JOB_POSTS, [lead(), lead(domain="kodekloud.com"), lead(domain="small.io")]),
        FakeSource(
            COMPANY_DISCOVERY,
            [lead(source=COMPANY_DISCOVERY, match="Platform Engineer", kind=ROLE)],
        ),
        FakeSource(GITHUB, [], failed=True),
    ]

    await collect(sources, state)

    assert [(c.rank, c.url) for c in state.customers] == [
        (1, "https://acme.io"),
        (2, "https://small.io"),
    ]
    top = state.customers[0]
    assert top.found_by == [COMPANY_DISCOVERY, JOB_POSTS]
    assert top.customer_type == TYPE and top.proof
    assert state.candidates_seen == 3
    assert state.removed == {"competitors": 1}
    assert state.notes == [SOURCE_FAILED_NOTE.format(names="GitHub")]


async def test_with_no_leads_the_stage_says_so():
    state = state_with_plan()

    await collect([FakeSource(JOB_POSTS, [])], state)

    assert state.customers == [] and state.notes == [NONE_FOUND_NOTE]


async def test_a_brief_without_company_types_is_left_to_later_stages():
    state = state_with_plan()
    state.plan = SearchPlan(**{**GOOD, "customer_types": GOOD["customer_types"][1:]})

    await collect([FakeSource(JOB_POSTS, [lead()])], state)

    assert state.customers == [] and state.notes == []


async def test_boosts_raise_a_funded_company(db_session, sessions, monkeypatch):
    state = state_with_plan()
    sources = [FakeSource(JOB_POSTS, [lead(domain="a.io"), lead(domain="b.io")])]

    async def funded(db, *, domains, since):
        return {"b.io"}

    monkeypatch.setattr(leads_db, "funded", funded)
    await collect(sources, state, OwnDataBoosts(sessions))

    assert [c.url for c in state.customers] == ["https://b.io", "https://a.io"]


# --- speed and rate limits ------------------------------------------------------------------


async def test_the_job_post_search_uses_the_full_text_index(db_session):
    from sqlalchemy import literal_column, select, text

    from app.models.job_posting import SEARCH_DOCUMENT, SEARCH_WHERE, JobPosting

    await db_session.execute(text("SET LOCAL enable_seqscan = off"))
    query = select(JobPosting.id).where(
        literal_column(SEARCH_WHERE),
        literal_column(SEARCH_DOCUMENT).op("@@")(text("plainto_tsquery('english', 'kubernetes')")),
    )
    compiled = query.compile(compile_kwargs={"literal_binds": True})
    plan = "\n".join(row[0] for row in await db_session.execute(text(f"EXPLAIN {compiled}")))

    assert "job_postings_search_idx" in plan


class RateLimitedOnce:
    def __init__(self) -> None:
        self.calls = 0

    async def generate_structured(self, *, system_prompt, source_data, schema):
        from app.domain.llm import LLMRateLimitError, LLMStructuredResult

        self.calls += 1
        if self.calls == 1:
            raise LLMRateLimitError("slow down")
        value = schema.model_validate({"companies": [{"name": "Acme", "type": TYPE, "result": 1}]})
        return LLMStructuredResult(
            value=value, provider="f", model="f", input_tokens=1, output_tokens=1, latency_ms=1
        )


class OneResult:
    async def search(self, query):
        from app.domain.olostep import SearchHit

        return [SearchHit("https://news.example/a", "Acme moves to Kubernetes", "...")]


async def test_the_lead_reading_call_waits_out_one_rate_limit():
    from app.domain.olostep import OlostepCallBudget
    from app.pipelines.founder_customers.shared.web_search import WebSearch
    from app.pipelines.founder_customers.steps.companies.sources.named import NamedLeads

    waited: list[float] = []

    async def sleep(seconds: float) -> None:
        waited.append(seconds)

    model = RateLimitedOnce()
    web = WebResults(WebSearch(OneResult(), OlostepCallBudget(5)))
    source = NamedLeads(web, CompetitorCustomers(None, None, None), model, sleep=sleep)

    leads = await source.find(context())

    assert [lead.name for lead in leads] == ["Acme"]
    assert (model.calls, waited) == (2, [POLICY.rate_limit_wait_seconds])
