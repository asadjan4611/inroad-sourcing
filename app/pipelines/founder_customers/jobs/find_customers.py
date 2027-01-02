"""arq job for a customer search. Claims the search, runs the staged
pipeline (app/pipelines/founder_customers/) under the policy's deadline, and
records the outcome with the claim held. Re-checks the enable flag at run
time: a job queued while enabled does nothing once disabled."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable
from datetime import timedelta
from typing import Any, Protocol, TypeVar
from uuid import UUID

from app.core.database import async_session_factory
from app.core.olostep_cache import RedisOlostepCache
from app.core.olostep_gate import OlostepGate
from app.core.settings import settings
from app.discovery.github_orgs import auth_headers
from app.domain.company_discovery import DiscoveryRequest, DiscoveryResult
from app.domain.llm import LLMCallBudget, LLMError, StructuredLLMProvider
from app.domain.olostep import SEARCH_CREDITS, OlostepCallBudget
from app.jobs import discover_companies
from app.jobs.register_common import API_POLICY
from app.jobs.scheduled import report_job
from app.llm.factory import structured_provider
from app.net import web_access
from app.net.fetcher import SafeFetcher
from app.net.web_access import WebAccess
from app.pipelines.founder_customers.core import cancel, live, progress
from app.pipelines.founder_customers.core.policy import (
    CUSTOMER_SEARCH_JOB_NAME,
    CUSTOMER_SEARCH_MAX_ATTEMPTS,
    DEFAULT_CUSTOMER_SEARCH_POLICY,
    CustomerSearchErrorCode,
    customer_search_job_id,
)
from app.pipelines.founder_customers.core.runner import (
    CustomerSearchPipeline,
    UsageMeter,
    plan_to_dict,
    result_to_dict,
)
from app.pipelines.founder_customers.core.steps import default_stages, short_stages
from app.pipelines.founder_customers.db import customer_search as search_db
from app.pipelines.founder_customers.schemas.customer_search import (
    CustomerSearchBrief,
    FoundCompetitor,
    FoundCustomer,
    FoundInvestor,
)
from app.pipelines.founder_customers.shared.model_calls import BudgetShare
from app.pipelines.founder_customers.shared.page_reads import PageReads
from app.pipelines.founder_customers.shared.web_search import WebSearch
from app.pipelines.founder_customers.steps.companies.sources.base import LeadSource
from app.pipelines.founder_customers.steps.companies.sources.competitor_customers import (
    CompetitorCustomers,
)
from app.pipelines.founder_customers.steps.companies.sources.discovery import DiscoveryLeads
from app.pipelines.founder_customers.steps.companies.sources.github import GithubLeads
from app.pipelines.founder_customers.steps.companies.sources.named import NamedLeads
from app.pipelines.founder_customers.steps.companies.sources.own_data import (
    HnLeads,
    JobPostLeads,
    OwnDataLeads,
    RegisterLeads,
)
from app.pipelines.founder_customers.steps.companies.sources.web_results import WebResults
from app.pipelines.founder_customers.steps.investors.portfolios import PortfolioInvestors
from app.pipelines.founder_customers.steps.one_list.stage import OwnDataBoosts
from app.pipelines.founder_customers.steps.places.overture import OvertureReader
from app.pipelines.founder_customers.steps.plan.earlier import EarlierSearches
from app.pipelines.founder_customers.steps.research.people import PeopleCollector
from app.pipelines.founder_customers.steps.research.site_reader import SiteReader
from app.services import web_pool
from app.services.own_pages import READ_POLICY, OwnPages

logger = logging.getLogger(__name__)

JOB_NAME = CUSTOMER_SEARCH_JOB_NAME
JOB_TIMEOUT_SECONDS = int(DEFAULT_CUSTOMER_SEARCH_POLICY.deadline_seconds) + 60
# The deadline plus room to record the outcome, inside the lease.
CLAIM_TTL = timedelta(seconds=JOB_TIMEOUT_SECONDS + 60)
SWEEP_INTERVAL_MINUTES = 5
PENDING_ABANDONED_AFTER = timedelta(minutes=30)
# How often a running search looks for a request to stop.
STOP_POLL_SECONDS = 2.0

_T = TypeVar("_T")


class Closable(Protocol):
    async def aclose(self) -> None: ...


def _sessions():
    return async_session_factory()


def _llm(budget: LLMCallBudget, **limits: int) -> StructuredLLMProvider | None:
    """None when the selected provider has no key or model: the plan stage
    then plans from the founder's own words."""
    try:
        return structured_provider(budget, **limits)
    except LLMError as exc:
        logger.warning(
            "customer_search.llm_unavailable", extra={"extra_fields": {"code": exc.code}}
        )
        return None


class _SiteGate(OlostepGate):
    """Olostep's shared protection, for reading customers' own sites. It
    obeys an open breaker and the daily cap, but a site that fails to load
    says nothing about Olostep, so it never counts as a failure: a few
    broken websites must not switch off every search."""

    def __init__(self, gate: OlostepGate) -> None:
        self._gate = gate

    async def before_call(self) -> str | None:
        return await self._gate.before_call()

    async def release(self, lease: str | None) -> None:
        await self._gate.release(lease)

    async def rate_limited(self, retry_after_seconds: float | None = None) -> None:
        await self._gate.rate_limited(retry_after_seconds)

    async def record_success(self) -> None:
        await self._gate.record_success()

    async def trip(self) -> None:
        await self._gate.trip()

    async def record_failure(self) -> None:
        return None


def _olostep(budget: OlostepCallBudget, redis: Any, *, for_sites: bool = False) -> WebAccess | None:
    """The shared web pool under this budget. None without any provider key:
    the competitor stage then says so."""
    if for_sites:
        return web_access.open_web(redis, budget, max_attempts=1, wrap_gate=_SiteGate)
    return web_access.open_web(redis, budget)


class _Discovery:
    """Company discovery for one customer search, under its own Olostep
    budget. Records no board scans: there is no discovery run to hold."""

    def __init__(self, redis: Any) -> None:
        self._budget = OlostepCallBudget(DEFAULT_CUSTOMER_SEARCH_POLICY.max_discovery_calls)
        self._client = discover_companies.new_client(self._budget, redis)
        self._fetcher = discover_companies.new_page_fetcher()
        self._service = discover_companies.build_service(
            client=self._client, budget=self._budget, redis=redis, page_fetcher=self._fetcher
        )

    async def run(self, request: DiscoveryRequest) -> DiscoveryResult:
        return await self._service.run(request)

    def usage(self) -> dict[str, int]:
        return {
            "olostep_credits": self._budget.calls * SEARCH_CREDITS,
            "discovery_olostep_calls": self._budget.calls,
        }

    async def aclose(self) -> None:
        await self._client.aclose()
        await self._fetcher.aclose()


def _github_fetcher() -> SafeFetcher | None:
    """GitHub's search API works without a token at lower limits. Looked up
    at call time so tests can leave GitHub out."""
    token = settings.github_token.get_secret_value()
    headers = (
        auth_headers(token)
        if token
        else {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    )
    return SafeFetcher(API_POLICY, extra_headers=headers)


def _place_reader() -> OvertureReader | None:
    if not settings.customer_search_places_enabled:
        return None
    return OvertureReader(SafeFetcher(API_POLICY), API_POLICY)


def _own_budget_search(
    client: Any, calls: int, redis: Any, cache: Any, label: str
) -> tuple[WebSearch, list[Closable]]:
    """A web search with its own call budget, so it can never spend what the
    main searches need."""
    budget = OlostepCallBudget(calls)
    own = _olostep(budget, redis)
    return WebSearch(own or client, budget, cache, label=label), ([own] if own else [])


def _pipeline(
    redis: Any = None, search_id: str = ""
) -> tuple[CustomerSearchPipeline, list[Closable]]:
    """Looked up at call time so tests and the local worker can swap stages.
    Returns what the job must close."""
    policy = DEFAULT_CUSTOMER_SEARCH_POLICY
    cache = RedisOlostepCache(redis) if redis is not None else None
    llm_budget = LLMCallBudget(policy.max_llm_calls)
    llm = _llm(BudgetShare(llm_budget, keep=policy.reserved_decide_calls))
    plan_llm = _llm(
        BudgetShare(llm_budget, keep=policy.reserved_decide_calls),
        max_input_tokens=policy.plan_max_input,
    )
    deciding_llm = _llm(
        llm_budget,
        max_input_tokens=policy.decide_max_input,
        max_output_tokens=policy.decide_max_output,
    )
    investor_llm = _llm(
        BudgetShare(llm_budget, keep=policy.reserved_decide_calls),
        max_input_tokens=policy.investor_max_input,
    )
    closables: list[Closable] = []
    meters: list[UsageMeter] = []

    search = pages = rendered = discovery = customer_page_search = website_search = None
    investor_search = None
    search_budget = OlostepCallBudget(policy.max_olostep_calls)
    client = _olostep(search_budget, redis)
    if client is not None:
        closables.append(client)
        search = WebSearch(client, search_budget, cache)
        page_budget = OlostepCallBudget(policy.max_page_reads)
        page_client = _olostep(page_budget, redis) or client
        if page_client is not client:
            closables.append(page_client)
        pages = PageReads(page_client, page_budget, cache)
        customer_page_search, extra = _own_budget_search(
            client, policy.max_customer_page_searches, redis, cache, "customer_page_"
        )
        website_search, more = _own_budget_search(
            client, policy.max_website_searches, redis, cache, "website_"
        )
        investor_search, own = _own_budget_search(
            client, policy.max_investor_competitors, redis, cache, "investor_"
        )
        closables += [*extra, *more, *own]
        rendered_budget = OlostepCallBudget(policy.max_rendered_reads)
        rendered_client = _olostep(rendered_budget, redis, for_sites=True) or client
        if rendered_client is not client:
            closables.append(rendered_client)
        rendered = PageReads(rendered_client, rendered_budget, cache, label="research_")
        meters += [search, pages, rendered, customer_page_search, website_search, investor_search]
        if settings.company_discovery_enabled:
            discovery = _Discovery(redis)
            closables.append(discovery)
            meters.append(discovery)
    github_fetcher = _github_fetcher()
    if github_fetcher is not None:
        closables.append(github_fetcher)
    github = GithubLeads(github_fetcher, API_POLICY)
    meters.append(github)

    place_reader = _place_reader()
    if place_reader is not None:
        closables.append(place_reader)

    sites = SiteReader(OwnPages(SafeFetcher(READ_POLICY)), rendered, cache)
    closables.append(sites)
    meters.append(sites)

    competitor_customers = CompetitorCustomers(
        OwnPages(SafeFetcher(READ_POLICY)), pages, customer_page_search
    )
    closables.append(competitor_customers)
    meters.append(competitor_customers)

    sources: list[LeadSource] = [
        OwnDataLeads(_sessions, [JobPostLeads(), HnLeads(), RegisterLeads()]),
        DiscoveryLeads(discovery),
        NamedLeads(WebResults(search), competitor_customers, llm),
        github,
    ]
    people = PeopleCollector(_sessions, policy, search_id)
    meters.append(people)
    portfolios = PortfolioInvestors(_sessions)
    short = short_stages(
        llm=llm,
        plan_llm=plan_llm,
        search=search,
        policy=policy,
        sites=sites,
        deciding_llm=deciding_llm,
        people=people,
        investor_llm=investor_llm,
        investor_search=investor_search,
        portfolios=portfolios,
    )
    stages = default_stages(
        llm=llm,
        plan_llm=plan_llm,
        search=search,
        policy=policy,
        lead_sources=sources,
        boosts=OwnDataBoosts(_sessions),
        place_reader=place_reader,
        sessions=_sessions,
        sites=sites,
        links=sites,
        deciding_llm=deciding_llm,
        investor_llm=investor_llm,
        website_search=website_search,
        people=people,
        investor_search=investor_search,
        portfolios=portfolios,
        reuse=EarlierSearches(_sessions, UUID(search_id), policy) if search_id else None,
    )
    pipeline = CustomerSearchPipeline(
        stages, llm_budget=llm_budget, meters=meters, policy=policy, short=short
    )
    return pipeline, closables


async def _stop_requested(redis: Any, search_id: str) -> bool:
    if redis is None:
        return False
    try:
        return await cancel.requested(redis, search_id)
    except Exception:  # noqa: BLE001 - not knowing is not a reason to stop
        logger.warning("customer_search.stop_unreadable")
        return False


async def _unless_stopped(redis: Any, search_id: str, run: Awaitable[_T]) -> _T | None:
    """What `run` returns, or None when the caller asked the search to stop;
    the work is then cancelled, so no further call is paid for."""
    work = asyncio.ensure_future(run)
    try:
        while True:
            done, _ = await asyncio.wait({work}, timeout=STOP_POLL_SECONDS)
            if done:
                return work.result()
            if await _stop_requested(redis, search_id):
                return None
    finally:
        if not work.done():
            work.cancel()
            await asyncio.gather(work, return_exceptions=True)


async def find_customers(ctx: dict[str, Any], search_id: str) -> None:
    search_uuid = UUID(search_id)
    async with _sessions() as db:
        claim = await search_db.claim_search(
            db, search_id=search_uuid, ttl=CLAIM_TTL, max_attempts=CUSTOMER_SEARCH_MAX_ATTEMPTS
        )
    if claim is None:
        logger.info(
            "customer_search.duplicate_delivery_ignored",
            extra={"extra_fields": {"search": search_id}},
        )
        return

    async def fail(code: CustomerSearchErrorCode) -> None:
        async with _sessions() as db:
            await search_db.fail_search(db, claim=claim, code=code)

    if not settings.customer_search_enabled:
        await fail(CustomerSearchErrorCode.SEARCH_DISABLED)
        return

    brief = CustomerSearchBrief.model_validate(claim.brief)
    redis = ctx.get("redis")
    if await _stop_requested(redis, search_id):
        await fail(CustomerSearchErrorCode.STOPPED)
        return
    pipeline, closables = _pipeline(redis, search_id)

    async def report(event: dict[str, Any]) -> None:
        if redis is not None:
            await progress.append(redis, search_id, event)

    async def show(customers: list[FoundCustomer]) -> None:
        if redis is not None:
            await live.save(redis, search_id, claim.attempt, customers)

    async def show_market(
        competitors: list[FoundCompetitor], investors: list[FoundInvestor]
    ) -> None:
        if redis is not None:
            await live.save_market(redis, search_id, claim.attempt, competitors, investors)

    try:
        async with asyncio.timeout(DEFAULT_CUSTOMER_SEARCH_POLICY.deadline_seconds):
            state = await _unless_stopped(
                redis,
                search_id,
                pipeline.run(brief, on_progress=report, on_customers=show, on_market=show_market),
            )
    except TimeoutError:
        await fail(CustomerSearchErrorCode.DEADLINE_EXCEEDED)
        return
    except Exception:
        logger.exception("customer_search.failed", extra={"extra_fields": {"search": search_id}})
        await fail(CustomerSearchErrorCode.UNEXPECTED_ERROR)
        raise
    finally:
        for closable in closables:
            try:
                await closable.aclose()
            except Exception:  # noqa: BLE001 - closing never fails the search
                logger.warning("customer_search.close_failed")

    if state is None:
        await fail(CustomerSearchErrorCode.STOPPED)
        logger.info("customer_search.stopped", extra={"extra_fields": {"search": search_id}})
        return

    async with _sessions() as db:
        result = result_to_dict(state)
        written = await search_db.complete_search(
            db, claim=claim, result=result, plan=plan_to_dict(state)
        )
        if written:
            await web_pool.keep_from_search(db, "customer_search", result["customers"])
    logger.info(
        "customer_search.completed" if written else "customer_search.stale_result_discarded",
        extra={
            "extra_fields": {
                "search": search_id,
                "competitors": len(state.competitors),
                "customers": len(state.customers),
            }
        },
    )


async def recover_customer_searches(ctx: dict[str, Any]) -> None:
    async with _sessions() as db:
        abandoned = await search_db.abandon_exhausted(db, max_attempts=CUSTOMER_SEARCH_MAX_ATTEMPTS)
        lost = await search_db.fail_lost_dispatches(db, older_than=PENDING_ABANDONED_AFTER)
        stale = await search_db.stale_running(
            db, max_attempts=CUSTOMER_SEARCH_MAX_ATTEMPTS, limit=100
        )
    for search_id, attempt in stale:
        await ctx["redis"].enqueue_job(
            JOB_NAME, str(search_id), _job_id=customer_search_job_id(search_id, attempt)
        )
    report_job(ctx, expired=abandoned, failed=lost, processed=len(stale))
    if abandoned or lost or stale:
        logger.warning(
            "customer_search.recovery_sweep",
            extra={
                "extra_fields": {
                    "abandoned": abandoned,
                    "dispatch_lost": lost,
                    "requeued": len(stale),
                }
            },
        )
