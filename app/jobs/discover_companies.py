"""arq job for a company-discovery run. Claims the run, runs
CompanyDiscoveryService under the run's Olostep budget and deadline, and
records the outcome with the claim held. Every board a candidate is proven
by is written to the job index with the claim held too. Re-checks the enable
flag at run time: a job queued while enabled does nothing once disabled."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

from app.core.database import async_session_factory
from app.core.olostep_cache import RedisOlostepCache
from app.core.settings import settings
from app.db import company_discovery_run as discovery_db
from app.db import job_ingest as job_ingest_db
from app.db import job_reads
from app.db import runtime_search as runtime_search_db
from app.db import uk_sponsors as uk_sponsors_db
from app.db import visa_evidence as visa_evidence_db
from app.domain.company_discovery import (
    DEFAULT_DISCOVERY_POLICY,
    DISCOVERY_JOB_NAME,
    DISCOVERY_MAX_ATTEMPTS,
    Candidate,
    DiscoveryErrorCode,
    DiscoveryRequest,
    discovery_job_id,
)
from app.domain.job_board import (
    DEFAULT_JOB_BOARD_POLICY,
    BoardScan,
    DiscoveredBoard,
    JobBoardPolicy,
)
from app.domain.llm import LLMCallBudget
from app.domain.olostep import OlostepAuthError, OlostepCallBudget
from app.domain.runtime_search import RuntimeSearchPolicy
from app.jobs.described_jobs import DbDescribedJobs
from app.jobs.scheduled import report_job
from app.llm.gemini_provider import GeminiProvider
from app.net import web_access
from app.net.fetcher import SafeFetcher
from app.net.web_access import WebAccess
from app.schemas.company_discovery import DiscoveredCompany
from app.services.candidate_proof import PageReader, RecordScan
from app.services.company_discovery import (
    CompanyDiscoveryService,
    DiscoveryProviderUnavailable,
    OnFound,
    candidate_to_dict,
    result_to_dict,
)
from app.services.company_discovery_api import discovery_partial
from app.services.employer_boards import EmployerBoards
from app.services.job_index import index_candidates
from app.services.job_ingestion import JobIngestionService
from app.services.live_job_search import LiveJobSearch, LiveSearch
from app.services.open_web_discovery import OpenWebReader
from app.services.runtime_search import RuntimeSearchService

logger = logging.getLogger(__name__)

JOB_NAME = DISCOVERY_JOB_NAME
# The service deadline plus room to record the outcome, inside the lease.
CLAIM_TTL = timedelta(minutes=3)
JOB_TIMEOUT_SECONDS = int(DEFAULT_DISCOVERY_POLICY.deadline_seconds) + 60
SWEEP_INTERVAL_MINUTES = 5
PENDING_ABANDONED_AFTER = timedelta(minutes=30)
# Proof reads up to max_candidates_to_prove boards and a few pages each, all
# inside the run's deadline.
PROOF_POLICY: JobBoardPolicy = replace(
    DEFAULT_JOB_BOARD_POLICY,
    max_boards=DEFAULT_DISCOVERY_POLICY.max_candidates_to_prove,
    max_pages_per_board=10,
    max_total_requests=200,
    max_concurrent_boards=6,
    overall_timeout_seconds=35.0,
)

# Company pages are read across the whole proof stage, not per board.
PAGES_POLICY: JobBoardPolicy = replace(PROOF_POLICY, overall_timeout_seconds=75.0)


def _sessions():
    return async_session_factory()


def _client(budget: OlostepCallBudget, redis: Any = None) -> WebAccess:
    """The shared web pool. Looked up at call time so the local worker can swap
    in a mock. Callers check web_configured() first."""
    web = web_access.open_web(redis, budget)
    if web is None:
        raise OlostepAuthError("no web provider key")
    return web


def _request(payload: dict[str, Any]) -> DiscoveryRequest:
    return DiscoveryRequest(
        roles=tuple(payload.get("roles", [])),
        keywords=tuple(payload.get("keywords", [])),
        role_skills=tuple(tuple(skills) for skills in payload.get("role_skills", [])),
        locations=tuple(payload.get("locations", [])),
        remote=bool(payload.get("remote", False)),
        onsite=bool(payload.get("onsite", False)),
        relocation=bool(payload.get("relocation", False)),
        relocation_places=tuple(payload.get("relocation_places", [])),
        max_candidates=int(payload.get("max_candidates", 10)),
        exclude_domains=tuple(payload.get("exclude_domains", [])),
    )


async def _known_board(provider: str, token: str) -> str | None:
    async with _sessions() as db:
        return await job_reads.domain_for_board(db, provider=provider, board_token=token)


async def _index(request: DiscoveryRequest) -> list[Candidate]:
    async with _sessions() as db:
        return await index_candidates(db, request, now=datetime.now(UTC))


async def _index_search(terms: list[str], location: str | None, limit: int, seen_since: datetime):
    async with _sessions() as db:
        return await runtime_search_db.search_job_index(
            db, title_terms=terms, location=location, limit=limit, seen_since=seen_since
        )


async def _register_search(terms: list[str], country: str | None, limit: int):
    async with _sessions() as db:
        return await runtime_search_db.search_register_leads(
            db, keywords=terms, country=country, limit=limit
        )


def _runtime_search() -> RuntimeSearchService | None:
    if not settings.runtime_search_enabled:
        return None
    return RuntimeSearchService(
        index_search=_index_search,
        register_search=_register_search,
        policy=RuntimeSearchPolicy(timeout_seconds=settings.runtime_search_timeout_seconds),
    )


async def _hn_headers(domain: str) -> list[tuple[str, str]]:
    async with _sessions() as db:
        return await visa_evidence_db.hn_hiring_headers(db, domain=domain)


async def _uk_sponsor(name_keys: list[str]) -> bool:
    async with _sessions() as db:
        return await uk_sponsors_db.is_licensed(db, name_keys=name_keys)


def _open_web_reader(budget: LLMCallBudget) -> OpenWebReader | None:
    """Looked up at call time like _client. Only Gemini is wired for now;
    any other provider leaves open-web search off."""
    if not settings.company_discovery_open_web_enabled:
        return None
    if settings.llm_provider != "gemini" or not settings.gemini_api_key:
        return None
    return OpenWebReader(
        GeminiProvider(
            max_output_tokens=settings.llm_max_output_tokens,
            max_input_tokens=settings.llm_max_input_tokens,
            call_budget=budget,
        )
    )


def _live_jobs(fetcher: SafeFetcher, cache: RedisOlostepCache | None) -> LiveSearch | None:
    if not settings.live_job_search_enabled:
        return None
    boards = EmployerBoards(_scanner(), cache) if settings.himalayas_job_search_enabled else None
    return LiveJobSearch(fetcher, PROOF_POLICY, boards=boards, cache=cache).search


def _scanner() -> JobIngestionService:
    """Looked up at call time, like _client, so the local worker can swap in
    a fixture."""
    return JobIngestionService(policy=PROOF_POLICY, described=DbDescribedJobs(_sessions))


def _page_fetcher() -> SafeFetcher:
    return SafeFetcher(PROOF_POLICY)


def _recorder(claim: discovery_db.DiscoveryClaim) -> RecordScan:
    async def record(domain: str, board: DiscoveredBoard, scan: BoardScan) -> None:
        async with _sessions() as db:
            if not await discovery_db.lock_claim(db, claim=claim):
                return
            await job_ingest_db.apply_board_scan(
                db, research_run_id=None, domain=domain, board=board, scan=scan
            )
            await db.commit()

    return record


def new_client(budget: OlostepCallBudget, redis: Any = None) -> WebAccess:
    """For other jobs that run discovery: the same client, under their budget."""
    return _client(budget, redis)


def new_page_fetcher() -> SafeFetcher:
    """For other jobs that run discovery; the caller closes it."""
    return _page_fetcher()


def build_service(
    *,
    client: WebAccess,
    budget: OlostepCallBudget,
    redis: Any,
    page_fetcher: SafeFetcher,
    record: RecordScan | None = None,
    open_web: OpenWebReader | None = None,
    on_found: OnFound | None = None,
) -> CompanyDiscoveryService:
    """The discovery service with its real lookups. Also used by
    app/pipelines/founder_customers, which records no board scans and has no
    discovery run to hold."""
    cache = RedisOlostepCache(redis) if redis is not None else None
    return CompanyDiscoveryService(
        search=client,
        budget=budget,
        known_board=_known_board,
        scanner=_scanner(),
        pages=PageReader(page_fetcher, PAGES_POLICY),
        record=record,
        index=_index,
        hn_headers=_hn_headers,
        uk_sponsor=_uk_sponsor,
        open_web=open_web,
        runtime_search=_runtime_search(),
        live_jobs=_live_jobs(page_fetcher, cache),
        cache=cache,
        on_found=on_found,
    )


async def discover_companies(ctx: dict[str, Any], run_id: str) -> None:
    run_uuid = UUID(run_id)
    async with _sessions() as db:
        claim = await discovery_db.claim_run(
            db, run_id=run_uuid, ttl=CLAIM_TTL, max_attempts=DISCOVERY_MAX_ATTEMPTS
        )
    if claim is None:
        logger.info("discovery.duplicate_delivery_ignored", extra={"extra_fields": {"run": run_id}})
        return

    async def fail(code: DiscoveryErrorCode, result: dict[str, Any] | None = None) -> None:
        async with _sessions() as db:
            await discovery_db.fail_run(db, claim=claim, code=code, result=result)

    if not settings.company_discovery_enabled:
        await fail(DiscoveryErrorCode.COLLECTION_DISABLED)
        return
    if not web_access.web_configured():
        await fail(DiscoveryErrorCode.PROVIDER_UNAVAILABLE)
        return

    async def keep_partial(found: list[Candidate]) -> None:
        if redis is not None:
            shown = [DiscoveredCompany.model_validate(candidate_to_dict(c)) for c in found]
            await discovery_partial.write(redis, run_id, shown)

    budget = OlostepCallBudget(settings.company_discovery_max_calls_per_run)
    llm_budget = LLMCallBudget(DEFAULT_DISCOVERY_POLICY.max_llm_calls)
    redis = ctx.get("redis")
    client = _client(budget, redis)
    page_fetcher = _page_fetcher()
    service = build_service(
        client=client,
        budget=budget,
        redis=redis,
        page_fetcher=page_fetcher,
        record=_recorder(claim),
        open_web=_open_web_reader(llm_budget),
        on_found=keep_partial,
    )
    try:
        async with asyncio.timeout(DEFAULT_DISCOVERY_POLICY.deadline_seconds):
            result = await service.run(_request(claim.request))
        result.usage.llm_calls = llm_budget.calls
    except DiscoveryProviderUnavailable:
        await fail(DiscoveryErrorCode.PROVIDER_UNAVAILABLE, _usage_only(service, budget))
        return
    except TimeoutError:
        await fail(DiscoveryErrorCode.DEADLINE_EXCEEDED, _usage_only(service, budget))
        return
    except Exception:
        logger.exception("discovery.failed", extra={"extra_fields": {"run": run_id}})
        await fail(DiscoveryErrorCode.UNEXPECTED_ERROR, _usage_only(service, budget))
        raise
    finally:
        await client.aclose()
        await page_fetcher.aclose()
        logger.info(
            "discovery.olostep_usage",
            extra={
                "extra_fields": {"run": run_id, "attempt": claim.attempt, **service.usage.to_dict()}
            },
        )

    async with _sessions() as db:
        written = await discovery_db.complete_run(db, claim=claim, result=result_to_dict(result))
    logger.info(
        "discovery.completed" if written else "discovery.stale_result_discarded",
        extra={
            "extra_fields": {
                "run": run_id,
                "candidates": len(result.candidates),
                "hits_seen": result.hits_seen,
            }
        },
    )


def _usage_only(service: CompanyDiscoveryService, budget: OlostepCallBudget) -> dict[str, Any]:
    """What a failed run still spent, so the failure reads as 'the provider
    refused' or 'every search failed' rather than as nothing."""
    service.usage.calls = budget.calls
    return {"usage": service.usage.to_dict()}


async def recover_discovery_runs(ctx: dict[str, Any]) -> None:
    async with _sessions() as db:
        abandoned = await discovery_db.abandon_exhausted(db, max_attempts=DISCOVERY_MAX_ATTEMPTS)
        lost = await discovery_db.fail_lost_dispatches(db, older_than=PENDING_ABANDONED_AFTER)
        stale = await discovery_db.stale_running(db, max_attempts=DISCOVERY_MAX_ATTEMPTS, limit=100)
    for run_id, attempt in stale:
        await ctx["redis"].enqueue_job(
            JOB_NAME, str(run_id), _job_id=discovery_job_id(run_id, attempt)
        )
    report_job(ctx, expired=abandoned, failed=lost, processed=len(stale))
    if abandoned or lost or stale:
        logger.warning(
            "discovery.recovery_sweep",
            extra={
                "extra_fields": {
                    "abandoned": abandoned,
                    "dispatch_lost": lost,
                    "requeued": len(stale),
                }
            },
        )
