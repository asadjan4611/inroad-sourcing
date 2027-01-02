"""arq job for the company-research run. Claims the run, delegates the actual
research to CompanyResearchService, and records the outcome. The job itself
knows nothing about discovery/crawl/extraction internals - see
app/services/company_research.py and its sub-services for where that logic
lives.

CompanyResearchService.run() never touches Postgres; discovery, crawl and
extraction (including every LLM call) happen in memory, and the job persists
everything from the run together in one short transaction at the end
(source_documents, structured_facts, evidence_excerpts, summaries, the
completion) - so a run can never end up 'completed' with any of those
partially missing.

Fencing (app/db/research_run.py): the claim carries an `attempt` token and a
two-minute lease that a heartbeat renews while research runs. Every write -
completion, failure, each ATS board's ingestion - checks the claim in the
same transaction, so a worker that lost the run to a newer attempt (its
lease ran out while it was stalled, say) writes nothing. A lost claim
cancels the research; a cancelled job writes nothing either, and the
recovery sweep re-offers the run once its lease passes, at most
MAX_ATTEMPTS claims in total."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

from app.core.database import async_session_factory
from app.core.olostep_cache import RedisOlostepCache
from app.core.settings import settings
from app.db import careers_openings as careers_openings_db
from app.db import crawl_result as crawl_result_db
from app.db import discovery_result as discovery_result_db
from app.db import evidence_excerpt as evidence_excerpt_db
from app.db import extraction_result as extraction_result_db
from app.db import jobs_summary as jobs_summary_db
from app.db import research_run as research_run_db
from app.db import source_document as source_document_db
from app.db import structured_fact as structured_fact_db
from app.db.research_run import ResearchRunClaim, ResearchRunClaimLostError
from app.domain.llm import LLMCallBudget, LLMError, StructuredLLMProvider
from app.domain.olostep import DEFAULT_OLOSTEP_POLICY, OlostepCallBudget
from app.domain.research_limits import DEFAULT_RESEARCH_LIMITS, ResearchLimits
from app.domain.research_outcomes import (
    CLAIM_TTL,
    HEARTBEAT_INTERVAL,
    MAX_ATTEMPTS,
    RESEARCH_JOB_NAME,
    ResearchRunErrorCode,
    research_job_id,
)
from app.domain.website_discovery import DiscoveryFatalError
from app.jobs.described_jobs import DbDescribedJobs
from app.jobs.job_scan_sink import PersistingJobScanSink
from app.jobs.scheduled import report_job
from app.llm.anthropic_provider import AnthropicProvider
from app.llm.failover_provider import FailoverProvider
from app.llm.gemini_provider import GeminiProvider
from app.llm.groq_provider import GroqProvider
from app.llm.modelscope_provider import ModelScopeProvider
from app.llm.openai_provider import OpenAIProvider
from app.net import web_access
from app.net.containment import HostContainedTransport
from app.net.web_access import WebAccess
from app.services import research_memory
from app.services.company_research import CompanyResearchResult, CompanyResearchService
from app.services.source_augmentation import SourceAugmentationService

logger = logging.getLogger(__name__)

JOB_NAME = RESEARCH_JOB_NAME
# Discovery (30 s) + crawl (60 s) + extraction (180 s) policy deadlines,
# plus headroom for requests that overrun a stage deadline by one timeout.
RESEARCH_DEADLINE_SECONDS = 330
# Above the research deadline by enough to persist the result or record the
# failure, so arq's own timeout only fires when the job is truly stuck.
JOB_TIMEOUT_SECONDS = RESEARCH_DEADLINE_SECONDS + 60
# Lets a delivery that died before claiming be picked up again; any later
# delivery finds the run claimed and no-ops.
JOB_MAX_TRIES = 3
SWEEP_INTERVAL_MINUTES = 5
SWEEP_LIMIT = 100
# Long enough for a backed-up queue to drain; a pending run this old lost
# its job.
PENDING_ABANDONED_AFTER = timedelta(minutes=30)


def _sessions():
    # Resolved at call time so tests can substitute the session factory.
    return async_session_factory()


def _fields(run_id: UUID, **extra: Any) -> dict[str, Any]:
    return {"extra_fields": {"sourcing_run_id": str(run_id), **extra}}


def _job_sink(claim: ResearchRunClaim) -> PersistingJobScanSink | None:
    if not settings.job_ingestion_enabled:
        return None
    return PersistingJobScanSink(session_factory=_sessions, claim=claim)


def _with_fallback(
    primary: StructuredLLMProvider,
    primary_name: str,
    limits: ResearchLimits,
    budget: LLMCallBudget,
    run_id: UUID,
) -> StructuredLLMProvider:
    """Wrap in a failover when a different second provider is configured and
    usable. A missing key or model costs the failover, never the run."""
    name = settings.llm_fallback_provider
    if not name or name == primary_name or name not in EXTRACTION_PROVIDERS:
        return primary
    try:
        fallback = _extraction_provider(name, limits, budget)
    except LLMError as exc:
        logger.warning(
            "research.fallback_unavailable",
            extra=_fields(run_id, provider=name, reason=type(exc).__name__),
        )
        return primary
    return FailoverProvider(primary, fallback)


EXTRACTION_PROVIDERS = frozenset({"anthropic", "gemini", "groq", "modelscope", "openai"})


def _extraction_provider(
    name: str, limits: ResearchLimits, budget: LLMCallBudget
) -> StructuredLLMProvider:
    """Only the selected provider is built, so only its key is needed. The
    classes are looked up at call time, so tests can patch them here."""
    if name == "gemini":
        return GeminiProvider(
            max_output_tokens=limits.llm_max_output_tokens,
            max_input_tokens=limits.llm_max_input_tokens,
            max_attempts=limits.extraction.max_attempts,
            call_budget=budget,
        )
    if name == "openai":
        return OpenAIProvider(
            max_output_tokens=limits.llm_max_output_tokens,
            max_input_tokens=limits.llm_max_input_tokens,
            max_attempts=limits.extraction.max_attempts,
            call_budget=budget,
        )
    if name == "groq":
        return GroqProvider(
            max_output_tokens=limits.llm_max_output_tokens,
            max_input_tokens=limits.llm_max_input_tokens,
            max_attempts=limits.extraction.max_attempts,
            call_budget=budget,
        )
    if name == "modelscope":
        return ModelScopeProvider(
            max_output_tokens=limits.llm_max_output_tokens,
            max_input_tokens=limits.llm_max_input_tokens,
            max_attempts=limits.extraction.max_attempts,
            call_budget=budget,
        )
    return AnthropicProvider(
        max_output_tokens=limits.llm_max_output_tokens,
        max_attempts=limits.extraction.max_attempts,
        call_budget=budget,
    )


def olostep_calls_for(limits: ResearchLimits) -> int:
    """The run's Olostep budget: the runner's limit when it set one, else the
    setting - and 0 (off) unless collection is enabled."""
    if limits.olostep_max_calls is not None:
        return limits.olostep_max_calls
    return settings.olostep_max_calls_per_run if settings.olostep_collection_enabled else 0


def _olostep_augmentation(
    run_id: UUID,
    limits: ResearchLimits,
    transport: HostContainedTransport | None,
    redis: Any,
) -> tuple[SourceAugmentationService | None, WebAccess | None]:
    calls = olostep_calls_for(limits)
    if calls <= 0:
        return None, None
    budget = OlostepCallBudget(calls)
    client = web_access.open_web(redis, budget)
    if client is None:
        # A missing key costs the run its gap-filling, never the run.
        logger.warning("research.olostep_unavailable", extra=_fields(run_id, reason="no_key"))
        return None, None
    service = SourceAugmentationService(
        olostep=client,
        crawl_policy=limits.crawl,
        policy=replace(DEFAULT_OLOSTEP_POLICY, max_calls=calls),
        transport=transport,
        cache=RedisOlostepCache(redis) if redis is not None else None,
        budget=budget,
    )
    return service, client


def _jobs_summary_of(service: CompanyResearchService | None) -> dict[str, Any] | None:
    return jobs_summary_db.to_dict(service.jobs_result if service is not None else None)


class ClaimHeartbeat:
    """Renews the claim every HEARTBEAT_INTERVAL. When renewal says the claim
    is gone, or renewals keep failing until the lease would have run out,
    it cancels `work` and records why, so the job stops before writing."""

    def __init__(self, claim: ResearchRunClaim, work: asyncio.Task[Any]) -> None:
        self._claim = claim
        self._work = work
        self.lost = False
        self._valid_until = time.monotonic() + CLAIM_TTL.total_seconds()

    async def run(self) -> None:
        interval = HEARTBEAT_INTERVAL.total_seconds()
        while True:
            await asyncio.sleep(interval)
            started = time.monotonic()
            try:
                async with _sessions() as db:
                    await research_run_db.renew_claim(db, claim=self._claim, ttl=CLAIM_TTL)
                # Measured from before the renewal: the database's lease began
                # no earlier than that.
                self._valid_until = started + CLAIM_TTL.total_seconds()
            except ResearchRunClaimLostError:
                self._lose("research.claim_lost")
                return
            except Exception as exc:  # noqa: BLE001 - one failed renewal is survivable
                logger.warning(
                    "research.heartbeat_failed",
                    extra=_fields(self._claim.run_id, error_class=type(exc).__name__),
                )
                # Another full interval could outlive the lease: stop now.
                if time.monotonic() + interval >= self._valid_until:
                    self._lose("research.claim_expired")
                    return

    def _lose(self, event: str) -> None:
        self.lost = True
        logger.warning(event, extra=_fields(self._claim.run_id, attempt=self._claim.attempt))
        self._work.cancel()


async def _save_progress(claim: ResearchRunClaim, progress: dict[str, Any]) -> None:
    async with _sessions() as db:
        await research_run_db.set_progress(db, claim=claim, progress=progress)


async def research_company(ctx: dict[str, Any], run_id: str) -> None:
    """Takes the research_runs id the service already created, not a bare
    domain: a redelivered or recovered job claims the same row, and only one
    holder of it can ever write."""
    run_uuid = UUID(run_id)
    async with _sessions() as db:
        claim = await research_run_db.claim_run(
            db, run_id=run_uuid, ttl=CLAIM_TTL, max_attempts=MAX_ATTEMPTS
        )
    if claim is None:
        # Held by a live worker, finished, or out of attempts: a duplicate
        # delivery, not new work. The run is left exactly as it is.
        logger.info("research.duplicate_delivery_ignored", extra=_fields(run_uuid))
        return

    limits = ctx.get("research_limits") or DEFAULT_RESEARCH_LIMITS
    if not isinstance(limits, ResearchLimits):
        raise TypeError("ctx['research_limits'] must be a ResearchLimits")
    # ctx (the bounded runner) over settings.
    provider_name = ctx.get("extraction_provider") or settings.llm_provider
    if provider_name not in EXTRACTION_PROVIDERS:
        raise ValueError(f"unknown extraction provider {provider_name!r}")
    budget = LLMCallBudget(limits.max_calls)
    contained = (
        HostContainedTransport(limits.allowed_hosts) if limits.allowed_hosts is not None else None
    )
    # Only when confined: a normal run builds its transport as before.
    confinement: dict[str, Any] = {"transport": contained} if contained is not None else {}
    # What actually runs, not what was selected: the bounded runner can swap
    # in a stub. Set once the provider is built.
    provider_label = provider_name
    service: CompanyResearchService | None = None
    augmentation: SourceAugmentationService | None = None
    olostep_client: WebAccess | None = None
    deadline = asyncio.timeout(RESEARCH_DEADLINE_SECONDS)
    heartbeat: ClaimHeartbeat | None = None
    heartbeat_task: asyncio.Task[None] | None = None
    work: asyncio.Task[CompanyResearchResult] | None = None
    try:
        provider = _extraction_provider(provider_name, limits, budget)
        if ctx.get("extraction_provider") is None:  # a bounded-runner stub stays as is
            provider = _with_fallback(provider, provider_name, limits, budget, run_uuid)
        provider_label = getattr(provider, "name", provider_name)
        augmentation, olostep_client = _olostep_augmentation(
            run_uuid, limits, contained, ctx.get("redis")
        )
        logger.info(
            "research.started",
            extra=_fields(
                run_uuid,
                domain=claim.domain,
                attempt=claim.attempt,
                llm_provider=provider_label,
                llm_max_calls=budget.max_calls,
            ),
        )
        service = CompanyResearchService(
            provider=provider,
            research_run_id=run_uuid,
            discovery_policy=limits.discovery,
            crawl_policy=limits.crawl,
            extraction_policy=limits.extraction,
            job_sink=_job_sink(claim),
            described_jobs=DbDescribedJobs(_sessions),
            augmentation=augmentation,
            # The summary's usage figures come from the same budget the
            # provider reserves and records on, so they match the bill.
            llm_budget=budget,
            on_progress=lambda progress: _save_progress(claim, progress),
            **confinement,
        )
        async with _sessions() as db:
            run_row = await research_run_db.get_by_id(db, run_id=run_uuid)
            fresh = (
                await research_memory.fresh_extractors(
                    db,
                    caller_service=run_row.caller_service,
                    domain=claim.domain,
                    now=datetime.now(UTC),
                )
                if run_row is not None
                else frozenset()
            )
        if fresh:
            logger.info(
                "research.reusing_fresh_categories",
                extra=_fields(run_uuid, extractors=sorted(e.value for e in fresh)),
            )
        work = asyncio.create_task(service.run(claim.domain, skip_extractors=fresh))
        heartbeat = ClaimHeartbeat(claim, work)
        heartbeat_task = asyncio.create_task(heartbeat.run())
        try:
            async with deadline:
                result = await work
        finally:
            # Stopped before any write, so a renewal never queues behind the
            # completion's row lock. The lease still has at least
            # CLAIM_TTL - HEARTBEAT_INTERVAL left; each write re-checks it.
            await _stop(heartbeat_task)
        await _complete(claim, result)
    except asyncio.CancelledError:
        if heartbeat is not None and heartbeat.lost and not _being_cancelled():
            return  # the claim is gone: a newer attempt owns the run
        # arq's timeout or worker shutdown. Nothing is written: the lease
        # runs out and the recovery sweep re-offers the run.
        logger.warning("research.interrupted", extra=_fields(run_uuid, attempt=claim.attempt))
        raise
    except ResearchRunClaimLostError:
        logger.warning("research.stale_result_discarded", extra=_fields(run_uuid))
    except TimeoutError:
        # Only our own deadline is a deadline; a TimeoutError from inside
        # research is an ordinary failure.
        if deadline.expired():
            logger.warning("research.deadline_exceeded", extra=_fields(run_uuid))
            await _record_failure(claim, ResearchRunErrorCode.DEADLINE_EXCEEDED, service)
        else:
            logger.exception("research.failed", extra=_fields(run_uuid))
            await _record_failure(claim, ResearchRunErrorCode.UNEXPECTED_ERROR, service)
        raise
    except DiscoveryFatalError:
        logger.exception("research.failed", extra=_fields(run_uuid))
        await _record_failure(claim, ResearchRunErrorCode.DISCOVERY_FAILED, service)
        raise
    except Exception:
        logger.exception("research.failed", extra=_fields(run_uuid))
        await _record_failure(claim, ResearchRunErrorCode.UNEXPECTED_ERROR, service)
        raise
    finally:
        await _stop(heartbeat_task)
        await _stop(work)
        if olostep_client is not None:
            await olostep_client.aclose()
        if augmentation is not None:
            logger.info(
                "research.olostep_usage",
                extra=_fields(
                    run_uuid,
                    attempt=claim.attempt,
                    web_providers=olostep_client.answered if olostep_client is not None else {},
                    **augmentation.usage.to_dict(),
                ),
            )
        logger.info(
            "research.llm_usage",
            extra=_fields(
                run_uuid,
                attempt=claim.attempt,
                llm_provider=provider_label,
                llm_calls=budget.calls,
                llm_max_calls=budget.max_calls,
                input_tokens=budget.input_tokens,
                output_tokens=budget.output_tokens,
                llm_budget_stopped=budget.stopped_reason,
            ),
        )
        if contained is not None:
            await contained.aclose()
            logger.info(
                "research.network_audit",
                extra=_fields(
                    run_uuid,
                    allowed_hosts=sorted(contained.allowed_hosts),
                    hosts_contacted=sorted({host for host, _ in contained.sent}),
                    requests_sent=len(contained.sent),
                    requests_refused=len(contained.refused),
                    refused_hosts=sorted({host for host, _ in contained.refused}),
                ),
            )


async def _stop(task: asyncio.Task[Any] | None) -> None:
    if task is not None and not task.done():
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task


def _being_cancelled() -> bool:
    task = asyncio.current_task()
    return task is not None and task.cancelling() > 0


async def _complete(claim: ResearchRunClaim, result: CompanyResearchResult) -> None:
    """One transaction: lock the run with the claim held, insert everything,
    mark it completed. A lost claim rolls all of it back."""
    async with _sessions() as db:
        if not await research_run_db.lock_claim(db, claim=claim):
            await db.rollback()
            raise ResearchRunClaimLostError
        await source_document_db.bulk_insert(
            db,
            research_run_id=claim.run_id,
            documents=result.crawl.documents,
            document_ids=result.extraction.document_ids,
        )
        fact_rows = await structured_fact_db.bulk_insert(
            db, research_run_id=claim.run_id, facts=result.extraction.facts
        )
        await evidence_excerpt_db.bulk_insert(
            db, facts=result.extraction.facts, fact_rows=fact_rows
        )
        await research_run_db.complete_run(
            db,
            claim=claim,
            discovery_result=discovery_result_db.to_dict(result.discovery),
            crawl_summary=crawl_result_db.to_summary_dict(result.crawl),
            extraction_summary=extraction_result_db.to_summary_dict(result.extraction),
            jobs_summary=jobs_summary_db.to_dict(result.jobs),
            careers_openings=careers_openings_db.to_list(result.careers_openings),
        )
    logger.info(
        "research.completed",
        extra=_fields(
            claim.run_id,
            domain=claim.domain,
            attempt=claim.attempt,
            documents=len(result.crawl.documents),
            facts=len(result.extraction.facts),
        ),
    )


async def _record_failure(
    claim: ResearchRunClaim, code: ResearchRunErrorCode, service: CompanyResearchService | None
) -> None:
    # A fresh session: the failing step may have left one poisoned.
    async with _sessions() as db:
        recorded = await research_run_db.fail_run(
            db, claim=claim, code=code, jobs_summary=_jobs_summary_of(service)
        )
    if not recorded:
        logger.warning("research.stale_failure_discarded", extra=_fields(claim.run_id))


async def recover_research_runs(ctx: dict[str, Any]) -> None:
    """Never creates a run. Re-offers running runs whose lease passed (each
    re-offer is one more claim, bounded by MAX_ATTEMPTS), abandons those out
    of attempts, and fails pending runs whose job was lost; a caller can
    retry those explicitly."""
    async with _sessions() as db:
        abandoned = await research_run_db.abandon_exhausted_runs(
            db, max_attempts=MAX_ATTEMPTS, limit=SWEEP_LIMIT
        )
        lost = await research_run_db.fail_lost_dispatches(
            db, older_than=PENDING_ABANDONED_AFTER, limit=SWEEP_LIMIT
        )
        stale = await research_run_db.stale_running_runs(
            db, max_attempts=MAX_ATTEMPTS, limit=SWEEP_LIMIT
        )
    requeued = 0
    for run in stale:
        job = await ctx["redis"].enqueue_job(
            JOB_NAME, str(run.run_id), _job_id=research_job_id(run.run_id, run.attempt)
        )
        requeued += job is not None
    report_job(ctx, expired=len(abandoned), failed=len(lost), recovered=requeued)
    if abandoned or lost or requeued:
        logger.warning(
            "research.recovery_sweep",
            extra={
                "extra_fields": {
                    "abandoned": len(abandoned),
                    "dispatch_lost": len(lost),
                    "requeued": requeued,
                }
            },
        )
