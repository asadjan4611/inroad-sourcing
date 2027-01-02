"""arq jobs for company-signal runs.

collect_company_signals(run_id) - the run itself:
1. Claim the run atomically (app/db/signal_run.claim_run): pending ->
   running, or take over a running run whose claim expired (its worker
   died), at most MAX_ATTEMPTS times. Anything else - finished, live
   elsewhere, out of attempts - is a duplicate delivery and a no-op.
2. Collection disabled *now* -> the run fails with `collection_disabled`
   and nothing is fetched, however long ago the job was queued.
3. CompanySignalService collects while a heartbeat renews the run claim.
   If the claim is lost (another worker took over after expiry), the work is
   cancelled and this worker writes nothing more - each provider's writes
   are separately fenced by its own lease anyway.
4. The verdict is recorded with finish_run, conditional on still holding
   the claim. A RUN_TIMEOUT bounds the whole run, so nothing runs forever.

recover_signal_runs - a cron sweep (every 5 minutes): runs whose workers
died with no attempts left are failed (`run_abandoned`); pending runs whose
job was lost and running runs with an expired claim are re-enqueued (a
duplicate job no-ops). No run can stay pending or running indefinitely.

Logs carry ids, providers, outcomes, codes and counts - never article text,
excerpts, provider payloads or URLs."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import replace
from datetime import timedelta
from typing import Any
from uuid import UUID

from app.core.database import async_session_factory
from app.core.logging import exception_fields
from app.core.rate_gate import RedisRateGate
from app.core.settings import settings
from app.db import signal_run as run_db
from app.db.signal_run import RunClaim, RunClaimLostError
from app.domain.signal_outcomes import RunErrorCode
from app.domain.signal_policy import DEFAULT_SIGNAL_POLICY
from app.domain.signals import SignalProvider
from app.jobs.scheduled import report_job
from app.services.company_signals import CompanySignalService, SignalFlags

logger = logging.getLogger(__name__)

JOB_NAME = "collect_company_signals"
CLAIM_TTL = timedelta(minutes=10)
MAX_ATTEMPTS = 3
# The run's own deadline (75 s) plus persistence and lease handling, well
# inside the claim TTL and arq's default job timeout (300 s).
RUN_TIMEOUT_SECONDS = 180.0
PENDING_GRACE = timedelta(minutes=15)
SWEEP_LIMIT = 100
SWEEP_INTERVAL_MINUTES = 5
# Claim renewal: a third of the TTL, but at least this often.
MAX_HEARTBEAT_SECONDS = 30.0
# How long a cancelled run's work gets to unwind (release its leases) before
# the run is recorded as failed.
CANCEL_GRACE_SECONDS = 10.0


def _sessions():
    # Resolved at call time so tests can substitute the session factory.
    return async_session_factory()


async def collect_company_signals(ctx: dict[str, Any], run_id: str) -> None:
    try:
        run_uuid = UUID(run_id)
    except ValueError:
        logger.error("signals.bad_run_id")
        return
    async with _sessions() as db:
        claim = await run_db.claim_run(
            db, run_id=run_uuid, ttl=CLAIM_TTL, max_attempts=MAX_ATTEMPTS
        )
        await db.commit()
    if claim is None:
        logger.info("signals.duplicate_delivery_ignored", extra=_log(run_id))
        return

    flags = SignalFlags.from_settings(settings)
    if not flags.collection:
        await _fail(claim, RunErrorCode.COLLECTION_DISABLED)
        return

    gate = None
    gdelt_limits = DEFAULT_SIGNAL_POLICY.limits_for(SignalProvider.GDELT)
    if flags.gdelt and gdelt_limits.rate_gate is not None:
        gate = RedisRateGate(ctx["redis"], SignalProvider.GDELT, gdelt_limits.rate_gate)
    policy = replace(
        DEFAULT_SIGNAL_POLICY,
        discovery_fallback_enabled=settings.signal_discovery_fallback_enabled,
    )
    service = CompanySignalService(session_factory=_sessions, flags=flags, gate=gate, policy=policy)

    logger.info("signals.run_started", extra=_log(run_id, attempt=claim.attempt))
    work = asyncio.create_task(service.collect(claim))
    claim_lost = asyncio.Event()
    heartbeat = asyncio.create_task(_heartbeat(claim, work, claim_lost))
    try:
        outcome = await asyncio.wait_for(asyncio.shield(work), timeout=RUN_TIMEOUT_SECONDS)
    except asyncio.CancelledError:
        work.cancel()
        await _settle(work)
        if claim_lost.is_set():
            logger.warning("signals.claim_lost", extra=_log(run_id, attempt=claim.attempt))
            return
        raise
    except TimeoutError:
        work.cancel()
        # Let the work unwind first, so nothing of it is still running (or
        # committing) once the run is recorded as failed.
        await _settle(work)
        logger.error("signals.run_timeout", extra=_log(run_id, attempt=claim.attempt))
        await _fail(claim, RunErrorCode.UNEXPECTED_ERROR)
        return
    except Exception as exc:
        logger.error(
            "signals.run_failed",
            extra=_log(run_id, attempt=claim.attempt, **exception_fields(exc)),
        )
        await _fail(claim, RunErrorCode.UNEXPECTED_ERROR)
        return
    finally:
        heartbeat.cancel()

    try:
        async with _sessions() as db:
            await run_db.finish_run(
                db, claim=claim, verdict=outcome.verdict, summary=outcome.summary
            )
            await db.commit()
    except RunClaimLostError:
        logger.warning("signals.claim_lost", extra=_log(run_id, attempt=claim.attempt))
        return
    logger.info(
        "signals.run_finished",
        extra=_log(
            run_id,
            attempt=claim.attempt,
            collection_status=outcome.verdict.status.value,
            error_code=outcome.verdict.run_error_code.value
            if outcome.verdict.run_error_code
            else None,
        ),
    )


async def _settle(work: asyncio.Task) -> None:
    await asyncio.wait({work}, timeout=CANCEL_GRACE_SECONDS)


async def _heartbeat(claim: RunClaim, work: asyncio.Task, lost: asyncio.Event) -> None:
    interval = min(CLAIM_TTL.total_seconds() / 3, MAX_HEARTBEAT_SECONDS)
    while not work.done():
        await asyncio.sleep(interval)
        try:
            async with _sessions() as db:
                await run_db.renew_claim(db, claim=claim, ttl=CLAIM_TTL)
                await db.commit()
        except RunClaimLostError:
            lost.set()
            work.cancel()
            return
        except Exception:
            logger.warning("signals.claim_renewal_failed")  # retried next interval


async def _fail(claim: RunClaim, code: RunErrorCode) -> None:
    try:
        async with _sessions() as db:
            await run_db.fail_run(db, claim=claim, code=code)
            await db.commit()
    except RunClaimLostError:
        logger.warning("signals.claim_lost", extra=_log(str(claim.run_id)))
        return
    logger.info("signals.run_failed", extra=_log(str(claim.run_id), error_code=code.value))


async def recover_signal_runs(ctx: dict[str, Any]) -> None:
    async with _sessions() as db:
        abandoned = await run_db.abandon_exhausted_runs(db, max_attempts=MAX_ATTEMPTS)
        stale = await run_db.stale_runs(db, pending_grace=PENDING_GRACE, limit=SWEEP_LIMIT)
        await db.commit()
    requeued = 0
    for run in stale:
        if run.attempt >= MAX_ATTEMPTS:
            continue  # abandoned above (or about to be)
        job = await ctx["redis"].enqueue_job(
            JOB_NAME, str(run.run_id), _job_id=_recovery_job_id(run)
        )
        requeued += job is not None
    report_job(ctx, expired=abandoned, recovered=requeued)
    if abandoned or requeued:
        logger.info(
            "signals.recovery_sweep",
            extra={"extra_fields": {"abandoned": abandoned, "requeued": requeued}},
        )


def _recovery_job_id(run: run_db.StaleRun) -> str:
    """Unique per run, attempt and sweep tick. Within a tick, workers racing
    the same sweep enqueue it once; across ticks, arq's kept result of an
    earlier recovery job (kept for an hour) cannot block a later one."""
    return f"signal-recover:{run.run_id}:{run.attempt}:{_sweep_tick()}"


def _sweep_tick() -> int:
    return int(time.time() // (SWEEP_INTERVAL_MINUTES * 60))


def _log(run_id: str, **fields: Any) -> dict[str, Any]:
    return {"extra_fields": {"sourcing_run_id": run_id, **fields}}
