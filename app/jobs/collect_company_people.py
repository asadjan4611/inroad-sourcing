"""arq jobs for people runs. Thin: CompanyPeopleService owns claiming, the fenced
lease, attestation, suppression, persistence and the verdict, and none of
that is repeated or bypassed here.

collect_company_people(run_id) - payload is the run id only:
1. Flags, read *now*: collection or the first-party provider off -> the
   run is claimed and failed (`collection_disabled` /
   `no_providers_enabled`) before anything else happens, however long ago
   it was queued. No provider is built and no request is made.
2. The keyring, read now: absent or refused -> failed
   `suppression_unavailable`. (The service also checks that it covers every
   version the ledger uses, under its claim.)
3. CompanyPeopleService.run(run_id): claim (10 min TTL, 3 attempts),
   domain suppression, lease, collection, persistence, fenced finish. A
   duplicate or late delivery is a no-op at the claim.

arq is given max_tries=1 and a timeout above the service's own bound
(run timeout plus cancellation allowance): retries belong to the run's
claim and attempt counter, never to arq. A job arq cancels or times out
leaves its claim to expire, and the sweep re-offers the run.

Nothing here catches an exception to turn it into a success. A privacy
refusal (suppression, keyring) is a terminal failed run, not a retry;
anything unexpected from claiming propagates and fails the arq job, and
the run is re-offered by the sweep under the same attempt limit.

recover_people_runs - the 5-minute sweep. Does nothing at all while
collection is not enabled. Otherwise abandons runs out of attempts and
re-enqueues stalled *existing* runs (CompanyPeopleService.recover). It
never creates a run; only the authenticated create route does.

Logs carry run ids, codes and counts only."""

from __future__ import annotations

import logging
from typing import Any
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import async_session_factory
from app.core.settings import settings
from app.db import people_run as run_db
from app.domain.people_outcomes import PeopleRunErrorCode
from app.domain.people_suppression import Keyring, SuppressionUnavailableError
from app.jobs.scheduled import report_job
from app.services.company_people import (
    CANCELLATION_ALLOWANCE_SECONDS,
    CLAIM_TTL,
    MAX_ATTEMPTS,
    RUN_TIMEOUT_SECONDS,
    CompanyPeopleService,
)
from app.services.people_config import PeopleFlags, load_keyring
from app.services.people_dispatch import JOB_NAME, RECOVERY_INTERVAL_MINUTES, redispatch_runs

logger = logging.getLogger(__name__)

# arq's own ceiling, above the service's (120 s + 30 s), so the service's
# timeout is what normally ends a run and records it.
JOB_TIMEOUT_SECONDS = int(RUN_TIMEOUT_SECONDS + CANCELLATION_ALLOWANCE_SECONDS + 30)
JOB_MAX_TRIES = 1
SWEEP_INTERVAL_MINUTES = RECOVERY_INTERVAL_MINUTES

__all__ = [
    "JOB_MAX_TRIES",
    "JOB_NAME",
    "JOB_TIMEOUT_SECONDS",
    "SWEEP_INTERVAL_MINUTES",
    "collect_company_people",
    "recover_people_runs",
]


def _sessions() -> AsyncSession:
    # Resolved at call time so tests can substitute the session factory.
    return async_session_factory()


def _service(keyring: Keyring) -> CompanyPeopleService:
    # Resolved at call time so tests can substitute a scripted provider.
    return CompanyPeopleService(session_factory=_sessions, keyring=keyring)


async def collect_company_people(ctx: dict[str, Any], run_id: str) -> None:
    try:
        run_uuid = UUID(run_id)
    except (TypeError, ValueError):
        logger.error("people.job.bad_run_id")
        return

    refusal = PeopleFlags.from_settings(settings).collection_refusal()
    if refusal is not None:
        await _refuse(run_uuid, refusal)
        return
    try:
        keyring = load_keyring(settings)
    except SuppressionUnavailableError as exc:
        logger.error(
            "people.job.keyring_unavailable",
            extra=_log(run_id, keyring_error=exc.code.value),
        )
        await _refuse(run_uuid, PeopleRunErrorCode.SUPPRESSION_UNAVAILABLE)
        return

    outcome = await _service(keyring).run(run_uuid)
    if outcome is None:
        logger.info("people.job.duplicate_delivery_ignored", extra=_log(run_id))
    elif not outcome.finished:
        logger.warning("people.job.claim_lost", extra=_log(run_id, attempt=outcome.attempt))


async def _refuse(run_id: UUID, code: PeopleRunErrorCode) -> None:
    """Claim and fail the run without collecting. A run this worker cannot
    claim (finished, held, exhausted) is left alone."""
    async with _sessions() as db:
        claim = await run_db.claim_run(db, run_id=run_id, ttl=CLAIM_TTL, max_attempts=MAX_ATTEMPTS)
        if claim is None:
            await db.commit()
            logger.info("people.job.duplicate_delivery_ignored", extra=_log(str(run_id)))
            return
        await run_db.fail_run(db, claim=claim, code=code)
        await db.commit()
    logger.info("people.job.refused", extra=_log(str(run_id), error_code=code.value))


async def recover_people_runs(ctx: dict[str, Any]) -> None:
    if PeopleFlags.from_settings(settings).collection_refusal() is not None:
        return  # disabled: no database work, nothing enqueued
    try:
        keyring = load_keyring(settings)
    except SuppressionUnavailableError as exc:
        report_job(ctx, error_code="suppression_unavailable")
        logger.error(
            "people.recovery.keyring_unavailable", extra=_fields(keyring_error=exc.code.value)
        )
        return
    recovery = await _service(keyring).recover()

    async def enqueue(name: str, run_id: str, job_id: str) -> Any:
        return await ctx["redis"].enqueue_job(name, run_id, _job_id=job_id)

    requeued = await redispatch_runs(recovery.rerun, enqueue)
    report_job(ctx, expired=recovery.abandoned, recovered=requeued)
    if recovery.abandoned or requeued:
        logger.info(
            "people.recovery.sweep",
            extra=_fields(abandoned=recovery.abandoned, requeued=requeued),
        )


def _fields(**fields: Any) -> dict[str, Any]:
    return {"extra_fields": fields}


def _log(run_id: str, **fields: Any) -> dict[str, Any]:
    return _fields(people_run_id=run_id, **fields)
