"""arq cron job that keeps the opportunity index in step with the tables
sourcing already keeps. Every ten minutes; does nothing unless
OPPORTUNITY_INDEX_ENABLED, checked on every run. One run at a time: fixed job
id, a timeout past the run's own time budget, and every write is safe to
repeat. A first run on a large database spreads over several runs: each stops
when its time budget is used and the next goes on from the saved position."""

from __future__ import annotations

import logging
from typing import Any

from arq import cron
from arq.cron import CronJob

from app.core.database import async_session_factory
from app.core.logging import exception_fields
from app.core.settings import settings
from app.jobs.scheduled import report_job
from app.pipelines.job_seeker.core import policy
from app.pipelines.job_seeker.services import projection

logger = logging.getLogger(__name__)


async def project_opportunities(ctx: dict[str, Any]) -> None:
    if not settings.opportunity_index_enabled:
        logger.info("opportunity_index.disabled")
        return
    try:
        counts = await projection.run(async_session_factory)
        report_job(
            ctx,
            processed=sum(count for key, count in counts.items() if key != "skipped"),
            skipped=counts.get("skipped", 0),
        )
    except Exception as exc:  # noqa: BLE001 - logged without its message; the next run retries
        report_job(ctx, error_code=type(exc).__name__)
        logger.error(
            "opportunity_index.project_failed", extra={"extra_fields": exception_fields(exc)}
        )


def cron_job() -> CronJob:
    return cron(
        project_opportunities,
        minute=set(policy.PROJECT_CRON_MINUTES),
        run_at_startup=False,
        unique=True,
        job_id=policy.PROJECT_JOB_ID,
        timeout=policy.PROJECT_JOB_TIMEOUT_SECONDS,
    )
