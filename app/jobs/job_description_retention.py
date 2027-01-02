"""Daily cron that clears the description text of postings not seen on
their board for JOB_DESCRIPTION_RETENTION_DAYS (app/db/job_retention.py has
the rule). Storage then follows the jobs that are open now, not every job
ever seen. Does nothing unless JOB_DESCRIPTION_RETENTION_ENABLED, re-checked
on every run. Small batches, each its own transaction, so it never holds
many rows locked; its fixed job id keeps it to one run at a time."""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from typing import Any

from arq.cron import CronJob, cron

from app.core.database import async_session_factory
from app.core.logging import exception_fields
from app.core.settings import settings
from app.db import job_retention
from app.jobs.scheduled import report_job

logger = logging.getLogger(__name__)

JOB_ID = "job-description-retention"
JOB_TIMEOUT_SECONDS = 600
BATCH_SIZE = 2000
MAX_BATCHES_PER_RUN = 50


async def clear_stale_job_descriptions(ctx: dict[str, Any]) -> None:
    if not settings.job_description_retention_enabled:
        return
    cutoff = datetime.now(UTC) - timedelta(days=settings.job_description_retention_days)
    cleared = 0
    try:
        for _ in range(MAX_BATCHES_PER_RUN):
            async with async_session_factory() as db:
                count = await job_retention.clear_stale_descriptions(
                    db, unseen_before=cutoff, limit=BATCH_SIZE
                )
                await db.commit()
            cleared += count
            if count < BATCH_SIZE:
                break
    except Exception as exc:
        report_job(ctx, error_code=type(exc).__name__, cleared=cleared)
        logger.error(
            "job_retention.failed",
            extra={"extra_fields": {"cleared": cleared, **exception_fields(exc)}},
        )
        return
    report_job(ctx, cleared=cleared)
    logger.info("job_retention.done", extra={"extra_fields": {"cleared": cleared}})


def cron_job() -> CronJob:
    """Shared by the production and local workers, like refresh_job_index's."""
    return cron(
        clear_stale_job_descriptions,
        hour={3},
        minute={41},
        run_at_startup=False,
        unique=True,
        job_id=JOB_ID,
        timeout=JOB_TIMEOUT_SECONDS,
    )
