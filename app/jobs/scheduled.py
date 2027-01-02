"""Worker-published cron schedules and bounded, content-free execution history."""

from __future__ import annotations

import asyncio
import calendar
import functools
import json
import logging
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from typing import Any, Literal
from uuid import uuid4

from arq.constants import health_check_key_suffix
from arq.cron import CronJob, next_cron
from pydantic import AwareDatetime, BaseModel, Field, model_validator

from app.jobs.locks import job_lock

logger = logging.getLogger(__name__)
KEEP_SECONDS = 30 * 24 * 60 * 60
MAX_RUNS = 10_000
# The job list is published once, at worker start, so a slow Redis must not lose it.
IO_TIMEOUT = 2
_FIELDS = ("month", "day", "weekday", "hour", "minute", "second", "microsecond")
_COUNTS = frozenset(
    {
        "processed",
        "created",
        "updated",
        "deleted",
        "queued",
        "recovered",
        "failed",
        "skipped",
        "sent",
        "held",
        "expired",
        "ingested",
        "matched",
        "backfilled",
        "plans",
        "projects",
        "rows",
        "cleared",
        "count",
        "requests",
        "found",
        "stored",
        "read",
    }
)


def safe_counts(value: Any) -> dict[str, int]:
    if not isinstance(value, dict):
        return {}
    return {
        key: count
        for key, count in value.items()
        if key in _COUNTS and isinstance(count, int) and not isinstance(count, bool)
    }


def safe_code(value: Any) -> str | None:
    if value is None:
        return None
    return (
        value
        if isinstance(value, str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,79}", value)
        else "job_failed"
    )


def report_job(ctx: dict[str, Any], *, error_code: str | None = None, **counts: int) -> None:
    """A job that handles a failure can still report its outcome without payloads."""
    report = ctx.setdefault("scheduled_report", {"counts": {}})
    report["counts"].update(safe_counts(counts))
    if error_code:
        report["error_code"] = safe_code(error_code)


class Schedule(BaseModel):
    month: int | list[int] | None = None
    day: int | list[int] | None = None
    weekday: int | list[int] | str | None = None
    hour: int | list[int] | None = None
    minute: int | list[int] | None = None
    second: int | list[int] | None = 0
    microsecond: int = 123456

    @model_validator(mode="after")
    def valid_schedule(self) -> Schedule:
        ranges = {
            "month": (1, 12),
            "day": (1, 31),
            "hour": (0, 23),
            "minute": (0, 59),
            "second": (0, 59),
            "microsecond": (0, 999999),
        }
        for name, (low, high) in ranges.items():
            value = getattr(self, name)
            if value is None:
                continue
            values = value if isinstance(value, list) else [value]
            if not values or any(not low <= number <= high for number in values):
                raise ValueError(f"Invalid cron {name}")
        if isinstance(self.weekday, str):
            if self.weekday.lower() not in ("mon", "tue", "wed", "thu", "fri", "sat", "sun"):
                raise ValueError("Invalid cron weekday")
        elif self.weekday is not None:
            weekdays = self.weekday if isinstance(self.weekday, list) else [self.weekday]
            if not weekdays or any(not 0 <= day <= 6 for day in weekdays):
                raise ValueError("Invalid cron weekday")
        months = (
            self.month
            if isinstance(self.month, list)
            else [self.month]
            if self.month
            else range(1, 13)
        )
        days = self.day if isinstance(self.day, list) else [self.day] if self.day else [1]
        if not any(day <= calendar.monthrange(2028, month)[1] for month in months for day in days):
            raise ValueError("Cron date never occurs")
        return self

    def next(self, now: datetime) -> datetime:
        return next_cron(now.astimezone(UTC), **self.model_dump())


class OutcomeCounts(BaseModel):
    succeeded: int = 0
    failed: int = 0
    interrupted: int = 0
    skipped: int = 0
    running: int = 0


class DailyOutcome(OutcomeCounts):
    day: date


class ScheduledRun(BaseModel):
    id: str
    job_try: int = 1
    status: Literal["running", "succeeded", "failed", "interrupted", "skipped"]
    started_at: AwareDatetime
    finished_at: AwareDatetime | None = None
    duration_ms: int | None = None
    error_code: str | None = None
    counts: dict[str, int] = Field(default_factory=dict)
    deadline_at: AwareDatetime | None = None


class ScheduledJob(BaseModel):
    key: str
    function: str
    label: str
    description: str
    registered: bool
    enabled: bool
    enabled_setting: str | None = None
    tracking: Literal["redis", "intake", "job_runs"] = "redis"
    source_key: str | None = None
    schedule: Schedule
    run_at_startup: bool
    timeout_seconds: float
    next_run_at: AwareDatetime | None = None
    history_available: bool = False
    history_started_at: AwareDatetime | None = None
    last_run: ScheduledRun | None = None
    last_success_at: AwareDatetime | None = None
    counts_24h: OutcomeCounts = Field(default_factory=OutcomeCounts)
    daily_outcomes: list[DailyOutcome] = Field(default_factory=list)
    recent_runs: list[ScheduledRun] = Field(default_factory=list)


class ScheduledJobsOut(BaseModel):
    service: str
    queue: str
    timezone: Literal["UTC"] = "UTC"
    checked_at: AwareDatetime
    published_at: AwareDatetime | None = None
    history_started_at: AwareDatetime | None = None
    worker_heartbeat: bool = False
    jobs: list[ScheduledJob] = Field(default_factory=list)


def _prefix(service: str, queue: str) -> str:
    return f"scheduled:{service}:{queue}"


def _project(run: ScheduledRun, now: datetime) -> ScheduledRun:
    if run.status == "running" and run.deadline_at and run.deadline_at <= now:
        return run.model_copy(
            update={
                "status": "interrupted",
                "finished_at": run.deadline_at,
                "duration_ms": int((run.deadline_at - run.started_at).total_seconds() * 1000),
                "error_code": "worker_interrupted",
            }
        )
    return run


async def _attempt(redis: Any, prefix: str, key: str, run: ScheduledRun) -> None:
    """No job arguments, return bodies, identifiers or exception text enter Redis."""
    async with asyncio.timeout(IO_TIMEOUT):
        active = f"{prefix}:{key}:active"
        await redis.set(active, run.model_dump_json(), ex=KEEP_SECONDS)


async def _complete(redis: Any, prefix: str, key: str, run: ScheduledRun) -> None:
    async with asyncio.timeout(IO_TIMEOUT):
        history = f"{prefix}:{key}:history"
        day = f"{prefix}:{key}:day:{run.started_at.date().isoformat()}"
        # This transaction updates only metadata created by this recorder.
        async with redis.pipeline(transaction=True) as pipe:
            pipe.zadd(history, {run.model_dump_json(): run.started_at.timestamp()})
            pipe.zremrangebyscore(history, "-inf", datetime.now(UTC).timestamp() - KEEP_SECONDS)
            pipe.zremrangebyrank(history, 0, -MAX_RUNS - 1)
            pipe.expire(history, KEEP_SECONDS)
            pipe.hincrby(day, run.status, 1)
            pipe.expire(day, KEEP_SECONDS)
            pipe.delete(f"{prefix}:{key}:active")
            if run.status == "succeeded" and run.finished_at is not None:
                pipe.set(f"{prefix}:{key}:success", run.finished_at.isoformat(), ex=KEEP_SECONDS)
            await pipe.execute()


async def _safe(operation: Any) -> Any:
    try:
        return await operation
    except Exception:  # Monitoring must never change the job outcome.
        logger.warning("scheduled job history unavailable")
        return None


async def _begin(redis: Any, prefix: str, key: str, run: ScheduledRun) -> None:
    async with asyncio.timeout(IO_TIMEOUT):
        previous = await redis.get(f"{prefix}:{key}:active")
    if previous:
        old = _project(ScheduledRun.model_validate_json(previous), run.started_at)
        if old.status == "interrupted":
            await _complete(redis, prefix, key, old)
    await _attempt(redis, prefix, key, run)


def _wrap(job: CronJob, entry: ScheduledJob, service: str, queue: str) -> None:
    original = getattr(job.coroutine, "scheduled_original", job.coroutine)
    prefix = _prefix(service, queue)

    @functools.wraps(original)
    async def recorded(ctx: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
        # The local run-all job intentionally reuses one context across crons.
        for field in (
            "scheduled_report",
            "scheduled_counts",
            "scheduled_outcome",
            "scheduled_error_code",
            "scheduled_lock_skipped",
        ):
            ctx.pop(field, None)
        redis = ctx["redis"]
        # Lock failure is deliberately closed; recording failure is deliberately open.
        async with job_lock(
            redis, f"scheduled:{service}:{entry.key}:lock", entry.timeout_seconds
        ) as acquired:
            if not acquired:
                ctx["scheduled_lock_skipped"] = True
                return None
            run = ScheduledRun(
                id=uuid4().hex,
                job_try=ctx.get("job_try", 1),
                status="running",
                started_at=datetime.now(UTC),
            )
            run.deadline_at = run.started_at + timedelta(seconds=entry.timeout_seconds + 30)
            track = (
                entry.tracking == "redis" and entry.enabled and bool(ctx.get("scheduled_recording"))
            )
            if track:
                await _safe(_begin(redis, prefix, entry.key, run))
            try:
                async with asyncio.timeout(entry.timeout_seconds):
                    result = await original(ctx, *args, **kwargs)
                run.status = "succeeded"
                if isinstance(result, dict):
                    if any(
                        result.get(key)
                        for key in ("error", "error_code", "feed_error", "backfill_error")
                    ):
                        run.status, run.error_code = "failed", "job_reported_error"
                    elif result.get("enabled") is False or result.get("configured") is False:
                        run.status = "skipped"
                if isinstance(result, int) and not isinstance(result, bool):
                    run.counts = {"count": result}
                elif isinstance(result, dict):
                    run.counts = safe_counts(result)
                report = ctx.get("scheduled_report", {})
                run.counts.update(safe_counts(report.get("counts")))
                if report.get("error_code"):
                    run.status, run.error_code = "failed", safe_code(report["error_code"])
                return result
            except asyncio.CancelledError:
                run.status, run.error_code = "interrupted", "cancelled"
                raise
            except Exception as exc:
                run.status = "failed"
                run.error_code = type(exc).__name__[:80]
                raise
            finally:
                ctx["scheduled_counts"] = run.counts.copy()
                ctx["scheduled_outcome"] = run.status
                ctx["scheduled_error_code"] = run.error_code
                if track:
                    run.finished_at = datetime.now(UTC)
                    run.duration_ms = max(
                        0, int((run.finished_at - run.started_at).total_seconds() * 1000)
                    )
                    await _safe(_complete(redis, prefix, entry.key, run))

    recorded.scheduled_original = original  # type: ignore[attr-defined]
    job.coroutine = recorded
    # arq includes the due timestamp when no fixed id is set. Its old job/retry
    # key therefore cannot suppress subsequent ticks after a worker crash.
    job.job_id = None
    job.unique = True


def configure(
    crons: Sequence[CronJob],
    *,
    service: str,
    queue: str,
    settings: Any,
    default_timeout: float = 300,
    flags: Mapping[str, str | tuple[str, ...]] | None = None,
    descriptions: dict[str, tuple[str, str]] | None = None,
    all_crons: Sequence[CronJob] | None = None,
) -> list[ScheduledJob]:
    """Called by the worker, with its actual selected list and runtime settings."""
    selected = {job.name: job for job in crons}
    catalog = []
    for declared in all_crons if all_crons is not None else crons:
        job = selected.get(declared.name, declared)
        function = job.name.removeprefix("cron:")
        source = getattr(job.coroutine, "intake_source", None)
        flag = source.flag if source else (flags or {}).get(function)
        if source:
            label, description = (
                source.label,
                f"Read {source.label} and update public source records.",
            )
        else:
            if function not in (descriptions or {}):
                raise ValueError(f"Scheduled job needs a plain name and description: {function}")
            label, description = (descriptions or {})[function]
        values = {
            name: sorted(value) if isinstance(value := getattr(job, name), set) else value
            for name in _FIELDS
        }
        entry = ScheduledJob(
            key=job.name,
            function=function,
            label=label,
            description=description,
            registered=job.name in selected,
            enabled=all(bool(getattr(settings, name)) for name in flag)
            if isinstance(flag, tuple)
            else bool(getattr(settings, flag))
            if flag
            else True,
            enabled_setting=" & ".join(flag) if isinstance(flag, tuple) else flag,
            tracking="intake" if source else "redis",
            source_key=source.key if source else None,
            schedule=Schedule.model_validate(values),
            run_at_startup=job.run_at_startup,
            timeout_seconds=job.timeout_s if job.timeout_s is not None else default_timeout,
        )
        catalog.append(entry)
        if job.name in selected:
            _wrap(selected[job.name], entry, service, queue)
    return catalog


async def startup(ctx: dict[str, Any], catalog: Sequence[ScheduledJob]) -> None:
    ctx["scheduled_recording"] = True
    # Service/queue are supplied explicitly in worker context, not inferred from API settings.
    service, queue = ctx["scheduled_service"], ctx["scheduled_queue"]
    prefix, now = _prefix(service, queue), datetime.now(UTC)

    async def publish() -> None:
        async with asyncio.timeout(IO_TIMEOUT):
            async with ctx["redis"].pipeline(transaction=True) as pipe:
                pipe.set(f"{prefix}:since", now.isoformat(), nx=True)
                pipe.set(
                    f"{prefix}:catalog",
                    json.dumps(
                        {
                            "published_at": now.isoformat(),
                            "jobs": [job.model_dump(mode="json") for job in catalog],
                        }
                    ),
                )
                pipe.set(f"scheduled:{service}:worker-queue", queue)
                await pipe.execute()

    await _safe(publish())


async def read(redis: Any, *, service: str, queue: str) -> ScheduledJobsOut:
    now, prefix = datetime.now(UTC), _prefix(service, queue)
    async with asyncio.timeout(5):
        worker_queue = await redis.get(f"scheduled:{service}:worker-queue")
        if worker_queue:
            queue = worker_queue.decode() if isinstance(worker_queue, bytes) else worker_queue
            prefix = _prefix(service, queue)
        async with redis.pipeline(transaction=False) as pipe:
            pipe.get(f"{prefix}:catalog")
            pipe.get(f"{prefix}:since")
            pipe.exists(f"{queue}{health_check_key_suffix}")
            raw, since, heartbeat = await pipe.execute()
        result = ScheduledJobsOut(
            service=service,
            queue=queue,
            checked_at=now,
            worker_heartbeat=bool(heartbeat),
            history_started_at=datetime.fromisoformat(
                since.decode() if isinstance(since, bytes) else since
            )
            if since
            else None,
        )
        if not raw:
            return result
        published = json.loads(raw)
        result.published_at = datetime.fromisoformat(published["published_at"])
        result.jobs = [ScheduledJob.model_validate(job) for job in published["jobs"]]
        days = [(now - timedelta(days=offset)).date() for offset in range(29, -1, -1)]
        recorded = [job for job in result.jobs if job.tracking == "redis"]
        async with redis.pipeline(transaction=True) as pipe:
            for job in recorded:
                key = f"{prefix}:{job.key}"
                pipe.get(f"{key}:active")
                pipe.zrevrangebyscore(
                    f"{key}:history", "+inf", now.timestamp() - KEEP_SECONDS, start=0, num=50
                )
                pipe.zrevrangebyscore(
                    f"{key}:history",
                    "+inf",
                    (now - timedelta(days=1)).timestamp(),
                    start=0,
                    num=MAX_RUNS,
                )
                pipe.get(f"{key}:success")
                for day in days:
                    pipe.hgetall(f"{key}:day:{day.isoformat()}")
            data = iter(await pipe.execute())
        for job in result.jobs:
            job.history_started_at = result.history_started_at
            if job.registered and job.enabled:
                job.next_run_at = job.schedule.next(now)
            if job.tracking != "redis":
                continue
            job.history_available = True
            active, rows, today, success = next(data), next(data), next(data), next(data)
            runs = [ScheduledRun.model_validate_json(row) for row in rows]
            pending = _project(ScheduledRun.model_validate_json(active), now) if active else None
            # A completion between pipeline reads must not count one attempt twice.
            if pending and any(run.id == pending.id for run in runs):
                pending = None
            if pending:
                runs.insert(0, pending)
            runs.sort(key=lambda run: run.started_at, reverse=True)
            job.recent_runs = runs[:50]
            job.last_run = runs[0] if runs else None
            last_day = [ScheduledRun.model_validate_json(row) for row in today]
            if pending:
                last_day.append(pending)
            for run in last_day:
                if run.started_at >= now - timedelta(days=1):
                    setattr(job.counts_24h, run.status, getattr(job.counts_24h, run.status) + 1)
            if success:
                job.last_success_at = datetime.fromisoformat(
                    success.decode() if isinstance(success, bytes) else success
                )
            for day in days:
                values = next(data)
                counts = {
                    (k.decode() if isinstance(k, bytes) else k): int(v) for k, v in values.items()
                }
                daily = DailyOutcome(day=day, **counts)
                if pending and pending.started_at.date() == day:
                    setattr(daily, pending.status, getattr(daily, pending.status) + 1)
                if job.history_started_at and day >= job.history_started_at.date():
                    job.daily_outcomes.append(daily)
        return result
