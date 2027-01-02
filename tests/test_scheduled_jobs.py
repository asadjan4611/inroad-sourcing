"""The cron monitor records metadata without changing a job's work or failures."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4

import pytest
import pytest_asyncio
from arq.cron import cron
from redis.asyncio import Redis
from redis.exceptions import ConnectionError as RedisConnectionError

from app.core.settings import settings
from app.jobs import scheduled
from app.jobs.worker import WorkerSettings

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def monitor(monkeypatch):
    from app.jobs import locks

    # Functional Redis tests must tolerate a busy shared development host.
    # The bounded-latency test below sets a separate short monitoring deadline.
    monkeypatch.setattr(scheduled, "IO_TIMEOUT", 1)
    monkeypatch.setattr(locks, "_LOCK_IO_TIMEOUT", 1)
    redis = Redis.from_url(settings.redis_url)
    await redis.ping()
    queue = f"scheduled-test-{uuid4().hex}"
    service = f"test-{uuid4().hex}"
    ctx = {"redis": redis, "scheduled_service": service, "scheduled_queue": queue}
    try:
        yield redis, queue, ctx
    finally:
        keys = [key async for key in redis.scan_iter(match=f"scheduled:{service}:*")]
        if keys:
            await redis.delete(*keys)
        await redis.aclose()


async def prepare(monitor, body, **kwargs):
    redis, queue, ctx = monitor
    job = cron(body, name="cron:test_job", minute={0, 10}, job_id="old-fixed-id", **kwargs)
    catalog = scheduled.configure(
        [job],
        service=monitor[2]["scheduled_service"],
        queue=queue,
        settings=SimpleNamespace(),
        descriptions={"test_job": ("Test job", "Exercise metadata without calling a provider.")},
    )
    await scheduled.startup(ctx, catalog)
    return job


async def test_success_records_only_allowed_numeric_counts(monitor):
    async def body(ctx, private):
        return {"sent": 2, "ignored": "person@example.com", "person@example.com": 8}

    job = await prepare(monitor, body)
    assert job.job_id is None and job.unique
    await job.coroutine(monitor[2], "private message body")
    result = await scheduled.read(
        monitor[0], service=monitor[2]["scheduled_service"], queue=monitor[1]
    )
    row = result.jobs[0]
    assert row.last_run.status == "succeeded"
    assert row.last_run.counts == {"sent": 2}
    assert row.last_success_at and row.counts_24h.succeeded == 1
    payload = result.model_dump_json()
    assert "person@example.com" not in payload and "private message body" not in payload


async def test_failure_keeps_class_and_reraises_original(monitor):
    async def body(ctx):
        raise ValueError("private message person@example.com")

    job = await prepare(monitor, body)
    with pytest.raises(ValueError, match="private message"):
        await job.coroutine(monitor[2])
    result = await scheduled.read(
        monitor[0], service=monitor[2]["scheduled_service"], queue=monitor[1]
    )
    assert result.jobs[0].last_run.error_code == "ValueError"
    assert result.jobs[0].counts_24h.failed == 1
    assert "person@example.com" not in result.model_dump_json()


async def test_caught_reported_error_is_failure_without_storing_text(monitor):
    async def body(ctx):
        return {"error": "person@example.com", "processed": 1}

    job = await prepare(monitor, body)
    await job.coroutine(monitor[2])
    result = await scheduled.read(
        monitor[0], service=monitor[2]["scheduled_service"], queue=monitor[1]
    )
    assert result.jobs[0].last_run.status == "failed"
    assert result.jobs[0].last_run.error_code == "job_reported_error"
    assert "person@example.com" not in result.model_dump_json()


async def test_cancelled_work_is_interrupted_and_lock_released(monitor):
    started = asyncio.Event()

    async def body(ctx):
        started.set()
        await asyncio.Event().wait()

    job = await prepare(monitor, body)
    task = asyncio.create_task(job.coroutine(monitor[2]))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    result = await scheduled.read(
        monitor[0], service=monitor[2]["scheduled_service"], queue=monitor[1]
    )
    assert result.jobs[0].last_run.status == "interrupted"
    assert not await monitor[0].exists(
        f"scheduled:{monitor[2]['scheduled_service']}:cron:test_job:lock"
    )


async def test_recording_outage_does_not_break_work(monitor, monkeypatch):
    ran = False

    async def body(ctx):
        nonlocal ran
        ran = True
        return 7

    async def down(*args):
        raise RedisConnectionError("private upstream details")

    job = await prepare(monitor, body)
    monkeypatch.setattr(scheduled, "_begin", down)
    monkeypatch.setattr(scheduled, "_complete", down)
    assert await job.coroutine(monitor[2]) == 7
    assert ran


async def test_lock_contention_does_not_record_false_success(monitor):
    async def body(ctx):
        pytest.fail("contended work must not start")

    job = await prepare(monitor, body)
    await monitor[0].set(
        f"scheduled:{monitor[2]['scheduled_service']}:cron:test_job:lock", "another-owner", ex=30
    )
    await job.coroutine(monitor[2])
    result = await scheduled.read(
        monitor[0], service=monitor[2]["scheduled_service"], queue=monitor[1]
    )
    assert result.jobs[0].last_run is None
    assert result.jobs[0].counts_24h.succeeded == 0


async def test_history_prunes_old_and_caps_recent_without_losing_daily_counts(monitor, monkeypatch):
    async def body(ctx):
        return None

    job = await prepare(monitor, body)
    prefix = f"scheduled:{monitor[2]['scheduled_service']}:{monitor[1]}"
    old = scheduled.ScheduledRun(
        id="expired",
        status="succeeded",
        started_at=datetime.now(UTC) - timedelta(days=31),
        finished_at=datetime.now(UTC) - timedelta(days=31),
    )
    await monitor[0].zadd(
        f"{prefix}:cron:test_job:history", {old.model_dump_json(): old.started_at.timestamp()}
    )
    monkeypatch.setattr(scheduled, "MAX_RUNS", 3)
    for _ in range(4):
        await job.coroutine(monitor[2])
    assert await monitor[0].zcard(f"{prefix}:cron:test_job:history") == 3
    result = await scheduled.read(
        monitor[0], service=monitor[2]["scheduled_service"], queue=monitor[1]
    )
    assert all(run.id != "expired" for run in result.jobs[0].recent_runs)
    assert result.jobs[0].daily_outcomes[-1].succeeded == 4
    assert 0 < await monitor[0].ttl(f"{prefix}:cron:test_job:history") <= scheduled.KEEP_SECONDS


async def test_crashed_attempt_expires_and_next_attempt_keeps_interrupted_outcome(monitor):
    async def body(ctx):
        return None

    job = await prepare(monitor, body)
    prefix = f"scheduled:{monitor[2]['scheduled_service']}:{monitor[1]}"
    run = scheduled.ScheduledRun(
        id="crashed",
        status="running",
        started_at=datetime.now(UTC) - timedelta(minutes=10),
        deadline_at=datetime.now(UTC) - timedelta(minutes=1),
    )
    await scheduled._attempt(monitor[0], prefix, job.name, run)
    result = await scheduled.read(
        monitor[0], service=monitor[2]["scheduled_service"], queue=monitor[1]
    )
    assert result.jobs[0].last_run.status == "interrupted"
    await job.coroutine(monitor[2])
    result = await scheduled.read(
        monitor[0], service=monitor[2]["scheduled_service"], queue=monitor[1]
    )
    assert result.jobs[0].counts_24h.interrupted == 1
    assert result.jobs[0].counts_24h.succeeded == 1
    assert result.jobs[0].daily_outcomes[-1].interrupted == 1


async def test_published_catalog_preserves_worker_flags_and_profile(monitor):
    async def body(ctx):
        return None

    first, excluded = cron(body, name="cron:first"), cron(body, name="cron:excluded")
    worker_settings = SimpleNamespace(feature_enabled=False)
    catalog = scheduled.configure(
        [first],
        all_crons=[first, excluded],
        service=monitor[2]["scheduled_service"],
        queue=monitor[1],
        settings=worker_settings,
        flags={"first": "feature_enabled"},
        descriptions={"first": ("First", "First job."), "excluded": ("Excluded", "Not selected.")},
    )
    await scheduled.startup(monitor[2], catalog)
    worker_settings.feature_enabled = True
    result = await scheduled.read(
        monitor[0], service=monitor[2]["scheduled_service"], queue=monitor[1]
    )
    assert not result.jobs[0].enabled and result.jobs[0].registered
    assert not result.jobs[1].registered
    assert result.jobs[0].next_run_at is None
    assert result.timezone == "UTC"


async def test_missing_catalog_is_not_an_empty_healthy_worker(monitor):
    result = await scheduled.read(
        monitor[0], service=monitor[2]["scheduled_service"], queue=monitor[1]
    )
    assert result.published_at is None and result.history_started_at is None


async def test_every_registered_cron_has_a_name_description_and_utc_schedule():
    assert WorkerSettings.timezone == UTC
    assert {job.name for job in WorkerSettings.cron_jobs} == {
        job.key for job in WorkerSettings.schedule_catalog
    }
    assert all(
        job.label.strip() and job.description.strip() for job in WorkerSettings.schedule_catalog
    )
    assert all(job.job_id is None and job.unique for job in WorkerSettings.cron_jobs)


@pytest.mark.parametrize(
    "options,expected",
    [
        ({"minute": None}, datetime(2027, 1, 1, 10, 1, 0, 123456, tzinfo=UTC)),
        ({"minute": 30}, datetime(2027, 1, 1, 10, 30, 0, 123456, tzinfo=UTC)),
        ({"hour": 3, "minute": 0}, datetime(2027, 1, 2, 3, 0, 0, 123456, tzinfo=UTC)),
        (
            {"weekday": "mon", "hour": 3, "minute": 0},
            datetime(2027, 1, 4, 3, 0, 0, 123456, tzinfo=UTC),
        ),
        ({"day": 1, "hour": 3, "minute": 0}, datetime(2027, 2, 1, 3, 0, 0, 123456, tzinfo=UTC)),
    ],
)
async def test_next_run_uses_arq_in_utc(options, expected):
    assert scheduled.Schedule(**options).next(datetime(2027, 1, 1, 10, 0, tzinfo=UTC)) == expected


async def test_new_cron_without_plain_description_is_rejected():
    async def missing(ctx):
        return None

    with pytest.raises(ValueError, match="plain name and description"):
        scheduled.configure([cron(missing)], service="test", queue="q", settings=SimpleNamespace())


async def test_handled_failure_report_preserves_none_return_and_marks_failure(monitor):
    async def body(ctx):
        scheduled.report_job(ctx, error_code="ValueError", cleared=3)
        return None

    job = await prepare(monitor, body)
    assert await job.coroutine(monitor[2]) is None
    result = await scheduled.read(
        monitor[0], service=monitor[2]["scheduled_service"], queue=monitor[1]
    )
    assert result.jobs[0].last_run.status == "failed"
    assert result.jobs[0].last_run.error_code == "ValueError"
    assert result.jobs[0].last_run.counts == {"cleared": 3}
    assert monitor[2]["scheduled_outcome"] == "failed"


async def test_slow_recorder_is_bounded_and_work_keeps_running(monitor, monkeypatch):
    async def body(ctx):
        return 1

    async def slow(*args):
        async with asyncio.timeout(scheduled.IO_TIMEOUT):
            await asyncio.sleep(5)

    job = await prepare(monitor, body)
    monkeypatch.setattr(scheduled, "IO_TIMEOUT", 0.02)
    monkeypatch.setattr(scheduled, "_begin", slow)
    monkeypatch.setattr(scheduled, "_complete", slow)
    async with asyncio.timeout(3):
        assert await job.coroutine(monitor[2]) == 1


async def test_lock_redis_outage_prevents_work(monitor, monkeypatch):
    called = False

    async def body(ctx):
        nonlocal called
        called = True

    async def down(*args, **kwargs):
        raise RedisConnectionError("private upstream")

    job = await prepare(monitor, body)
    monkeypatch.setattr(monitor[0], "set", down)
    with pytest.raises((RedisConnectionError, RuntimeError)):
        await job.coroutine(monitor[2])
    assert not called


async def test_worker_timeout_interrupts_work_before_ownership_lease_expires(monitor):
    cancelled = asyncio.Event()

    async def body(ctx):
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    job = await prepare(monitor, body, timeout=0.02)
    with pytest.raises(TimeoutError):
        await job.coroutine(monitor[2])
    assert cancelled.is_set()
    result = await scheduled.read(
        monitor[0], service=monitor[2]["scheduled_service"], queue=monitor[1]
    )
    assert result.jobs[0].last_run.status == "failed"
    assert result.jobs[0].last_run.error_code == "TimeoutError"


async def test_selected_worker_schedule_wins_over_production_catalog(monitor):
    async def body(ctx):
        return None

    actual = cron(body, name="cron:selected", minute=15, timeout=12, run_at_startup=True)
    declared = cron(body, name="cron:selected", minute=0, timeout=60)
    catalog = scheduled.configure(
        [actual],
        all_crons=[declared],
        service=monitor[2]["scheduled_service"],
        queue=monitor[1],
        settings=SimpleNamespace(),
        descriptions={"selected": ("Selected", "Actual worker schedule.")},
    )
    assert catalog[0].schedule.minute == 15
    assert catalog[0].timeout_seconds == 12
    assert catalog[0].run_at_startup


async def test_daily_zero_buckets_never_precede_history_baseline(monitor):
    async def body(ctx):
        return None

    await prepare(monitor, body)
    result = await scheduled.read(
        monitor[0], service=monitor[2]["scheduled_service"], queue=monitor[1]
    )
    assert [day.day for day in result.jobs[0].daily_outcomes] == [result.history_started_at.date()]


@pytest.mark.parametrize(
    "options",
    [
        {"month": 13},
        {"day": 32},
        {"hour": -1},
        {"minute": []},
        {"weekday": "bad"},
        {"weekday": [7]},
        {"month": 2, "day": 30},
    ],
)
async def test_invalid_schedules_are_rejected_before_arq_calculation(options):
    with pytest.raises(ValueError):
        scheduled.Schedule(**options)


async def test_api_reads_the_worker_queue_even_when_its_own_default_differs(monitor):
    async def body(ctx):
        return 2

    job = await prepare(monitor, body)
    await job.coroutine(monitor[2])
    result = await scheduled.read(
        monitor[0], service=monitor[2]["scheduled_service"], queue="different-api-default"
    )
    assert result.queue == monitor[1]
    assert result.jobs[0].last_run.counts == {"count": 2}
    assert result.jobs[0].registered


async def test_recent_old_runs_remain_visible_without_changing_last_day_counts(monitor):
    async def body(ctx):
        return None

    await prepare(monitor, body)
    now = datetime.now(UTC)
    prefix = f"scheduled:{monitor[2]['scheduled_service']}:{monitor[1]}"
    rows = [
        scheduled.ScheduledRun(
            id=f"old-{index}",
            status="succeeded",
            started_at=now - timedelta(days=2, seconds=index),
            finished_at=now - timedelta(days=2, seconds=index),
        )
        for index in range(60)
    ]
    await monitor[0].zadd(
        f"{prefix}:cron:test_job:history",
        {run.model_dump_json(): run.started_at.timestamp() for run in rows},
    )
    result = await scheduled.read(
        monitor[0], service=monitor[2]["scheduled_service"], queue=monitor[1]
    )
    assert len(result.jobs[0].recent_runs) == 50
    assert result.jobs[0].last_run.id == "old-0"
    assert result.jobs[0].counts_24h.succeeded == 0


async def test_two_cron_copies_cannot_enter_the_body_together(monitor):
    entered, finish = asyncio.Event(), asyncio.Event()
    calls = 0

    async def body(ctx):
        nonlocal calls
        calls += 1
        entered.set()
        await finish.wait()

    job = await prepare(monitor, body)
    first = asyncio.create_task(job.coroutine(monitor[2].copy()))
    await entered.wait()
    try:
        assert await job.coroutine(monitor[2].copy()) is None
        assert calls == 1
    finally:
        finish.set()
        await first


async def test_an_old_owner_cannot_release_a_new_owners_lock(monitor):
    from app.jobs.locks import job_lock

    key = f"scheduled:{monitor[2]['scheduled_service']}:{monitor[1]}:ownership-check"
    async with job_lock(monitor[0], key, 1) as acquired:
        assert acquired
        await monitor[0].set(key, "new-owner", px=1000)
    assert await monitor[0].get(key) == b"new-owner"


async def test_reused_context_does_not_leak_a_previous_jobs_failure(monitor):
    calls = 0

    async def body(ctx):
        nonlocal calls
        calls += 1
        if calls == 1:
            scheduled.report_job(ctx, error_code="dispatch_failed", failed=1)
        else:
            return {"processed": 2}

    job = await prepare(monitor, body)
    await job.coroutine(monitor[2])
    await job.coroutine(monitor[2])
    result = await scheduled.read(
        monitor[0], service=monitor[2]["scheduled_service"], queue=monitor[1]
    )
    assert result.jobs[0].last_run.status == "succeeded"
    assert result.jobs[0].last_run.counts == {"processed": 2}
    assert result.jobs[0].last_run.error_code is None
    assert result.jobs[0].counts_24h.failed == 1
    assert result.jobs[0].counts_24h.succeeded == 1


async def test_same_cron_cannot_overlap_across_worker_queues(monitor):
    entered, finish = asyncio.Event(), asyncio.Event()
    calls = 0

    async def body(ctx):
        nonlocal calls
        calls += 1
        if calls == 1:
            entered.set()
            await finish.wait()

    first = await prepare(monitor, body)
    other = cron(body, name="cron:test_job")
    scheduled.configure(
        [other],
        service=monitor[2]["scheduled_service"],
        queue=monitor[1] + "-other",
        settings=SimpleNamespace(),
        descriptions={"test_job": ("Test job", "Test cross-queue ownership.")},
    )
    task = asyncio.create_task(first.coroutine(monitor[2].copy()))
    await entered.wait()
    try:
        await other.coroutine(monitor[2].copy())
        assert calls == 1
    finally:
        finish.set()
        await task
