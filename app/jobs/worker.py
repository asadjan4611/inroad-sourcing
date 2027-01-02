"""arq worker entrypoint: `arq app.jobs.worker.WorkerSettings`. Runs as its
own process alongside the FastAPI app - not started by it, so it needs its
own logging setup; app.main's configure_logging() call never runs here."""

from __future__ import annotations

from datetime import UTC
from typing import Any

from arq import cron, func
from arq.connections import RedisSettings

from app.core.logging import configure_logging
from app.core.redis import shutdown_redis_pool, startup_redis_pool
from app.core.settings import settings
from app.jobs.ats_refresh import cron_job as ats_refresh_cron
from app.jobs.betalist_intake import cron_job as betalist_intake_cron
from app.jobs.bluesky_intake import cron_job as bluesky_intake_cron
from app.jobs.canada_corporations_intake import cron_job as canada_corporations_intake_cron
from app.jobs.collect_company_people import (
    JOB_MAX_TRIES,
    JOB_TIMEOUT_SECONDS,
    collect_company_people,
    recover_people_runs,
)
from app.jobs.collect_company_people import JOB_NAME as PEOPLE_JOB_NAME
from app.jobs.collect_company_people import SWEEP_INTERVAL_MINUTES as PEOPLE_SWEEP_MINUTES
from app.jobs.collect_company_signals import (
    SWEEP_INTERVAL_MINUTES,
    collect_company_signals,
    recover_signal_runs,
)
from app.jobs.discover_companies import JOB_TIMEOUT_SECONDS as DISCOVERY_JOB_TIMEOUT_SECONDS
from app.jobs.discover_companies import SWEEP_INTERVAL_MINUTES as DISCOVERY_SWEEP_MINUTES
from app.jobs.discover_companies import discover_companies, recover_discovery_runs
from app.jobs.github_org_intake import cron_job as github_org_intake_cron
from app.jobs.hn_intake import cron_job as hn_intake_cron
from app.jobs.hn_job_intake import cron_job as hn_job_intake_cron
from app.jobs.intake_runs import start_recording
from app.jobs.ireland_cro_intake import cron_job as ireland_cro_intake_cron
from app.jobs.job_board_olostep import cron_job as workinluxembourg_jobs_cron
from app.jobs.job_description_retention import cron_job as job_description_retention_cron
from app.jobs.lead_enrichment import cron_jobs as lead_enrichment_cron_jobs
from app.jobs.nl_ind_intake import cron_job as nl_ind_intake_cron
from app.jobs.open_source_intakes import cron_jobs as open_source_cron_jobs
from app.jobs.portfolio_intake import cron_job as portfolio_intake_cron
from app.jobs.refresh_funding_index import cron_job as refresh_funding_index_cron
from app.jobs.refresh_job_index import cron_job as refresh_job_index_cron
from app.jobs.refresh_uk_sponsor_register import cron_job as refresh_uk_sponsor_register_cron
from app.jobs.register_processing import cron_job as register_processing_cron
from app.jobs.research_company import JOB_MAX_TRIES as RESEARCH_JOB_MAX_TRIES
from app.jobs.research_company import JOB_TIMEOUT_SECONDS as RESEARCH_JOB_TIMEOUT_SECONDS
from app.jobs.research_company import SWEEP_INTERVAL_MINUTES as RESEARCH_SWEEP_MINUTES
from app.jobs.research_company import recover_research_runs, research_company
from app.jobs.sbir_intake import cron_job as sbir_intake_cron
from app.jobs.scheduled import ScheduledJob, configure
from app.jobs.scheduled import startup as start_scheduled_recording
from app.jobs.sec_edgar_intake import cron_job as sec_edgar_intake_cron
from app.jobs.singapore_acra_intake import cron_job as singapore_acra_intake_cron
from app.jobs.uk_companies_house_intake import cron_job as uk_companies_house_intake_cron
from app.jobs.yc_intake import cron_job as yc_intake_cron
from app.pipelines.founder_customers.jobs.find_customers import (
    JOB_TIMEOUT_SECONDS as CUSTOMER_SEARCH_JOB_TIMEOUT_SECONDS,
)
from app.pipelines.founder_customers.jobs.find_customers import (
    SWEEP_INTERVAL_MINUTES as CUSTOMER_SEARCH_SWEEP_MINUTES,
)
from app.pipelines.founder_customers.jobs.find_customers import (
    find_customers,
    recover_customer_searches,
)
from app.pipelines.founder_customers.jobs.read_product import (
    JOB_TIMEOUT_SECONDS as PRODUCT_READ_JOB_TIMEOUT_SECONDS,
)
from app.pipelines.founder_customers.jobs.read_product import (
    read_product,
    recover_product_reads,
)
from app.pipelines.industry_explore.jobs.refresh_industries import (
    JOB_TIMEOUT_SECONDS as INDUSTRY_REFRESH_JOB_TIMEOUT_SECONDS,
)
from app.pipelines.industry_explore.jobs.refresh_industries import (
    cron_jobs as industry_explore_cron_jobs,
)
from app.pipelines.industry_explore.jobs.refresh_industries import refresh_industry
from app.pipelines.industry_explore.jobs.seed_industry import (
    SEED_TIMEOUT_SECONDS,
    seed_industry,
)
from app.pipelines.job_seeker.jobs.project import cron_job as project_opportunities_cron
from app.pipelines.people_search.jobs.find_people import (
    JOB_TIMEOUT_SECONDS as PEOPLE_SEARCH_JOB_TIMEOUT_SECONDS,
)
from app.pipelines.people_search.jobs.find_people import (
    SWEEP_INTERVAL_MINUTES as PEOPLE_SEARCH_SWEEP_MINUTES,
)
from app.pipelines.people_search.jobs.find_people import find_people, recover_people_searches


async def _on_startup(ctx: dict[str, Any]) -> None:
    configure_logging()
    # Jobs that start other runs (the industry refresh's news reads) enqueue
    # through the shared pool, same as the API.
    await startup_redis_pool()
    await start_recording(ctx, WorkerSettings.cron_jobs)
    ctx.update(scheduled_service="inroad-sourcing", scheduled_queue=settings.arq_queue_name)
    await start_scheduled_recording(ctx, WorkerSettings.schedule_catalog)


async def _on_shutdown(ctx: dict[str, Any]) -> None:
    await shutdown_redis_pool()


class WorkerSettings:
    schedule_catalog: list[ScheduledJob]
    functions = [
        func(
            research_company,
            timeout=RESEARCH_JOB_TIMEOUT_SECONDS,
            max_tries=RESEARCH_JOB_MAX_TRIES,
        ),
        collect_company_signals,
        # Company discovery: re-checks COMPANY_DISCOVERY_ENABLED itself.
        func(discover_companies, timeout=DISCOVERY_JOB_TIMEOUT_SECONDS, max_tries=2),
        # Customer search (founder journey): re-checks CUSTOMER_SEARCH_ENABLED.
        func(find_customers, timeout=CUSTOMER_SEARCH_JOB_TIMEOUT_SECONDS, max_tries=2),
        # Read my site (founder journey): re-checks CUSTOMER_SEARCH_ENABLED.
        func(read_product, timeout=PRODUCT_READ_JOB_TIMEOUT_SECONDS, max_tries=2),
        # People search (meet people journey): re-checks PEOPLE_SEARCH_ENABLED.
        func(find_people, timeout=PEOPLE_SEARCH_JOB_TIMEOUT_SECONDS, max_tries=2),
        # Explore the industry: re-checks INDUSTRY_EXPLORE_ENABLED; retries
        # belong to the refresh row's claim, not arq.
        func(refresh_industry, timeout=INDUSTRY_REFRESH_JOB_TIMEOUT_SECONDS, max_tries=1),
        func(seed_industry, timeout=SEED_TIMEOUT_SECONDS, max_tries=1),
        # People runs: retries belong to the run's claim, not arq.
        func(
            collect_company_people,
            name=PEOPLE_JOB_NAME,
            timeout=JOB_TIMEOUT_SECONDS,
            max_tries=JOB_MAX_TRIES,
        ),
    ]
    # Signal-run recovery: abandons runs whose workers kept dying and
    # re-enqueues stalled ones. Harmless while collection is disabled - a
    # re-enqueued run then just fails with `collection_disabled`.
    # People-run recovery only re-offers runs that already exist (created
    # by the authenticated route), and returns at once while people
    # collection is disabled. Neither cron starts a collection on its own.
    cron_jobs = [
        cron(
            recover_signal_runs,
            minute=set(range(0, 60, SWEEP_INTERVAL_MINUTES)),
            run_at_startup=False,
        ),
        cron(
            recover_people_runs,
            minute=set(range(0, 60, PEOPLE_SWEEP_MINUTES)),
            run_at_startup=False,
        ),
        # Research recovery re-offers runs whose lease expired (bounded by
        # MAX_ATTEMPTS claims) and fails exhausted or lost ones. It acts on
        # every run in its database: never run it against a database whose
        # runs are not meant to be retried.
        cron(
            recover_research_runs,
            minute=set(range(0, 60, RESEARCH_SWEEP_MINUTES)),
            run_at_startup=False,
        ),
        cron(
            recover_discovery_runs,
            minute=set(range(1, 60, DISCOVERY_SWEEP_MINUTES)),
            run_at_startup=False,
        ),
        cron(
            recover_customer_searches,
            minute=set(range(2, 60, CUSTOMER_SEARCH_SWEEP_MINUTES)),
            run_at_startup=False,
        ),
        cron(
            recover_product_reads,
            minute=set(range(4, 60, CUSTOMER_SEARCH_SWEEP_MINUTES)),
            run_at_startup=False,
        ),
        cron(
            recover_people_searches,
            minute=set(range(3, 60, PEOPLE_SEARCH_SWEEP_MINUTES)),
            run_at_startup=False,
        ),
        # Hacker News hiring intake: does nothing unless HN_INTAKE_ENABLED.
        # Its expiring lease keeps it to one run at a time across workers.
        hn_intake_cron(),
        hn_job_intake_cron(),
        refresh_funding_index_cron(),
        portfolio_intake_cron(),
        # Job index refresh: does nothing unless JOB_INDEX_REFRESH_ENABLED.
        refresh_job_index_cron(),
        job_description_retention_cron(),
        # UK sponsor register: does nothing unless UK_SPONSOR_REGISTER_ENABLED.
        refresh_uk_sponsor_register_cron(),
        # Company registers and Bluesky: each does nothing unless its
        # *_INTAKE_ENABLED flag is on.
        sec_edgar_intake_cron(),
        ireland_cro_intake_cron(),
        singapore_acra_intake_cron(),
        canada_corporations_intake_cron(),
        bluesky_intake_cron(),
        uk_companies_house_intake_cron(),
        github_org_intake_cron(),
        register_processing_cron(),
        nl_ind_intake_cron(),
        sbir_intake_cron(),
        betalist_intake_cron(),
        # ATS probe of register-lead domains: off unless ATS_REFRESH_ENABLED.
        ats_refresh_cron(),
        # Y Combinator directory: off unless YC_INTAKE_ENABLED.
        yc_intake_cron(),
        # Free, keyless open-data intakes: each does nothing unless its
        # <source>_INTAKE_ENABLED flag is on.
        *open_source_cron_jobs(),
        # Lead enrichment (YC founders, HN hiring inboxes), no key.
        *lead_enrichment_cron_jobs(),
        # Work in Luxembourg (ADEM) offers, rendered by Olostep.
        workinluxembourg_jobs_cron(),
        # Explore the industry: daily start (does nothing unless
        # INDUSTRY_EXPLORE_ENABLED) and the refresh recovery sweep.
        *industry_explore_cron_jobs(),
        # Opportunity index projection: does nothing unless OPPORTUNITY_INDEX_ENABLED.
        project_opportunities_cron(),
    ]
    on_startup = _on_startup
    on_shutdown = _on_shutdown
    redis_settings = RedisSettings.from_dsn(settings.redis_url)
    queue_name = settings.arq_queue_name
    timezone = UTC
    health_check_interval = 60


SCHEDULE_DESCRIPTIONS = {
    "recover_signal_runs": (
        "Recover signal runs",
        "Resume existing signal reads after a worker stops.",
    ),
    "recover_people_runs": (
        "Recover company people reads",
        "Resume existing company people reads after a worker stops.",
    ),
    "recover_research_runs": (
        "Recover company research",
        "Resume existing company research after a worker stops.",
    ),
    "recover_discovery_runs": (
        "Recover company discovery",
        "Resume existing company discovery after a worker stops.",
    ),
    "recover_customer_searches": (
        "Recover customer searches",
        "Resume existing customer searches after a worker stops.",
    ),
    "recover_product_reads": (
        "Recover product reads",
        "Resume existing product website reads after a worker stops.",
    ),
    "recover_people_searches": (
        "Recover people searches",
        "Resume existing people searches after a worker stops.",
    ),
    "clear_stale_job_descriptions": (
        "Clear old job descriptions",
        "Remove job description text after its retention period.",
    ),
    "start_industry_refreshes": (
        "Refresh industries",
        "Start the daily refresh of published industry data.",
    ),
    "recover_industry_refreshes": (
        "Recover industry refreshes",
        "Resume industry refreshes whose worker stopped.",
    ),
    "project_opportunities": (
        "Update opportunity index",
        "Project public source data into the opportunity search index.",
    ),
}
SCHEDULE_FLAGS: dict[str, str | tuple[str, ...]] = {
    "recover_people_runs": ("people_collection_enabled", "people_provider_first_party_enabled"),
    "clear_stale_job_descriptions": "job_description_retention_enabled",
    "start_industry_refreshes": "industry_explore_enabled",
    "project_opportunities": "opportunity_index_enabled",
}
WorkerSettings.schedule_catalog = configure(
    WorkerSettings.cron_jobs,
    service="inroad-sourcing",
    queue=settings.arq_queue_name,
    settings=settings,
    descriptions=SCHEDULE_DESCRIPTIONS,
    flags=SCHEDULE_FLAGS,
)
