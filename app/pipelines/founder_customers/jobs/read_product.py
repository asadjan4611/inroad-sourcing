"""arq job for a product read: claims it, reads the founder's site with the
product setting under a deadline, and records the outcome with the claim
held. Off when customer search is off."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import replace
from datetime import timedelta
from typing import Any
from urllib.parse import urlsplit
from uuid import UUID

from app.core.database import async_session_factory
from app.core.olostep_cache import RedisOlostepCache
from app.core.settings import settings
from app.domain.llm import LLMCallBudget, LLMError, StructuredLLMProvider
from app.domain.olostep import DEFAULT_OLOSTEP_POLICY, OlostepCallBudget
from app.jobs.scheduled import report_job
from app.llm.factory import structured_provider
from app.net import web_access
from app.net.web_access import WebAccess
from app.pipelines.founder_customers.core.policy import (
    PRODUCT_READ_JOB_NAME,
    PRODUCT_READ_MAX_ATTEMPTS,
    CustomerSearchErrorCode,
    product_read_job_id,
)
from app.pipelines.founder_customers.db import product_read as read_db
from app.pipelines.founder_customers.shared.model_calls import BudgetShare
from app.pipelines.founder_customers.steps.product import setting
from app.pipelines.founder_customers.steps.product.stage import ProductReader
from app.services.source_augmentation import SourceAugmentationService

logger = logging.getLogger(__name__)

JOB_NAME = PRODUCT_READ_JOB_NAME
JOB_TIMEOUT_SECONDS = int(setting.DEADLINE_SECONDS) + 60
CLAIM_TTL = timedelta(seconds=JOB_TIMEOUT_SECONDS + 60)
PENDING_ABANDONED_AFTER = timedelta(minutes=30)


def _sessions():
    return async_session_factory()


def _llm(budget: LLMCallBudget) -> StructuredLLMProvider | None:
    try:
        return structured_provider(
            budget,
            max_input_tokens=setting.SUMMARY_MAX_INPUT,
            max_output_tokens=setting.SUMMARY_MAX_OUTPUT,
        )
    except LLMError as exc:
        logger.warning("product_read.llm_unavailable", extra={"extra_fields": {"code": exc.code}})
        return None


def _gap_filler(redis: Any) -> tuple[SourceAugmentationService | None, WebAccess | None]:
    """Olostep fills only what our own fetcher could not read, as in the
    job seeker's research. None without a key: the read goes on without it."""
    if not settings.olostep_collection_enabled:
        return None, None
    budget = OlostepCallBudget(setting.OLOSTEP_CALLS)
    client = web_access.open_web(redis, budget)
    if client is None:
        return None, None
    service = SourceAugmentationService(
        olostep=client,
        crawl_policy=setting.CRAWL,
        policy=replace(DEFAULT_OLOSTEP_POLICY, max_calls=setting.OLOSTEP_CALLS),
        cache=RedisOlostepCache(redis) if redis is not None else None,
        budget=budget,
    )
    return service, client


def domain_of(website: str) -> str:
    return (urlsplit(website).hostname or "").removeprefix("www.")


async def read_product(ctx: dict[str, Any], read_id: str) -> None:
    read_uuid = UUID(read_id)
    async with _sessions() as db:
        claim = await read_db.claim_read(
            db, read_id=read_uuid, ttl=CLAIM_TTL, max_attempts=PRODUCT_READ_MAX_ATTEMPTS
        )
    if claim is None:
        logger.info(
            "product_read.duplicate_delivery_ignored", extra={"extra_fields": {"read": read_id}}
        )
        return

    async def fail(code: CustomerSearchErrorCode) -> None:
        async with _sessions() as db:
            await read_db.fail_read(db, claim=claim, code=code)

    if not settings.customer_search_enabled:
        await fail(CustomerSearchErrorCode.SEARCH_DISABLED)
        return

    redis = ctx.get("redis")
    budget = LLMCallBudget(setting.LLM_CALLS)
    augmentation, client = _gap_filler(redis)
    reader = ProductReader(
        llm=_llm(budget),
        extraction_llm=_llm(BudgetShare(budget, keep=setting.SUMMARY_CALLS)),
        read_id=read_uuid,
        augmentation=augmentation,
        max_input=setting.SUMMARY_MAX_INPUT,
    )
    try:
        async with asyncio.timeout(setting.DEADLINE_SECONDS):
            outcome = await reader.read(domain_of(claim.website))
    except TimeoutError:
        await fail(CustomerSearchErrorCode.DEADLINE_EXCEEDED)
        return
    except Exception:
        logger.exception("product_read.failed", extra={"extra_fields": {"read": read_id}})
        await fail(CustomerSearchErrorCode.UNEXPECTED_ERROR)
        raise
    finally:
        if client is not None:
            await client.aclose()

    usage = {"llm_calls": budget.calls}
    if augmentation is not None:
        usage["olostep_calls"] = augmentation.usage.to_dict().get("calls", 0)
    result = {
        "product": outcome.product.model_dump(mode="json") if outcome.product else None,
        "pages": [p.model_dump(mode="json") for p in outcome.pages],
        "notes": outcome.notes,
        "usage": usage,
    }
    async with _sessions() as db:
        written = await read_db.complete_read(db, claim=claim, result=result)
    logger.info(
        "product_read.completed" if written else "product_read.stale_result_discarded",
        extra={"extra_fields": {"read": read_id, "pages": len(outcome.pages)}},
    )


async def recover_product_reads(ctx: dict[str, Any]) -> None:
    async with _sessions() as db:
        abandoned = await read_db.abandon_exhausted(db, max_attempts=PRODUCT_READ_MAX_ATTEMPTS)
        lost = await read_db.fail_lost_dispatches(db, older_than=PENDING_ABANDONED_AFTER)
        stale = await read_db.stale_running(db, max_attempts=PRODUCT_READ_MAX_ATTEMPTS, limit=100)
    for read_id, attempt in stale:
        await ctx["redis"].enqueue_job(
            JOB_NAME, str(read_id), _job_id=product_read_job_id(read_id, attempt)
        )
    report_job(ctx, expired=abandoned, failed=lost, processed=len(stale))
    if abandoned or lost or stale:
        logger.warning(
            "product_read.recovery_sweep",
            extra={
                "extra_fields": {
                    "abandoned": abandoned,
                    "dispatch_lost": lost,
                    "requeued": len(stale),
                }
            },
        )
