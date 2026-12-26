"""Step 3: the model reads what each new or changed company does and gives
its industry, sub-industry, the problem it solves and a quote. Sorted once
for everybody: a label is redone only when the company's text changes.
Each batch is saved as soon as it is checked, so a long first day keeps
its progress if it stops."""

from __future__ import annotations

import asyncio
import logging

from app.core.logging import exception_fields
from app.domain.llm import LLMBudgetExceededError, LLMError
from app.pipelines.industry_explore.core.state import RefreshState
from app.pipelines.industry_explore.db import companies as companies_db
from app.pipelines.industry_explore.db import definitions as definitions_db
from app.pipelines.industry_explore.db.sessions import Sessions
from app.pipelines.industry_explore.schemas.answers import SortAnswer
from app.pipelines.industry_explore.schemas.package import Company, SourceRef
from app.pipelines.industry_explore.shared.model_calls import ModelStep, data_room
from app.pipelines.industry_explore.steps.sort.prompt import (
    choices,
    company_line,
    place_line,
    system_prompt,
)
from app.pipelines.industry_explore.steps.sort.rules import SortInput, labels_from

logger = logging.getLogger(__name__)


def batches(items: list[SortInput], *, size: int, room: int) -> list[list[SortInput]]:
    """At most `size` companies, and never more bytes than `room`."""
    out: list[list[SortInput]] = []
    current: list[SortInput] = []
    used = 0
    for item in items:
        line = len(company_line(item.number, item.name, item.domain, item.text).encode())
        if current and (len(current) >= size or used + line > room):
            out.append(current)
            current, used = [], 0
        current.append(item)
        used += line
    if current:
        out.append(current)
    return out


class SortStage:
    name = "sort"
    required = True

    def __init__(self, sessions: Sessions, model: ModelStep) -> None:
        self._sessions = sessions
        self._model = model

    async def run(self, state: RefreshState) -> None:
        await self._label_new(state)
        await self._load_accepted(state)

    async def _label_new(self, state: RefreshState) -> None:
        async with self._sessions() as db:
            rows = await companies_db.stored(db, domains=state.candidates)
            known = await companies_db.labels(
                db, domains=state.candidates, scope=state.industry.label_scope
            )
        todo: list[SortInput] = []
        for domain in state.candidates:
            row = rows.get(domain)
            if row is None or not row.description or row.site_status == "unreadable":
                if row is not None and not row.description:
                    state.removed["no_description"] += 1
                continue
            label = known.get(domain)
            if label is not None and label.content_hash == row.content_hash:
                continue
            todo.append(
                SortInput(
                    len(todo) + 1, domain, row.name, row.description,
                    row.description_url, row.content_hash,
                )
            )  # fmt: skip
        state.usage["sort_todo"] = len(todo)
        if not todo:
            return
        if not self._model.available:
            state.notes.append(f"No model is set up, so {len(todo)} companies wait to be sorted.")
            return
        async with self._sessions() as db:
            core = await definitions_db.core_industries(db)
        industries = choices(state.industry, core)
        prompt = system_prompt(industries)
        room = min(
            state.policy.sort_max_input_bytes,
            data_room(prompt, SortAnswer, max_input=self._model.max_input_bytes),
        ) - len(place_line(state.industry).encode())
        totals = {"accepted": 0, "none": 0, "rejected": 0}
        groups = batches(todo, size=state.policy.sort_batch_size, room=room)
        gate = asyncio.Semaphore(state.policy.sort_concurrency)
        spent = asyncio.Event()

        async def one(group: list[SortInput]) -> None:
            async with gate:
                if spent.is_set():
                    state.removed["sort_waiting"] += len(group)
                    return
                source = place_line(state.industry) + "\n".join(
                    company_line(i.number, i.name, i.domain, i.text) for i in group
                )
                try:
                    answer = await self._model.ask(
                        system_prompt=prompt, source_data=source, schema=SortAnswer
                    )
                except LLMBudgetExceededError:
                    spent.set()
                    state.removed["sort_waiting"] += len(group)
                    return
                except LLMError as exc:
                    logger.warning(
                        "industry_refresh.sort_call_failed",
                        extra={
                            "extra_fields": {
                                "industry": state.industry.slug,
                                **exception_fields(exc),
                            }
                        },
                    )
                    state.removed["sort_call_failed"] += len(group)
                    return
                labels, counts = labels_from(
                    answer,
                    {i.number: i for i in group},
                    policy=state.policy,
                    model=self._model.model,
                    allowed={i.slug: i for i in industries},
                    scope=state.industry.label_scope,
                )
                async with self._sessions() as db:
                    await companies_db.save_labels(db, rows=labels)
                for key, value in counts.items():
                    totals[key] += value

        await asyncio.gather(*(one(group) for group in groups))
        if spent.is_set():
            state.notes.append(
                f"The day's sort calls are spent; {state.removed['sort_waiting']} companies wait."
            )
        state.usage.update({f"sort_{key}": value for key, value in totals.items()})

    async def _load_accepted(self, state: RefreshState) -> None:
        async with self._sessions() as db:
            pairs = await companies_db.accepted(db, industry_slug=state.industry.slug)
        state.companies = [
            Company(
                domain=company.domain,
                name=company.name,
                sub_industry=label.sub_industry,
                problem=label.problem,
                one_line=label.one_line,
                quote=label.quote or "",
                quote_url=label.quote_url,
                sources=[SourceRef.model_validate(s) for s in company.sources],
            )
            for label, company in pairs
        ]
