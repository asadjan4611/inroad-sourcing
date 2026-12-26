"""The default order of the stages, as in the flow: collect (2), sort (3),
count (4a), moving (4b), people (4c), problems (5), primer (6), publish (7)."""

from __future__ import annotations

from app.pipelines.industry_explore.core.policy import IndustryRefreshPolicy
from app.pipelines.industry_explore.core.stage import Stage
from app.pipelines.industry_explore.db.sessions import Sessions
from app.pipelines.industry_explore.shared.model_calls import ModelStep
from app.pipelines.industry_explore.steps.collect.stage import CollectStage, SiteReader
from app.pipelines.industry_explore.steps.count.stage import CountStage
from app.pipelines.industry_explore.steps.moving.stage import MovingStage
from app.pipelines.industry_explore.steps.people.stage import PeopleStage
from app.pipelines.industry_explore.steps.primer.stage import PrimerStage
from app.pipelines.industry_explore.steps.problems.stage import ProblemsStage
from app.pipelines.industry_explore.steps.publish.stage import PublishStage
from app.pipelines.industry_explore.steps.sort.stage import SortStage


def model_steps(policy: IndustryRefreshPolicy) -> tuple[ModelStep, ModelStep, ModelStep]:
    """One budget per model step, so one step can never spend another's calls."""
    sort = ModelStep(
        "sort",
        max_calls=policy.max_sort_calls,
        max_input_bytes=policy.sort_max_input_bytes,
        max_output_tokens=policy.sort_max_output_tokens,
        rate_limit_wait=policy.rate_limit_wait_seconds,
    )
    problems = ModelStep(
        "problems",
        max_calls=policy.max_problem_calls,
        max_input_bytes=policy.problems_max_input_bytes,
        max_output_tokens=policy.problems_max_output_tokens,
        rate_limit_wait=policy.rate_limit_wait_seconds,
    )
    primer = ModelStep(
        "primer",
        max_calls=1,
        max_input_bytes=policy.primer_max_input_bytes,
        max_output_tokens=policy.primer_max_output_tokens,
        rate_limit_wait=policy.rate_limit_wait_seconds,
    )
    return sort, problems, primer


def default_stages(
    *,
    sessions: Sessions,
    sites: SiteReader | None,
    sort: ModelStep,
    problems: ModelStep,
    primer: ModelStep,
    previous_totals: dict[str, int] | None,
    held_runs: int = 0,
) -> list[Stage]:
    return [
        CollectStage(sessions, sites),
        SortStage(sessions, sort),
        CountStage(sessions),
        MovingStage(sessions),
        PeopleStage(sessions),
        ProblemsStage(problems),
        PrimerStage(primer),
        PublishStage(previous_totals, held_runs),
    ]
