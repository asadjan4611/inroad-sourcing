"""Explore's pure rules: no database, no network, no model."""

from __future__ import annotations

from datetime import date

import pytest

from app.pipelines.industry_explore.core import industry_list
from app.pipelines.industry_explore.core.policy import IndustryRefreshPolicy
from app.pipelines.industry_explore.db.companies import LeadRow
from app.pipelines.industry_explore.schemas.answers import (
    ApproachGroup,
    PrimerAnswer,
    PrimerSectionAnswer,
    PrimerSentenceAnswer,
    ProblemGroup,
    ProblemsAnswer,
    SortAnswer,
    SortLabel,
)
from app.pipelines.industry_explore.schemas.package import Company
from app.pipelines.industry_explore.shared.text import quote_found, unique_slug
from app.pipelines.industry_explore.steps.collect.homepage import describe
from app.pipelines.industry_explore.steps.collect.rules import COMPANY_FILE, merge
from app.pipelines.industry_explore.steps.count.rules import is_software_role
from app.pipelines.industry_explore.steps.moving.rules import watch_list
from app.pipelines.industry_explore.steps.primer.rules import Source, check
from app.pipelines.industry_explore.steps.problems.rules import UNKNOWN_SLUG, Registry, build
from app.pipelines.industry_explore.steps.publish.rules import FIRST_VERSION, decide
from app.pipelines.industry_explore.steps.sort.rules import SortInput, cut, labels_from
from tests.industry_explore import core_seed

CLIMATE = core_seed.BY_SLUG["climate-tech"]
POLICY = IndustryRefreshPolicy()


def lead(domain="volt.io", source="yc_directory", hint="Climate", tags=None, text="Grid batteries"):
    return LeadRow(
        source=source,
        external_id=domain + source,
        name=domain.split(".")[0].title(),
        domain=domain,
        hint=hint,
        tags=tags,
        description=text,
        url=f"https://{source}.example/{domain}",
    )


def company(domain, problem="Storing energy costs too much", roles=0):
    return Company(
        domain=domain,
        name=domain,
        problem=problem,
        quote="we store energy",
        software_roles_90d=roles,
    )


# --- the industry list -------------------------------------------------------


def test_hint_words_match_whole_words():
    assert industry_list.hint_matches(CLIMATE, "Solar panels for farms")
    assert not industry_list.hint_matches(CLIMATE, "Carbonated drinks")
    # Software words are not climate: "environment" alone is a dev setup.
    assert not industry_list.hint_matches(CLIMATE, "Desktop Environment")
    assert industry_list.hint_matches(CLIMATE, "Environmental & Facilities Services")


# --- step 2: one company per website -----------------------------------------


def test_repeats_join_by_website_and_a_live_source_beats_the_company_file():
    drafts = merge(
        CLIMATE,
        [
            lead("www.Volt.io", source=COMPANY_FILE, text="Old file line"),
            lead("volt.io", source="yc_directory", text="Batteries for the grid"),
        ],
        {"volt.io": ["lowercarbon"]},
    )
    assert list(drafts) == ["volt.io"]
    draft = drafts["volt.io"]
    assert draft.description == "Batteries for the grid"
    assert draft.description_source == "yc_directory"
    assert {s["source"] for s in draft.sources} == {
        COMPANY_FILE,
        "yc_directory",
        "portfolio:lowercarbon",
    }


def test_a_hint_that_only_names_the_source_is_not_a_reason():
    rows = [lead(hint="Horizon Europe climate call", tags=None)]
    assert merge(CLIMATE, rows, {}) == {}
    rows = [lead(hint="Horizon Europe climate call", tags='["Climate"]')]
    assert list(merge(CLIMATE, rows, {})) == ["volt.io"]


def test_a_portfolio_alone_never_makes_a_company():
    assert merge(CLIMATE, [], {"volt.io": ["lowercarbon"]}) == {}


def test_the_home_page_line_is_its_own_words():
    html = """<html><head><meta name="description" content="Volt builds grid batteries.">
    <script>var x = 'ignore me';</script></head><body><nav>Menu Menu Menu Menu Menu</nav>
    <h1>Storage for every solar farm in Europe</h1><p>short</p></body></html>"""
    text = describe(html, 600)
    assert text == "Volt builds grid batteries. Storage for every solar farm in Europe"
    assert describe("<p>Hi</p>", 600) is None


# --- step 3: the sort answer, checked ----------------------------------------


def sort_batch():
    return {
        1: SortInput(1, "volt.io", "Volt", "Volt builds batteries for solar farms.", "u1", "h1"),
        2: SortInput(2, "fizz.io", "Fizz", "Fizz makes energy drinks.", "u2", "h2"),
        3: SortInput(3, "made.io", "Made", "Made sells cloud storage.", "u3", "h3"),
        4: SortInput(4, "skip.io", "Skip", "Skipped by the model.", "u4", "h4"),
    }


def test_sort_accepts_only_a_listed_industry_with_a_quote_found_in_the_text():
    answer = SortAnswer(
        labels=[
            SortLabel(
                number=1,
                industry="climate-tech",
                sub_industry="energy-storage",
                problem="Storing solar power",
                quote="builds batteries for solar farms",
            ),
            SortLabel(number=2, industry=None),
            SortLabel(number=3, industry="climate-tech", quote="stores carbon underground"),
            SortLabel(number=1, industry=None),  # a repeat is ignored
            SortLabel(number=99, industry="climate-tech", quote="anything at all"),
        ]
    )
    rows, counts = labels_from(
        answer, sort_batch(), policy=POLICY, model="m", allowed=core_seed.BY_SLUG
    )
    by_domain = {row["domain"]: row for row in rows}
    assert counts == {"accepted": 1, "none": 1, "rejected": 1}
    assert by_domain["volt.io"]["verdict"] == "accepted"
    assert by_domain["volt.io"]["sub_industry"] == "energy-storage"
    assert by_domain["fizz.io"]["verdict"] == "none"
    assert by_domain["made.io"]["verdict"] == "rejected"
    assert by_domain["made.io"]["industry_slug"] is None
    assert "skip.io" not in by_domain  # asked again another day


def test_an_unknown_industry_or_sub_industry_is_not_trusted():
    answer = SortAnswer(
        labels=[
            SortLabel(number=1, industry="space", quote="builds batteries for solar farms"),
            SortLabel(
                number=2, industry="climate-tech", sub_industry="moon", quote="makes energy drinks"
            ),
        ]
    )
    rows, _ = labels_from(answer, sort_batch(), policy=POLICY, model="m", allowed=core_seed.BY_SLUG)
    assert rows[0]["verdict"] == "rejected"
    assert rows[1]["verdict"] == "accepted" and rows[1]["sub_industry"] is None


def test_a_cut_quote_is_still_the_same_words():
    quote = "builds batteries for solar farms and wind parks"
    assert cut(quote, 20) == "builds batteries"
    assert quote_found(cut(quote, 20), quote)


# --- step 4: rules -----------------------------------------------------------


@pytest.mark.parametrize(
    ("title", "software"),
    [
        ("Senior Backend Engineer", True),
        ("Data Engineer", True),
        ("Software Sales Executive", False),
        ("Electrician", False),
    ],
)
def test_software_roles(title, software):
    assert is_software_role(title) is software


def test_the_watch_list_takes_the_busiest_then_others_in_turns():
    companies = [company(f"c{i}.io") for i in range(10)]
    companies[7].funding_rounds_12m = 2
    first = watch_list(companies, run_date=date(2026, 12, 1), active=3, rotation=3)
    second = watch_list(companies, run_date=date(2026, 12, 2), active=3, rotation=3)
    assert first[0] == "c7.io" and second[0] == "c7.io"
    assert len(first) == 4 and len(set(first)) == 4
    assert first[1:] != second[1:]


# --- step 5: problems ---------------------------------------------------------


def test_every_company_gets_exactly_one_problem_and_small_ones_are_other():
    companies = [company(f"c{i}.io") for i in range(5)]
    registry = Registry([])
    numbered = {i + 1: c.domain for i, c in enumerate(companies)}
    answer = ProblemsAnswer(
        problems=[
            ProblemGroup(
                title="Storing energy is expensive",
                summary="s",
                approaches=[
                    ApproachGroup(name="Cheaper batteries", numbers=[1, 2]),
                    ApproachGroup(name="Thermal storage", numbers=[3, 1]),
                ],
            ),
            ProblemGroup(
                title="Grids are hard to plan",
                summary="s",
                approaches=[ApproachGroup(name="Planning software", numbers=[4])],
            ),
        ],
        unclear=[],
    )
    missing = registry.apply(answer, numbered)
    assert [numbered[n] for n in missing] == ["c4.io"]
    registry.unknown(["c4.io"])
    problems = build(registry, companies, shared_min=3)
    kinds = {p.slug: p.kind for p in problems}
    assert kinds == {
        "storing-energy-is-expensive": "shared",
        "grids-are-hard-to-plan": "other",
        UNKNOWN_SLUG: "unknown",
    }
    assert [p.kind for p in problems] == ["shared", "other", "unknown"]
    assert sum(len(p.domains) for p in problems) == 5


def test_a_known_problem_keeps_its_slug_the_next_day():
    companies = [company(f"c{i}.io") for i in range(3)]
    registry = Registry([])
    numbered = {i + 1: c.domain for i, c in enumerate(companies)}
    registry.apply(
        ProblemsAnswer(
            problems=[
                ProblemGroup(
                    title="Storing energy is expensive",
                    summary="s",
                    approaches=[ApproachGroup(name="Batteries", numbers=[1, 2, 3])],
                )
            ]
        ),
        numbered,
    )
    yesterday = build(registry, companies, shared_min=3)
    renamed = Registry(yesterday)
    new = company("new.io")
    renamed.apply(
        ProblemsAnswer(
            problems=[
                ProblemGroup(
                    existing_slug="storing-energy-is-expensive",
                    title="Energy storage costs",
                    summary="other words",
                    approaches=[ApproachGroup(name="batteries", numbers=[1])],
                )
            ]
        ),
        {1: new.domain},
    )
    today = build(renamed, [*companies, new], shared_min=3)
    assert [p.slug for p in today] == ["storing-energy-is-expensive"]
    assert today[0].title == "Storing energy is expensive"
    assert [a.slug for a in today[0].approaches] == ["batteries"]
    assert len(today[0].domains) == 4


def test_where_software_people_fit_is_a_fixed_sentence_from_counts():
    from app.pipelines.industry_explore.steps.problems.rules import software_fit

    a, b, c = company("a.io", roles=1), company("b.io", roles=6), company("c.io", roles=2)
    a.name, b.name, c.name = "Alpha", "Beta", "Gamma"
    assert software_fit([a, b, c]) == (
        "Beta, Gamma and others posted 9 software roles in the last 90 days."
    )
    assert software_fit([a]) == "Alpha posted 1 software role in the last 90 days."
    assert software_fit([company("d.io")]) is None


def test_role_cards_are_the_postings_newest_first_one_per_title():
    from datetime import date

    from app.pipelines.industry_explore.schemas.package import SoftwareRole
    from app.pipelines.industry_explore.steps.problems.rules import software_fit, software_roles

    def role(title: str, day: int) -> SoftwareRole:
        return SoftwareRole(
            title=title,
            company_name="Alpha",
            domain="a.io",
            url=f"https://jobs.example/{title}",
            seen_on=date(2026, 12, day),
        )

    a = company("a.io", roles=3)
    a.name = "Alpha"
    a.software_posts = [role("Data Engineer", 1), role("ML Engineer", 5), role("Data Engineer", 3)]
    assert software_fit([a]) == "Alpha posted 3 software roles in the last 90 days."
    assert [(r.title, r.seen_on.day) for r in software_roles([a])] == [
        ("ML Engineer", 5),
        ("Data Engineer", 3),
    ]
    assert "software_posts" not in a.model_dump()


def test_a_company_without_a_place_fails_the_check():
    with pytest.raises(ValueError):
        build(Registry([]), [company("c.io")], shared_min=3)


def test_unique_slug_never_repeats():
    assert unique_slug("Grid software", {"grid-software"}) != "grid-software"


# --- step 6: primer ----------------------------------------------------------


def test_primer_sentences_need_real_sources_and_their_numbers():
    sources = [
        Source(1, "Inroad counts", "Inroad knows 120 companies in Climate tech.", None, None),
        Source(2, "Volt", "Volt builds grid batteries.", "https://volt.io", None),
    ]
    answer = PrimerAnswer(
        sections=[
            PrimerSectionAnswer(
                heading="Why it matters",
                sentences=[
                    PrimerSentenceAnswer(text="We know 120 companies.", sources=[1]),
                    PrimerSentenceAnswer(text="There are 500 companies.", sources=[1]),
                    PrimerSentenceAnswer(text="Volt builds batteries.", sources=[2, 9]),
                    PrimerSentenceAnswer(text="Nobody said this.", sources=[]),
                ],
            ),
            PrimerSectionAnswer(
                heading="Empty", sentences=[PrimerSentenceAnswer(text="x", sources=[7])]
            ),
        ]
    )
    sections, used = check(answer, sources)
    assert [s.heading for s in sections] == ["Why it matters"]
    assert [s.text for s in sections[0].sentences] == ["We know 120 companies."]
    assert used == {1}


# --- step 7: publish ---------------------------------------------------------


def test_the_first_version_waits_for_a_person():
    assert decide({"companies": 10}, None, hold_below_share=0.5) == (False, FIRST_VERSION)


def test_a_total_below_half_is_held_and_a_normal_day_publishes():
    before = {"companies": 100, "funding_rounds_12m": 0, "problems": 8}
    assert decide({"companies": 90, "funding_rounds_12m": 0, "problems": 8}, before,
                  hold_below_share=0.5) == (True, None)  # fmt: skip
    publish, reason = decide(
        {"companies": 40, "funding_rounds_12m": 0, "problems": 8}, before, hold_below_share=0.5
    )
    assert not publish and reason == "companies_dropped:100->40"


def test_a_stored_refresh_totals_with_run_details_still_compare():
    previous = {
        "companies": 10,
        "problems": 4,
        "candidates": 44,
        "usage": {"sort_llm_calls": 3},
        "timings": [],
    }
    assert decide({"companies": 11, "problems": 4}, previous, hold_below_share=0.5) == (True, None)
    assert decide({"companies": 2, "problems": 4}, previous, hold_below_share=0.5) == (
        False,
        "companies_dropped:10->2",
    )


def test_a_fall_in_a_small_total_never_holds():
    before = {"companies": 100, "funding_rounds_12m": 1, "problems": 8}
    now = {"companies": 100, "funding_rounds_12m": 0, "problems": 8}
    assert decide(now, before, hold_below_share=0.5, hold_min_total=10) == (True, None)
    assert decide(now, before, hold_below_share=0.5, hold_min_total=1) == (
        False,
        "funding_rounds_12m_dropped:1->0",
    )
    big = {"companies": 100, "funding_rounds_12m": 0, "problems": 8}
    assert decide({**big, "companies": 9}, big, hold_below_share=0.5, hold_min_total=10) == (
        False,
        "companies_dropped:100->9",
    )


def test_a_fall_that_lasts_publishes_by_itself():
    before = {"companies": 100}
    kw = {"hold_below_share": 0.5, "release_after_runs": 3}
    assert decide({"companies": 40}, before, held_runs=0, **kw)[0] is False
    assert decide({"companies": 40}, before, held_runs=1, **kw)[0] is False
    assert decide({"companies": 40}, before, held_runs=2, **kw) == (True, None)
    # Without the release rule a hold waits for a person.
    assert decide({"companies": 40}, before, held_runs=9, hold_below_share=0.5)[0] is False


def test_the_policy_turns_both_rules_on():
    from app.pipelines.industry_explore.core.policy import DEFAULT_POLICY

    assert DEFAULT_POLICY.hold_min_total > 1 and DEFAULT_POLICY.hold_release_after_runs > 1


def test_the_daily_start_is_spread_out():
    from datetime import timedelta

    from app.pipelines.industry_explore.jobs.refresh_industries import (
        START_SPREAD,
        start_delays,
    )

    assert start_delays(0) == [] and start_delays(1) == [timedelta(0)]
    assert start_delays(3) == [timedelta(0), timedelta(minutes=2), timedelta(minutes=4)]
    many = start_delays(500)
    assert many[0] == timedelta(0) and many[-1] <= START_SPREAD
    assert all(b > a for a, b in zip(many, many[1:], strict=False))


def test_people_with_research_titles_are_researchers_founders_stay_founders():
    from app.pipelines.industry_explore.steps.people.rules import pick
    from app.schemas.company_people import Affiliation, PersonView, Role

    def person(*roles: tuple[str, str, str]) -> PersonView:
        return PersonView.model_construct(
            display_name="A",
            affiliations=[
                Affiliation.model_construct(
                    kind="staff",
                    roles=[
                        Role.model_construct(title=t, seniority=s, function=f, evidence=[])
                        for t, s, f in roles
                    ],
                )
            ],
        )

    assert pick(person(("Chief Scientist", "c_level", "unknown"))) == (
        "researcher",
        "Chief Scientist",
        None,
    )
    assert pick(person(("Vice President, Global Hardware R&D", "vp", "engineering")))[0] == (
        "researcher"
    )
    assert pick(person(("Co-Founder & Chief Scientist", "founder", "executive")))[0] == "founder"
    assert pick(person(("Chief Marketing Officer", "c_level", "marketing"))) is None
    assert pick(person(("VP Engineering", "vp", "engineering")))[0] == "leader"
