# Explore the industry (sourcing side)

One shared package per open industry, rebuilt daily, read by inroad-api
(`GET /v1/industries`, `GET /v1/industries/{slug}`, signals read scope).
No user data: For you, saves, follows and goals live in inroad-api.
Off unless `INDUSTRY_EXPLORE_ENABLED=true`; every job re-checks it.

| Flow step | What happens | Code |
|---|---|---|
| 1 Daily refresh | Cron at 03:15 UTC makes one `industry_refreshes` row per open industry and enqueues it, one every 2 minutes (all within 90 minutes) so user research is not queued behind them; claim + lease + fenced writes like customer search; recovery sweep every 10 min | `jobs/refresh_industries.py`, `db/refresh.py` |
| 2 Collect | Register leads whose hint/tags match the industry's hint words (provenance-only hints ignored), joined by website, live sources beat the company file; portfolios only add sources; home page read once (robots.txt first as RFC 9309 says: a 429, 5xx or failed fetch reads nothing; own host only) when there is no line, and rechecked every 30 days | `steps/collect/` |
| 3 Sort | Model reads 15-20 companies per call; code accepts only a listed industry with a quote found in the text; one label per company shared by every industry, redone only when its text changes | `steps/sort/` |
| 4a Count | Companies, funding rounds (12 months) and hiring posts (90 days) per sub-industry; a source never filled is `null` ("not known yet"), not 0; software roles and role words per company | `steps/count/` |
| 4b Moving | Funding rounds and hiring days for all companies; already collected company news for today's watch list (busiest 30 + 30 in turns); stable keys, date it happened, proof strength | `steps/moving/` |
| 4c People | Founders named on YC pages (checked against the same suppression and erasure ledger as the site read); investors whose own portfolio page lists companies here; founders and leaders from company sites through `people_api` (suppression and opt-outs apply, watch list only, only while people reads are on). Never a contact channel. Communities come from a hand-picked list | `steps/people/`, `core/hand_picked.py` |
| 5 Problems | Only new or changed companies go to the model, with the known problems listed; code checks companies in = companies out; slugs never change; <3 companies = "Other problems"; unclear after one retry = "not known yet"; a fixed "where software people fit" sentence from hiring counts | `steps/problems/` |
| 6 Primer | Numbered sources only; a sentence with no real source, or a number its sources lack, is dropped; rewritten weekly or when shared problems change; a bad one keeps the last good one | `steps/primer/` |
| 7 Publish | Package + totals; the first version of an industry waits for a person; later ones are held only if a total of at least 10 drops below half, and a fall still there on the third refresh in a row publishes by itself; only the newest 5 versions (and the newest held one) keep their package | `steps/publish/`, `scripts/approve_industry_refresh.py` |

Each model step has its own call budget (`core/steps.py:model_steps`), so
sorting can never spend what the primer needs. The industry list (the six
of PDF 10) and its hint words are in `core/industry_list.py`; only climate
tech is open. A company known only from the company file is shown once its
own site was opened. Course links for "Go deeper" and communities are
hand-picked per industry in `core/hand_picked.py` (empty until someone picks
them; an empty list hides that part of the page).

An industry a person asks for (`POST /v1/industries/requests`) is matched
for free first; the model is asked only when a new industry could still be
made (`allow_new` and today's limit, checked again under a lock when the
row is written). A typed place must be a short plain place name and is
given to the sort model as data, never in its instructions. The seed of a
new industry searches through the shared web pool (`app/net/web_access.py`,
so `OLOSTEP_COLLECTION_ENABLED`, daily caps, breakers and one call budget
apply) and marks its industry when it ran, also when it found nothing, so it
is never paid for twice. Its leads (and the company file's) are Explore's
own: register processing, ATS probing and the visa sponsor match skip them
(`EXPLORE_ONLY_SOURCES`).
