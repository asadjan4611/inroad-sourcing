"""What code checks before an industry a person asked for is stored. Pure.
The model only proposes; anything that fails a check is not an industry."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from app.pipelines.industry_explore.core.industry_list import PROVENANCE_HINTS, Industry
from app.pipelines.industry_explore.schemas.answers import DefineAnswer

MIN_ASKED = 2
MAX_ASKED = 80
MAX_NAME = 40
MAX_BLURB = 160
MIN_SUBS, MAX_SUBS = 3, 8
MIN_HINTS, MAX_HINTS = 5, 40
MAX_HINT = 40
SLUG = re.compile(r"^[a-z0-9][a-z0-9-]{1,59}$")
HINT = re.compile(r"^[a-z0-9][a-z0-9 &+./-]*[a-z0-9]$")
# Words that match nearly every company: alone they would pick everyone.
TOO_BROAD = frozenset(
    {"software", "platform", "saas", "b2b", "b2c", "ai", "tech", "technology", "app", "apps",
     "startup", "company", "services", "solutions", "consumer", "enterprise", "data", "online"}
)  # fmt: skip


def asked_key(words: str) -> str | None:
    """The typed words as one key: lowercase, single spaces. None when they
    cannot be an industry name at all."""
    key = " ".join(words.lower().split())
    if not (MIN_ASKED <= len(key) <= MAX_ASKED) or not re.search(r"[a-z]", key):
        return None
    return key


# A place name: letters, single spaces and the punctuation real names use
# ("Côte d'Ivoire", "St. Lucia", "Guinea-Bissau"), at most a few words.
_PLACE = re.compile(r"^[^\W\d_]+(?:(?:[.,'-] ?| )[^\W\d_]+)*\.?$")
MIN_PLACE, MAX_PLACE = 2, 40
MAX_PLACE_WORDS = 5
# Words no country or region has but instructions to a model do: a typed
# place becomes a public industry name and is shown to the sort model.
_NOT_A_PLACE = frozenset(
    {"ignore", "instruction", "instructions", "prompt", "system", "assistant", "user",
     "model", "answer", "respond", "reply", "output", "previous", "above", "below",
     "disregard", "forget", "pretend", "role", "you", "your", "must", "should", "please",
     "always", "never", "rule", "rules", "json", "null", "industry", "slug", "quote"}
)  # fmt: skip
_ANYWHERE = ("anywhere", "worldwide", "global", "any")


def clean_location(text: str | None) -> str | None:
    """A country or region as typed, capitalised; None when it is empty,
    "anywhere", or cannot be a place name. Strict: a place becomes part of a
    public industry's name, so anything but a short plain name is dropped."""
    place = " ".join((text or "").split())
    if not place or place.lower() in _ANYWHERE:
        return None
    if not MIN_PLACE <= len(place) <= MAX_PLACE or not _PLACE.match(place):
        return None
    words = place.split(" ")
    if len(words) > MAX_PLACE_WORDS:
        return None
    if {w.strip(".,'-").casefold() for w in words} & _NOT_A_PLACE:
        return None
    return " ".join(w[:1].upper() + w[1:] for w in words)


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60].strip("-")


# Words that never tell two industries apart ("climate tech companies").
_FILLER = frozenset({"and", "the", "for", "in", "of", "industry", "industries", "companies",
                     "company", "sector", "market"})  # fmt: skip


def _words(text: str) -> list[str]:
    return [w for w in re.split(r"[^a-z0-9]+", text.lower()) if len(w) >= 2 and w not in _FILLER]


def _same_word(a: str, b: str) -> bool:
    """Equal, or one starts the other when it has 4+ letters ("infra",
    "designing"). Two-letter words like "ai" must be equal."""
    return a == b or (len(a) >= 4 and b.startswith(a)) or (len(b) >= 4 and a.startswith(b))


def _covers(these: list[str], those: list[str]) -> bool:
    return all(any(_same_word(a, b) for b in those) for a in these)


def exact_match(key: str, known: Sequence[Industry]) -> Industry | None:
    """The industry whose name, or one half of an "X and Y" name, has the
    same words as the typed ones, both ways: "AI infra" is AI infrastructure,
    "AI" alone is not."""
    asked = _words(key)
    if not asked:
        return None

    def same(industry: Industry) -> bool:
        if _covers(asked, _words(f"{industry.name} {industry.slug}")) and _covers(
            _words(industry.name), asked
        ):
            return True
        # One half of "Rubber and plastics" is that industry too: "plastics".
        halves = re.split(r"\s+(?:and|&)\s+", industry.name.lower())
        return len(halves) > 1 and any(
            _covers(asked, _words(h)) and _covers(_words(h), asked) for h in halves
        )

    matched = [i for i in known if same(i)]
    return min(matched, key=lambda i: len(_words(f"{i.name} {i.slug}")), default=None)


def close_matches(key: str, known: Sequence[Industry]) -> list[Industry]:
    """Industries sharing at least one word with the typed ones. Never an
    answer by itself: the model decides between them or calls it new."""
    asked = _words(key)
    return [
        i
        for i in known
        if any(_same_word(a, o) for a in asked for o in _words(f"{i.name} {i.slug}"))
    ]


@dataclass(frozen=True)
class Defined:
    """One of: an industry we already have (`same_as`), a new definition
    (`values`, ready to store), or neither (`reason`)."""

    same_as: str | None = None
    values: dict[str, Any] | None = None
    reason: str | None = None


def definition_from(
    answer: DefineAnswer, *, asked: str, known: Sequence[Industry], model: str | None
) -> Defined:
    by_slug = {i.slug: i for i in known}
    if answer.same_as and answer.same_as in by_slug:
        return Defined(same_as=answer.same_as)
    if not answer.is_industry:
        return Defined(reason="not_an_industry")
    name = " ".join((answer.name or "").split())
    blurb = " ".join((answer.blurb or "").split())
    slug = slugify(name)
    if not name or len(name) > MAX_NAME or not blurb or len(blurb) > MAX_BLURB:
        return Defined(reason="bad_definition")
    if not SLUG.match(slug):
        return Defined(reason="bad_definition")
    if slug in by_slug:
        return Defined(same_as=slug)
    subs: list[dict[str, str]] = []
    for sub in answer.sub_industries:
        sub_slug = slugify(sub.slug or sub.name)
        sub_name = " ".join(sub.name.split())
        fits = SLUG.match(sub_slug) and sub_name and len(sub_name) <= MAX_NAME
        if fits and sub_slug not in {s["slug"] for s in subs}:
            subs.append({"slug": sub_slug, "name": sub_name})
    hints: list[str] = []
    for word in answer.hint_words:
        hint = " ".join(word.lower().split())
        if (
            len(hint) <= MAX_HINT
            and HINT.match(hint)
            and hint not in TOO_BROAD
            and not PROVENANCE_HINTS.search(hint)
            and hint not in hints
        ):
            hints.append(hint)
    name_hint = name.lower()
    if HINT.match(name_hint) and name_hint not in hints and name_hint not in TOO_BROAD:
        hints.insert(0, name_hint)
    if len(subs) < MIN_SUBS or len(hints) < MIN_HINTS:
        return Defined(reason="bad_definition")
    return Defined(
        values={
            "slug": slug,
            "name": name,
            "blurb": blurb,
            "sub_industries": subs[:MAX_SUBS],
            "hint_words": hints[:MAX_HINTS],
            "asked_as": asked,
            "model": model,
        }
    )
