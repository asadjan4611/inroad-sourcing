"""Business logic behind /v1/company-people. The HTTP layer
(app/api/company_people.py) authenticates, checks flags and quota, then
calls these; nothing here runs for an unauthenticated request.

Run status: the caller's own runs only (another service's run is 404),
and no personal data - the run row holds none.

Reads, by domain only, serve **only what is current now**:
- suppression first, fail closed: the keyring must parse and cover every
  key version in the ledger, or the read is 503; a suppressed domain is
  409; every person is HMAC-checked against person, any-domain, email and
  profile suppressions under every retained key version and dropped whole
  on any match, and every company channel likewise;
- then listing status and currency (people_listing / people_currency):
  only listed people, current affiliations, current (not superseded)
  roles and current channels are returned. Stale, superseded and
  no-longer-listed observations are not served;
- every query is cut off at the currency window, never longer than
  retention, so a purgeable row is never returned even before the purge
  removes it.

Channels are only what a first-party page published (the schema admits
only page origins) and are always "unverified"."""

from __future__ import annotations

import base64
import binascii
import json
import logging
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.caller_quota import (
    CallerQuota,
    QuotaExceededError,
    QuotaLimit,
    QuotaUnavailableError,
)
from app.core.errors import AppError
from app.core.service_auth import ServiceCaller
from app.core.settings import settings
from app.db import people_reads as reads
from app.db import people_run as run_db
from app.db import people_suppression as ledger
from app.domain.people import ChannelKind, ChannelOrigin, ChannelSubject, ListingStatus
from app.domain.people_currency import (
    DEFAULT_CURRENCY_POLICY,
    CurrencyAssessment,
    RoleDates,
    assess_affiliation,
    assess_channel,
    assess_roles,
)
from app.domain.people_keys import name_key, name_key_form
from app.domain.people_suppression import (
    Keyring,
    SubjectIdentifiers,
    SuppressionKey,
    SuppressionKind,
    SuppressionUnavailableError,
    domain_key,
    lookup_keys,
    matched_kinds,
)
from app.models.people_run import PeopleRun
from app.schemas.company_people import (
    Affiliation,
    Channel,
    CompanyPeopleResponse,
    Coverage,
    Currency,
    Evidence,
    PeopleRunError,
    PeopleRunResult,
    PersonView,
    Role,
)
from app.services.people_config import PeopleFlags, load_keyring
from app.services.people_dispatch import (
    Enqueue,
    caller_request_id,
    dispatch_people_run,
    owns_run,
    people_domain,
)

logger = logging.getLogger(__name__)

MAX_PAGE_SIZE = 50
NOTICE = (
    "Observed on the company's own website at the times shown. Unverified, "
    "and possibly out of date on the day it was observed."
)
_PAGE_ORIGINS = frozenset(origin.value for origin in ChannelOrigin)
_RUN_NOT_FOUND = AppError("people_run_not_found", "People run not found.", status_code=404)
_QUOTA_UNAVAILABLE = AppError(
    "quota_unavailable", "Request quotas cannot be checked right now.", status_code=503
)
_HOUR = timedelta(hours=1)
_MINUTE = timedelta(minutes=1)


# --- access, after authentication ------------------------------------------------------


def require_collection_enabled() -> None:
    """Flags are checked only once a caller has authenticated, and never
    grant anything: they can only refuse."""
    flags = PeopleFlags.from_settings(settings)
    if not flags.collection:
        raise AppError(
            "people_collection_disabled", "People collection is disabled.", status_code=503
        )
    if not flags.first_party:
        raise AppError(
            "no_people_providers_enabled", "No people provider is enabled.", status_code=503
        )


def require_read_enabled() -> None:
    if not PeopleFlags.from_settings(settings).read:
        raise AppError("people_read_disabled", "People reads are disabled.", status_code=503)


class QuotaBucket(StrEnum):
    RUN_CREATE = "run_create"
    RUN_STATUS = "run_status"
    READ = "read"


def quota_limit(bucket: QuotaBucket) -> QuotaLimit:
    if bucket is QuotaBucket.RUN_CREATE:
        return QuotaLimit(bucket.value, settings.people_quota_run_requests_per_hour, _HOUR)
    if bucket is QuotaBucket.RUN_STATUS:
        return QuotaLimit(bucket.value, settings.people_quota_status_requests_per_minute, _MINUTE)
    return QuotaLimit(bucket.value, settings.people_quota_read_requests_per_minute, _MINUTE)


async def enforce_quota(
    quota: CallerQuota | None, bucket: QuotaBucket, caller: ServiceCaller
) -> None:
    """Per authenticated service. No backend, or no answer from it, refuses."""
    if quota is None:
        raise _QUOTA_UNAVAILABLE
    try:
        await quota.consume(quota_limit(bucket), caller.service)
    except QuotaUnavailableError:
        raise _QUOTA_UNAVAILABLE from None
    except QuotaExceededError as exc:
        logger.warning(
            "people.quota.exceeded",
            extra=_fields(service_caller=caller.service, bucket=bucket.value),
        )
        raise AppError(
            "quota_exceeded",
            "Request quota exceeded for this service.",
            status_code=429,
            details={"retry_after_seconds": exc.retry_after_seconds},
        ) from None


# --- runs ----------------------------------------------------------------------------


async def start_people_run(
    db: AsyncSession, *, caller: ServiceCaller, domain: str, request_id: str, enqueue: Enqueue
) -> PeopleRunResult:
    run, _ = await dispatch_people_run(
        db,
        caller=caller,
        domain=domain,
        request_id=request_id,
        enqueue=enqueue,
        max_live_runs=settings.people_max_live_runs,
    )
    return run_result(run)


async def get_people_run(
    db: AsyncSession, *, caller: ServiceCaller, run_id: UUID
) -> PeopleRunResult:
    run = await run_db.get_by_id(db, run_id=run_id)
    if run is None or not owns_run(caller, run):
        raise _RUN_NOT_FOUND
    return run_result(run)


def run_result(run: PeopleRun) -> PeopleRunResult:
    error = (
        PeopleRunError(code=run.error_code, message=run.error_message or "")
        if run.error_code
        else None
    )
    return PeopleRunResult(
        id=run.id,
        request_id=caller_request_id(run),
        domain=run.domain,
        status=run.status,  # type: ignore[arg-type]
        collection_status=run.collection_status,
        attempt=run.attempt,
        created_at=run.created_at,
        started_at=run.started_at,
        completed_at=run.completed_at,
        error=error,
    )


# --- reads ---------------------------------------------------------------------------


async def read_company_people(
    db: AsyncSession,
    *,
    domain: str,
    limit: int,
    cursor: str | None,
    now: datetime | None = None,
) -> CompanyPeopleResponse:
    normalized = people_domain(domain)
    if not 1 <= limit <= MAX_PAGE_SIZE:
        raise AppError("invalid_limit", f"limit must be 1..{MAX_PAGE_SIZE}", status_code=422)
    after = _decode_cursor(cursor) if cursor else None
    now = now or datetime.now(UTC)
    policy = DEFAULT_CURRENCY_POLICY

    try:
        keyring = load_keyring(settings)
        keyring.require_versions(await ledger.versions_in_use(db))
    except SuppressionUnavailableError as exc:
        logger.error("people.read.suppression_unavailable", extra=_fields(code=exc.code.value))
        raise AppError(
            "suppression_unavailable", "People data is unavailable right now.", status_code=503
        ) from None
    if await ledger.domain_suppressed(db, normalized):
        raise AppError(
            "domain_suppressed", "This company has opted out of collection.", status_code=409
        )

    # Retention bounds everything loaded; currency windows (never longer)
    # bound what is served.
    retained_since = now - policy.retention.observation_retention
    rows = await reads.persons_page(
        db,
        domain=normalized,
        observed_since=now - policy.affiliation_window,
        after=after,
        limit=limit,
    )
    page, more = rows[:limit], len(rows) > limit
    person_ids = [row.id for row in page]
    statuses = await reads.listing_statuses(
        db, domain=normalized, name_keys=[row.name_key for row in page]
    )
    affiliations = await reads.affiliations(
        db, person_ids=person_ids, observed_since=now - policy.affiliation_window
    )
    roles = await reads.roles(
        db,
        affiliation_ids=[row.id for row in affiliations],
        observed_since=now - policy.role_window,
    )
    # Loaded for the whole retention window, so a suppression keyed by an
    # address that is no longer current still removes its person.
    channels = await reads.person_channels(db, person_ids=person_ids, observed_since=retained_since)
    company = (
        await reads.company_channels(db, domain=normalized, observed_since=retained_since)
        if after is None
        else []
    )

    suppressed_people, suppressed_company = await _suppressed(
        db, normalized, page, channels, company, keyring
    )

    served: list[_Assembled] = []
    for person in page:
        listing = statuses.get(person.name_key, ListingStatus.UNKNOWN)
        if person.id in suppressed_people or listing is not ListingStatus.LISTED:
            continue
        assembled = _assemble(person, listing, affiliations, roles, channels, now)
        if assembled.affiliations:
            served.append(assembled)
    current_company = [
        channel
        for channel in company
        if channel.id not in suppressed_company
        and _channel_servable(channel)
        and assess_channel(
            subject=ChannelSubject.COMPANY, last_observed_at=channel.last_observed_at, now=now
        ).is_current
    ]

    evidence = await _evidence(db, served, current_company, retained_since)
    people = [_person_view(item, evidence) for item in served]
    logger.info(
        "people.read.served",
        extra=_fields(
            people=len(people),
            company_channels=len(current_company),
            suppressed=len(suppressed_people) + len(suppressed_company),
            not_current=len(page) - len(suppressed_people) - len(people),
        ),
    )
    return CompanyPeopleResponse(
        domain=normalized,
        generated_at=now,
        notice=NOTICE,
        coverage=[
            Coverage.model_validate(row, from_attributes=True)
            for row in await reads.coverage(db, domain=normalized)
        ],
        people=people,
        company_channels=[
            _channel_view(channel, evidence, policy.channel_window.days)
            for channel in current_company
        ],
        limit=limit,
        next_cursor=_encode_cursor(page[-1].first_observed_at, page[-1].id) if more else None,
    )


async def unsuppressed_names(
    db: AsyncSession, named: list[tuple[str, str]]
) -> set[tuple[str, str]]:
    """The (domain, display name) pairs from another public source (a YC
    page) that no suppression matches: the same ledger the site read checks,
    so an opted-out domain, an erased person (person or any-domain key) is
    never published. Fails closed: with the keyring unusable, none pass."""
    if not named:
        return set()
    try:
        keyring = load_keyring(settings)
        keyring.require_versions(await ledger.versions_in_use(db))
    except SuppressionUnavailableError as exc:
        logger.error("people.names.suppression_unavailable", extra=_fields(code=exc.code.value))
        return set()
    subjects: dict[tuple[str, str], SubjectIdentifiers] = {}
    for domain, name in named:
        try:
            normalized = people_domain(domain)
            subjects[(domain, name)] = SubjectIdentifiers(
                domain=normalized, name_key=name_key(name), name_key_form=name_key_form(name)
            )
        except (AppError, ValueError):
            continue  # no usable key: not published
    keys: list[SuppressionKey] = []
    for subject in subjects.values():
        keys.append(domain_key(subject.domain))
        for kind, fields in subject.hmac_subjects():
            keys.extend(lookup_keys(kind, fields, keyring))
    present = await ledger.load_matches(db, keys)
    return {
        pair for pair, subject in subjects.items() if not matched_kinds(subject, present, keyring)
    }


async def _suppressed(
    db: AsyncSession,
    domain: str,
    people: list[reads.PersonRow],
    channels: list[reads.ChannelRow],
    company: list[reads.ChannelRow],
    keyring: Keyring,
) -> tuple[set[UUID], set[UUID]]:
    """Ids of people and company channels any suppression matches."""
    subjects: dict[UUID, SubjectIdentifiers] = {}
    for person in people:
        own = [c for c in channels if c.person_id == person.id]
        subjects[person.id] = SubjectIdentifiers(
            domain=domain,
            name_key=person.name_key,
            name_key_form=name_key_form(person.display_name),
            email_value_keys=tuple(c.value_key for c in own if c.kind == ChannelKind.EMAIL),
            profile_value_keys=tuple(
                c.value_key for c in own if c.kind == ChannelKind.PROFILE_LINK
            ),
        )
    company_keys = {
        channel.id: lookup_keys(_channel_kind(channel), (channel.value_key,), keyring)
        for channel in company
    }
    keys: list[SuppressionKey] = [domain_key(domain)]
    for subject in subjects.values():
        for kind, fields in subject.hmac_subjects():
            keys.extend(lookup_keys(kind, fields, keyring))
    for found in company_keys.values():
        keys.extend(found)
    present = await ledger.load_matches(db, keys)
    suppressed_people = {
        person_id
        for person_id, subject in subjects.items()
        if matched_kinds(subject, present, keyring)
    }
    suppressed_company = {
        channel_id
        for channel_id, found in company_keys.items()
        if any(present.contains(key) for key in found)
    }
    return suppressed_people, suppressed_company


def _channel_kind(channel: reads.ChannelRow) -> SuppressionKind:
    return SuppressionKind.EMAIL if channel.kind == ChannelKind.EMAIL else SuppressionKind.PROFILE


def _channel_servable(channel: reads.ChannelRow) -> bool:
    # The schema and CHECKs already guarantee both; checked again so a row
    # that somehow broke them is dropped, not served.
    return channel.verification == "unverified" and channel.origin in _PAGE_ORIGINS


class _Assembled:
    def __init__(self, person: reads.PersonRow) -> None:
        self.person = person
        self.affiliations: list[tuple[reads.AffiliationRow, list[tuple[reads.RoleRow, bool]]]] = []
        self.channels: list[reads.ChannelRow] = []


def _assemble(
    person: reads.PersonRow,
    listing: ListingStatus,
    affiliations: list[reads.AffiliationRow],
    roles: list[reads.RoleRow],
    channels: list[reads.ChannelRow],
    now: datetime,
) -> _Assembled:
    assembled = _Assembled(person)
    for affiliation in sorted(
        (a for a in affiliations if a.person_id == person.id), key=lambda a: (a.kind, a.id)
    ):
        assessed = assess_affiliation(
            listing=listing, last_observed_at=affiliation.last_observed_at, now=now
        )
        if not assessed.is_current:
            continue
        own_roles = [r for r in roles if r.affiliation_id == affiliation.id]
        verdicts: dict[str, CurrencyAssessment] = assess_roles(
            affiliation=assessed,
            roles=[RoleDates(r.title_key, r.last_observed_at) for r in own_roles],
            now=now,
        )
        current_roles = [
            (role, verdicts[role.title_key].title_conflict)
            for role in sorted(own_roles, key=lambda r: (r.last_observed_at, r.id), reverse=True)
            if verdicts[role.title_key].is_current
        ]
        assembled.affiliations.append((affiliation, current_roles))
    if assembled.affiliations:
        assembled.channels = [
            channel
            for channel in sorted(
                (c for c in channels if c.person_id == person.id),
                key=lambda c: (c.kind, c.first_observed_at, c.id),
            )
            if _channel_servable(channel)
            and assess_channel(
                subject=ChannelSubject.PERSON,
                last_observed_at=channel.last_observed_at,
                now=now,
                listing=listing,
            ).is_current
        ]
    return assembled


async def _evidence(
    db: AsyncSession,
    served: list[_Assembled],
    company: list[reads.ChannelRow],
    retained_since: datetime,
) -> dict[UUID, list[reads.EvidenceRow]]:
    affiliation_ids = [a.id for item in served for a, _ in item.affiliations]
    role_ids = [r.id for item in served for _, rs in item.affiliations for r, _ in rs]
    channel_ids = [c.id for item in served for c in item.channels] + [c.id for c in company]
    found: dict[UUID, list[reads.EvidenceRow]] = {}
    for target, ids in (
        ("affiliation", affiliation_ids),
        ("role", role_ids),
        ("channel", channel_ids),
    ):
        found.update(
            await reads.evidence(db, target=target, ids=ids, observed_since=retained_since)
        )
    return found


def _evidence_views(rows: list[reads.EvidenceRow]) -> list[Evidence]:
    return [
        Evidence(
            page_url=row.page_url,
            observed_at=row.observed_at,
            method=row.method,
            excerpt=row.excerpt,
        )
        for row in rows
    ]


def _channel_view(
    channel: reads.ChannelRow, evidence: dict[UUID, list[reads.EvidenceRow]], window_days: int
) -> Channel:
    return Channel(
        kind=channel.kind,  # type: ignore[arg-type]
        value=channel.value,
        origin=channel.origin,  # type: ignore[arg-type]
        first_observed_at=channel.first_observed_at,
        last_observed_at=channel.last_observed_at,
        currency=Currency(currency="current", observed_window_days=window_days),
        evidence=_evidence_views(evidence.get(channel.id, [])),
    )


def _person_view(item: _Assembled, evidence: dict[UUID, list[reads.EvidenceRow]]) -> PersonView:
    policy = DEFAULT_CURRENCY_POLICY
    return PersonView(
        id=item.person.id,
        display_name=item.person.display_name,
        listing_status="listed",
        affiliations=[
            Affiliation(
                kind=affiliation.kind,  # type: ignore[arg-type]
                first_observed_at=affiliation.first_observed_at,
                last_observed_at=affiliation.last_observed_at,
                currency=Currency(
                    currency="current", observed_window_days=policy.affiliation_window.days
                ),
                roles=[
                    Role(
                        title=role.title,
                        function=role.function,
                        seniority=role.seniority,
                        lexicon_version=role.lexicon_version,
                        title_conflict=conflict,
                        first_observed_at=role.first_observed_at,
                        last_observed_at=role.last_observed_at,
                        currency=Currency(
                            currency="current", observed_window_days=policy.role_window.days
                        ),
                        evidence=_evidence_views(evidence.get(role.id, [])),
                    )
                    for role, conflict in roles
                ],
                evidence=_evidence_views(evidence.get(affiliation.id, [])),
            )
            for affiliation, roles in item.affiliations
        ],
        channels=[
            _channel_view(channel, evidence, policy.channel_window.days)
            for channel in item.channels
        ],
    )


def _encode_cursor(first_observed_at: datetime, person_id: UUID) -> str:
    raw = json.dumps([first_observed_at.isoformat(), str(person_id)]).encode()
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _decode_cursor(cursor: str) -> tuple[datetime, UUID]:
    try:
        padded = cursor + "=" * (-len(cursor) % 4)
        when, person_id = json.loads(base64.urlsafe_b64decode(padded.encode()))
        if not isinstance(when, str) or not isinstance(person_id, str):
            raise TypeError("cursor fields must be strings")
        parsed = datetime.fromisoformat(when)
        if parsed.tzinfo is None:
            raise ValueError("naive")
        return parsed.astimezone(UTC), UUID(person_id)
    except (ValueError, TypeError, OverflowError, binascii.Error, json.JSONDecodeError):
        raise AppError("invalid_cursor", "Not a valid cursor.", status_code=422) from None


def _fields(**fields: object) -> dict[str, object]:
    return {"extra_fields": fields}
