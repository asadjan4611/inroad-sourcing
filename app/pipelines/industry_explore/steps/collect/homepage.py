"""Reads a company's own home page once, for the line that says what it
does: robots.txt first, the company's own host only, no redirect to another
host, no browser and no paid reader. Only meta descriptions, the first
heading and the first paragraphs are kept: what the sort step may quote."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from urllib.parse import urlsplit

from bs4 import BeautifulSoup

from app.discovery.robots_policy import RobotsPolicy
from app.domain.budget import JobBoardBudget
from app.domain.job_board import JobBoardPolicy
from app.net.fetcher import FetchError, SafeFetcher
from app.pipelines.industry_explore.shared.text import squash


@dataclass(frozen=True)
class HomepagePolicy(JobBoardPolicy):
    # One try: a dead homepage retried twice held a read slot for ~30 s.
    max_retries: int = 0


READ_POLICY: HomepagePolicy = replace(
    HomepagePolicy(),
    max_total_requests=1000,
    overall_timeout_seconds=900.0,
    connect_timeout_seconds=4.0,
    read_timeout_seconds=6.0,
    max_response_bytes=2 * 1024 * 1024,
    max_decompressed_bytes=4 * 1024 * 1024,
)
_HTML = ("text/html", "application/xhtml+xml")
_DROP = ("script", "style", "noscript", "svg", "template", "iframe", "nav", "footer", "header")
MIN_TEXT_CHARS = 40


@dataclass(frozen=True)
class SiteRead:
    domain: str
    ok: bool
    text: str | None = None
    url: str | None = None


def describe(html: str, limit: int) -> str | None:
    """The page's own words about itself, at most `limit` characters."""
    soup = BeautifulSoup(html, "html.parser")
    parts: list[str] = []
    for key, value in (("name", "description"), ("property", "og:description")):
        tag = soup.find("meta", attrs={key: value})
        content = squash(str(tag.get("content") or "")) if tag is not None else ""
        if content and content not in parts:
            parts.append(content)
    for tag in soup(_DROP):
        tag.decompose()
    for tag in soup.find_all(["h1", "p"], limit=12):
        line = squash(tag.get_text(" "))
        if len(line) >= 20 and line not in parts:
            parts.append(line)
        if sum(len(p) for p in parts) >= limit:
            break
    text = squash(" ".join(parts))[:limit]
    return text if len(text) >= MIN_TEXT_CHARS else None


class HomepageReader:
    def __init__(self, fetcher: SafeFetcher, *, max_chars: int) -> None:
        self._fetcher = fetcher
        self._budget = JobBoardBudget(READ_POLICY)
        self._max_chars = max_chars
        self.read = 0
        self.unread = 0

    async def aclose(self) -> None:
        await self._fetcher.aclose()

    def usage(self) -> dict[str, int]:
        return {"homepages_read": self.read, "homepages_unread": self.unread}

    async def read_all(
        self, domains: list[str], *, concurrency: int, seconds: float
    ) -> list[SiteRead]:
        """Every domain within `seconds` for all of them: a slow site costs
        only itself. A domain not finished in time is not reported at all,
        so it is tried again on another day."""
        gate = asyncio.Semaphore(concurrency)

        async def one(domain: str) -> SiteRead:
            async with gate:
                return await self.read_one(domain)

        tasks = [asyncio.create_task(one(domain)) for domain in domains]
        if not tasks:
            return []
        try:
            await asyncio.wait(tasks, timeout=seconds)
        finally:
            for task in tasks:
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        done = [t.result() for t in tasks if not t.cancelled() and t.exception() is None]
        self.read += sum(1 for r in done if r.ok)
        self.unread += sum(1 for r in done if not r.ok)
        return done

    async def read_one(self, domain: str) -> SiteRead:
        hosts = frozenset({domain, f"www.{domain}"})
        robots = await self._robots(domain, hosts)
        url = f"https://{domain}/"
        if not robots.is_allowed("/"):
            return SiteRead(domain, ok=False)
        try:
            response = await self._fetcher.fetch(
                url,
                budget=self._budget,
                accept_content_types=_HTML,
                allowed_hosts=hosts,
                allow_redirect=lambda to: robots.is_allowed(urlsplit(to).path or "/"),
            )
        except Exception:  # noqa: BLE001 - an unreadable site is only unread
            return SiteRead(domain, ok=False)
        if not response.is_success:
            return SiteRead(domain, ok=False)
        html = response.body.decode("utf-8", errors="replace")
        text = await asyncio.to_thread(describe, html, self._max_chars)
        return SiteRead(domain, ok=True, text=text, url=url)

    async def _robots(self, domain: str, hosts: frozenset[str]) -> RobotsPolicy:
        """RFC 9309, as the research crawl reads it: 4xx other than 429 means
        no rules; 429, 5xx or a failed fetch means nothing may be read."""
        try:
            response = await self._fetcher.fetch(
                f"https://{domain}/robots.txt", budget=self._budget, allowed_hosts=hosts
            )
        except FetchError as exc:
            return RobotsPolicy.for_fetch_failure(exc.reason)
        except Exception:  # noqa: BLE001 - an unknown failure is a failure: disallow
            return RobotsPolicy.disallow_all()
        return RobotsPolicy.from_response(response.status_code, response.body)
