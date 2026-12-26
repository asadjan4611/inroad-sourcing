"""The home page read obeys robots.txt as RFC 9309 says: a 4xx (not 429)
means no rules, a 429, a 5xx or a failed fetch means nothing is read."""

from __future__ import annotations

import httpx
import pytest

from app.net.fetcher import SafeFetcher
from app.pipelines.industry_explore.steps.collect.homepage import READ_POLICY, HomepageReader
from tests.mock_transport import StreamingMockTransport, streaming_response

PAGE = (
    b"<html><head><meta name='description' content='Acme builds batteries that store "
    b"solar power for homes.'></head><body></body></html>"
)


def reader(robots: int | None) -> tuple[HomepageReader, list[str]]:
    asked: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append(request.url.path)
        if request.url.path == "/robots.txt":
            if robots is None:
                raise httpx.ConnectError("down", request=request)
            return streaming_response(robots, content=b"User-agent: *\nDisallow:\n")
        return streaming_response(200, content=PAGE, headers={"content-type": "text/html"})

    fetcher = SafeFetcher(READ_POLICY, transport=StreamingMockTransport(handler))
    return HomepageReader(fetcher, max_chars=600), asked


@pytest.mark.parametrize("status", [200, 401, 403, 404, 410])
async def test_found_or_a_4xx_robots_lets_the_page_be_read(status):
    sites, asked = reader(status)
    read = await sites.read_one("acme.example")
    assert read.ok and read.text and asked == ["/robots.txt", "/"]


@pytest.mark.parametrize("status", [429, 500, 503])
async def test_a_429_or_5xx_robots_reads_nothing(status):
    sites, asked = reader(status)
    read = await sites.read_one("acme.example")
    assert not read.ok and asked == ["/robots.txt"]


async def test_an_unreachable_robots_reads_nothing():
    sites, asked = reader(None)
    read = await sites.read_one("acme.example")
    assert not read.ok and asked == ["/robots.txt"]


async def test_a_robots_that_disallows_reads_nothing():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return streaming_response(200, content=b"User-agent: *\nDisallow: /\n")
        raise AssertionError("the page must not be fetched")

    fetcher = SafeFetcher(READ_POLICY, transport=StreamingMockTransport(handler))
    read = await HomepageReader(fetcher, max_chars=600).read_one("acme.example")
    assert not read.ok
