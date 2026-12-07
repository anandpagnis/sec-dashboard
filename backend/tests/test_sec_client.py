import httpx
import pytest

from agent.algorithms import TokenBucket
from sec_client import SECClient


def client_with(handler, **kwargs) -> SECClient:
    return SECClient(transport=httpx.MockTransport(handler), limiter=TokenBucket(rate=1000), backoff_seconds=0, **kwargs)


async def test_retries_temporary_errors_then_succeeds():
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) < 3:
            return httpx.Response(503)
        return httpx.Response(200, json={"cik": 1})

    sec = client_with(handler)
    assert await sec.get_company_facts("1") == {"cik": 1}
    assert len(calls) == 3 and sec.requests_made == 3


async def test_gives_up_after_max_attempts():
    sec = client_with(lambda request: httpx.Response(429), max_attempts=2)
    with pytest.raises(httpx.HTTPStatusError):
        await sec.get_company_facts("1")
    assert sec.requests_made == 2


async def test_does_not_retry_client_errors():
    sec = client_with(lambda request: httpx.Response(403))
    with pytest.raises(httpx.HTTPStatusError):
        await sec.get_company_submissions("1")
    assert sec.requests_made == 1


async def test_sends_contact_details_from_environment(monkeypatch):
    seen = {}

    def handler(request):
        seen["agent"] = request.headers["User-Agent"]
        return httpx.Response(200, json={})

    monkeypatch.setenv("SEC_USER_AGENT", "Test Person test@example.org")
    await client_with(handler).get_ticker_mapping()
    assert seen["agent"] == "Test Person test@example.org"


async def test_missing_frames_and_index_return_empty():
    sec = client_with(lambda request: httpx.Response(404))
    assert await sec.get_frames("us-gaap", "Nope", "USD", "CY2024") is None
    assert await sec.get_filing_index("1", "0000000001-24-000001") == {}


async def test_network_errors_are_retried():
    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) == 1:
            raise httpx.ConnectError("boom")
        return httpx.Response(200, json={"ok": True})

    assert await client_with(handler).get_company_facts("1") == {"ok": True}
