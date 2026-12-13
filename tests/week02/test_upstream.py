from __future__ import annotations

import asyncio
from collections.abc import Callable

import httpx
import pytest
from conftest import ClientFactory
from week02_support import AUTH

from agentic_ai_lab.api.schemas import MerchantData
from agentic_ai_lab.api.upstream import (
    MerchantClient,
    MerchantNotFoundError,
    UpstreamBadResponseError,
    UpstreamTimeoutError,
    UpstreamUnavailableError,
)

Handler = Callable[[httpx.Request], httpx.Response]


class Recorder:
    """MockTransport handler that replays a list of outcomes and counts calls."""

    def __init__(self, *outcomes: httpx.Response | Exception) -> None:
        self.outcomes = list(outcomes)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        outcome = self.outcomes[min(len(self.requests), len(self.outcomes)) - 1]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def ok() -> httpx.Response:
    return httpx.Response(
        200, json={"name": "Corner Grocer", "category": "groceries", "country": "GB"}
    )


def lookup(handler: Handler, name: str = "Corner Grocer", max_attempts: int = 3) -> MerchantData:
    async def run() -> MerchantData:
        async with MerchantClient(
            "http://merchants.test",
            connect_timeout_s=0.1,
            read_timeout_s=0.1,
            max_attempts=max_attempts,
            transport=httpx.MockTransport(handler),
        ) as client:
            return await client.get_merchant(name)

    return asyncio.run(run())


# client


def test_success_and_path_is_encoded() -> None:
    recorder = Recorder(ok())
    assert lookup(recorder, "Corner Grocer/..") == MerchantData(
        name="Corner Grocer", category="groceries", country="GB"
    )
    (request,) = recorder.requests
    assert request.method == "GET"
    assert request.url.raw_path == b"/merchants/Corner%20Grocer%2F.."


@pytest.mark.parametrize(
    "failure",
    [
        httpx.Response(503),
        httpx.Response(502),
        httpx.ConnectError("refused"),
    ],
)
def test_retryable_failure_then_success(failure: httpx.Response | Exception) -> None:
    recorder = Recorder(failure, ok())
    assert lookup(recorder).name == "Corner Grocer"
    assert len(recorder.requests) == 2


def test_retry_count_is_capped() -> None:
    recorder = Recorder(httpx.Response(503))
    with pytest.raises(UpstreamUnavailableError) as raised:
        lookup(recorder, max_attempts=3)
    assert len(recorder.requests) == 3
    assert raised.value.attempts == 3


@pytest.mark.parametrize("timeout", [httpx.ReadTimeout("slow"), httpx.ConnectTimeout("slow")])
def test_timeout_is_not_retried(timeout: Exception) -> None:
    recorder = Recorder(timeout, ok())
    with pytest.raises(UpstreamTimeoutError):
        lookup(recorder)
    assert len(recorder.requests) == 1


@pytest.mark.parametrize(
    "failure",
    [
        httpx.ReadError("reset"),
        httpx.WriteError("broken pipe"),
        httpx.RemoteProtocolError("server disconnected"),
        httpx.ProxyError("proxy refused"),
    ],
)
def test_other_transport_error_is_unavailable_and_not_retried(failure: Exception) -> None:
    recorder = Recorder(failure, ok())
    with pytest.raises(UpstreamUnavailableError) as raised:
        lookup(recorder)
    assert len(recorder.requests) == 1
    assert raised.value.attempts == 1


def test_decoding_error_is_bad_response() -> None:
    recorder = Recorder(httpx.DecodingError("bad gzip"), ok())
    with pytest.raises(UpstreamBadResponseError):
        lookup(recorder)
    assert len(recorder.requests) == 1


@pytest.mark.parametrize("status", [400, 500, 504])
def test_other_status_not_retried(status: int) -> None:
    recorder = Recorder(httpx.Response(status), ok())
    with pytest.raises(UpstreamBadResponseError):
        lookup(recorder)
    assert len(recorder.requests) == 1


def test_not_found() -> None:
    with pytest.raises(MerchantNotFoundError):
        lookup(Recorder(httpx.Response(404)))


def test_bad_body() -> None:
    with pytest.raises(UpstreamBadResponseError):
        lookup(Recorder(httpx.Response(200, json={"name": "x"})))


def test_timeouts_are_configured() -> None:
    client = MerchantClient(
        "http://merchants.test", connect_timeout_s=0.5, read_timeout_s=1.5, max_attempts=1
    )
    timeout = client._client.timeout
    assert (timeout.connect, timeout.read) == (0.5, 1.5)
    asyncio.run(client.aclose())


def test_cancellation_propagates() -> None:
    async def slow(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(10)
        return ok()

    async def run() -> None:
        async with MerchantClient(
            "http://merchants.test",
            connect_timeout_s=1,
            read_timeout_s=1,
            max_attempts=3,
            transport=httpx.MockTransport(slow),
        ) as client:
            task = asyncio.create_task(client.get_merchant("Corner Grocer"))
            await asyncio.sleep(0.01)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    asyncio.run(run())


# endpoint


def test_endpoint_success(make_client: ClientFactory) -> None:
    client = make_client(Recorder(ok()))
    response = client.get("/merchants/Corner Grocer", headers=AUTH)
    assert response.status_code == 200
    assert response.json() == {
        "ok": True,
        "data": {"name": "Corner Grocer", "category": "groceries", "country": "GB"},
    }


@pytest.mark.parametrize(
    ("outcome", "status", "code"),
    [
        (httpx.ReadTimeout("slow"), 504, "upstream_timeout"),
        (httpx.Response(503), 503, "upstream_unavailable"),
        (httpx.ConnectError("refused"), 503, "upstream_unavailable"),
        (httpx.ReadError("reset"), 503, "upstream_unavailable"),
        (httpx.RemoteProtocolError("server disconnected"), 503, "upstream_unavailable"),
        (httpx.DecodingError("bad gzip"), 502, "upstream_bad_response"),
        (httpx.Response(404), 404, "merchant_not_found"),
        (httpx.Response(500), 502, "upstream_bad_response"),
    ],
)
def test_endpoint_maps_upstream_errors(
    make_client: ClientFactory, outcome: httpx.Response | Exception, status: int, code: str
) -> None:
    recorder = Recorder(outcome)
    client = make_client(recorder, upstream_max_attempts=2)
    response = client.get("/merchants/Corner Grocer", headers=AUTH)
    assert response.status_code == status
    assert response.json()["ok"] is False
    assert response.json()["error"]["code"] == code
    assert len(recorder.requests) <= 2


def test_endpoint_rejects_bad_name(make_client: ClientFactory) -> None:
    recorder = Recorder(ok())
    client = make_client(recorder)
    response = client.get("/merchants/%3Cscript%3E", headers=AUTH)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"
    assert recorder.requests == []
