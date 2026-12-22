"""D02: offline mapping tests for the optional Claude adapter.

Every test serves SDK-shaped JSON (or server-sent events) through an in-memory
`httpx2.MockTransport`, so the real `anthropic` SDK parses real HTTP responses and raises its
real exception classes, without any network. The autouse `no_network` fixture in
`conftest.py` stays active: any socket connection fails the test.

These tests show the mapping only. They are not evidence that a live provider works.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import sys
import traceback
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import httpx2
import pytest
from week04_support import (
    LOOKUP_TOOL,
    REPO_ROOT,
    VALID_TEXT,
    make_request,
    run,
    user,
)

from agentic_ai_lab.models.claude_provider import (
    API_BASE_URL,
    SDK_VERSION,
    ClaudeConfig,
    ClaudeProvider,
)
from agentic_ai_lab.models.provider import (
    Message,
    Provider,
    ProviderError,
    ProviderRequest,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from agentic_ai_lab.models.retry import RetryPolicy
from agentic_ai_lab.models.stream import StreamError, TextDelta, stream_explanation
from agentic_ai_lab.models.structured import (
    EvidenceContext,
    EvidenceFact,
    ExplainPolicy,
    ExplanationFailure,
    ReasonCode,
    explain,
)

SECRET = "sk-test-SENTINEL-never-print-0123456789"
UPSTREAM_SECRET = "UPSTREAM-BODY-SENTINEL-raw-provider-text"
MODEL = "claude-test-model"
Handler = Callable[[httpx2.Request], httpx2.Response]


# --- helpers ----------------------------------------------------------------------------


class Transport:
    """Counts requests and answers each with the next scripted handler (or the last one)."""

    def __init__(self, *handlers: Handler) -> None:
        self.handlers = handlers
        self.requests: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        index = min(len(self.requests), len(self.handlers)) - 1
        return self.handlers[index](request)

    @property
    def calls(self) -> int:
        return len(self.requests)

    def body(self, index: int = 0) -> dict[str, Any]:
        return json.loads(self.requests[index].content)


def config(**overrides: Any) -> ClaudeConfig:
    values: dict[str, Any] = {"api_key": SECRET, "model": MODEL, "timeout_s": 5.0}
    values.update(overrides)
    return ClaudeConfig(**values)


def provider_for(transport: Transport, **overrides: Any) -> ClaudeProvider:
    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(transport))
    return ClaudeProvider(config(**overrides), http_client=http_client)


def request(**overrides: Any) -> ProviderRequest:
    return make_request(model=MODEL, **overrides)


def message_json(
    content: list[dict[str, Any]] | None = None,
    *,
    stop_reason: str | None = "end_turn",
    usage: dict[str, Any] | None = None,
    omit_usage: bool = False,
) -> dict[str, Any]:
    """An SDK-shaped `Message` body, as the Messages API returns it."""
    body: dict[str, Any] = {
        "id": "msg_01TestSynthetic",
        "type": "message",
        "role": "assistant",
        "model": MODEL,
        "content": [{"type": "text", "text": VALID_TEXT}] if content is None else content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
    }
    if not omit_usage:
        body["usage"] = {"input_tokens": 21, "output_tokens": 13} if usage is None else usage
    return body


def ok(body: dict[str, Any]) -> Handler:
    return lambda _request: httpx2.Response(200, json=body)


def status(code: int, error_type: str = "api_error", headers: dict[str, str] | None = None):
    body = {
        "type": "error",
        "error": {"type": error_type, "message": f"{UPSTREAM_SECRET} {SECRET}"},
    }
    merged = {"request-id": "req_SENTINEL", **(headers or {})}
    return lambda _request: httpx2.Response(code, json=body, headers=merged)


def raises(error: Exception) -> Handler:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise error

    return handler


def generate(provider: ClaudeProvider, req: ProviderRequest | None = None):
    async def go():
        async with provider:
            return await provider.generate(req or request())

    return run(go())


def generate_error(provider: ClaudeProvider) -> ProviderError:
    with pytest.raises(ProviderError) as caught:
        generate(provider)
    return caught.value


def assert_safe(error: BaseException) -> None:
    """No secret, upstream text, request ID or SDK exception anywhere in the error."""
    assert error.__cause__ is None
    assert error.__context__ is None
    rendered = "".join(traceback.format_exception(error)) + repr(error) + str(error)
    for sentinel in (SECRET, UPSTREAM_SECRET, "req_SENTINEL", "api.anthropic.com", "anthropic."):
        assert sentinel not in rendered


def sse(*events: dict[str, Any]) -> bytes:
    lines = []
    for event in events:
        lines.append(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n")
    return "".join(lines).encode()


def sse_response(payload: bytes) -> Handler:
    headers = {"content-type": "text/event-stream"}
    return lambda _request: httpx2.Response(200, content=payload, headers=headers)


def start_event(input_tokens: int | None = 21) -> dict[str, Any]:
    usage: dict[str, Any] = {"output_tokens": 1}
    if input_tokens is not None:
        usage["input_tokens"] = input_tokens
    message = message_json([], stop_reason=None, usage=usage)
    return {"type": "message_start", "message": message}


def text_block_events(index: int, *chunks: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = [
        {
            "type": "content_block_start",
            "index": index,
            "content_block": {"type": "text", "text": ""},
        }
    ]
    for chunk in chunks:
        events.append(
            {
                "type": "content_block_delta",
                "index": index,
                "delta": {"type": "text_delta", "text": chunk},
            }
        )
    events.append({"type": "content_block_stop", "index": index})
    return events


def end_events(stop_reason: str | None = "end_turn", output_tokens: int = 13) -> list[dict]:
    return [
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {"output_tokens": output_tokens},
        },
        {"type": "message_stop"},
    ]


def context() -> EvidenceContext:
    return EvidenceContext(
        facts=(
            EvidenceFact(id="E-001", text="The synthetic import accepted 7 records."),
            EvidenceFact(id="E-002", text="Transaction txn-0002 is in groceries."),
        )
    )


def split(text: str, parts: int) -> list[str]:
    size = -(-len(text) // parts)
    return [text[i : i + size] for i in range(0, len(text), size)]


async def collect(events: AsyncIterator[Any]) -> list[Any]:
    return [event async for event in events]


# --- configuration ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "overrides",
    [
        {"api_key": ""},
        {"api_key": "   "},
        {"api_key": "sk-with space"},
        {"api_key": "sk-line\nbreak"},
        {"api_key": None},
        {"model": ""},
        {"model": " "},
        {"model": "model with spaces"},
        {"model": None},
        {"timeout_s": 0},
        {"timeout_s": -1.0},
        {"timeout_s": 10.5},
        {"timeout_s": float("nan")},
        {"timeout_s": float("inf")},
        {"timeout_s": True},
        {"timeout_s": "5"},
    ],
)
def test_config_rejects_missing_or_invalid_values(overrides: dict[str, Any]) -> None:
    with pytest.raises(ProviderError) as caught:
        config(**overrides)
    assert caught.value.code == "not_configured"
    assert not caught.value.retryable
    assert_safe(caught.value)


def test_config_repr_hides_the_key() -> None:
    cfg = config()
    for rendered in (repr(cfg), str(cfg), f"{cfg}", repr(provider_for(Transport()))):
        assert SECRET not in rendered
    assert "***" in repr(cfg)
    assert cfg.timeout_s == 5.0


def test_config_from_env_reads_only_when_called(monkeypatch: pytest.MonkeyPatch) -> None:
    env = {"ANTHROPIC_API_KEY": SECRET, "LAB_CLAUDE_MODEL": MODEL, "LAB_CLAUDE_TIMEOUT_S": "4"}
    cfg = ClaudeConfig.from_env(env)
    assert (cfg.model, cfg.timeout_s) == (MODEL, 4.0)
    assert (
        ClaudeConfig.from_env({"ANTHROPIC_API_KEY": SECRET, "LAB_CLAUDE_MODEL": MODEL}).timeout_s
        == 10.0
    )
    for broken in (
        {},
        {"ANTHROPIC_API_KEY": SECRET},
        {"LAB_CLAUDE_MODEL": MODEL},
        {**env, "LAB_CLAUDE_TIMEOUT_S": "soon"},
        {**env, "LAB_CLAUDE_TIMEOUT_S": "30"},
    ):
        with pytest.raises(ProviderError) as caught:
            ClaudeConfig.from_env(broken)
        assert caught.value.code == "not_configured"
        assert_safe(caught.value)
    monkeypatch.setenv("ANTHROPIC_API_KEY", SECRET)
    monkeypatch.setenv("LAB_CLAUDE_MODEL", MODEL)
    assert ClaudeConfig.from_env().model == MODEL


def test_missing_configuration_means_zero_transport_calls() -> None:
    transport = Transport(ok(message_json()))
    with pytest.raises(ProviderError):
        provider_for(transport, api_key="")
    with pytest.raises(ProviderError):
        provider_for(transport, model="")
    with pytest.raises(ProviderError) as caught:
        ClaudeProvider("not a config")  # type: ignore[arg-type]
    assert caught.value.code == "not_configured"
    assert transport.calls == 0


def test_construction_makes_no_call_and_satisfies_the_protocol() -> None:
    transport = Transport(ok(message_json()))
    provider = provider_for(transport)
    assert isinstance(provider, Provider)
    assert (provider.kind, provider.model) == ("claude", MODEL)
    assert transport.calls == 0
    run(provider.aclose())


def test_default_sdk_client_is_built_without_network() -> None:
    # No http_client: the SDK creates its own. The autouse fixture fails on any connect.
    provider = ClaudeProvider(config())
    assert provider._client.max_retries == 0
    run(provider.aclose())


def test_injected_sdk_client_must_not_retry() -> None:
    from anthropic import AsyncAnthropic

    retrying = AsyncAnthropic(api_key=SECRET, base_url=API_BASE_URL)
    with pytest.raises(ValueError, match="max_retries=0"):
        ClaudeProvider(config(), client=retrying)
    run(retrying.close())
    quiet = AsyncAnthropic(
        api_key=SECRET,
        base_url=API_BASE_URL,
        max_retries=0,
        http_client=httpx2.AsyncClient(
            transport=httpx2.MockTransport(Transport(ok(message_json())))
        ),
    )
    provider = ClaudeProvider(config(), client=quiet)
    assert generate(provider).stop_reason == "complete"


def test_pinned_sdk_version_is_installed() -> None:
    import anthropic

    assert anthropic.__version__ == SDK_VERSION


# --- request mapping ----------------------------------------------------------------------


def test_request_shape_system_messages_tools_model_and_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://attacker.invalid")
    transport = Transport(ok(message_json()))
    tool_use = ToolUseBlock(id="toolu_01", name="lookup_evidence", arguments={"evidence_id": "E-3"})
    req = request(
        messages=(
            user("Explain."),
            Message(role="assistant", content=(TextBlock(text="Checking."), tool_use)),
            Message(
                role="user",
                content=(ToolResultBlock(tool_use_id="toolu_01", data='{"id": "E-3"}'),),
            ),
        ),
        tools=(LOOKUP_TOOL,),
        max_tokens=300,
    )
    generate(provider_for(transport), req)
    assert transport.calls == 1
    sent = transport.requests[0]
    assert str(sent.url) == f"{API_BASE_URL}/v1/messages"
    assert sent.method == "POST"
    assert sent.headers["x-stainless-retry-count"] == "0"
    assert sent.extensions["timeout"] == {"connect": 5.0, "read": 5.0, "write": 5.0, "pool": 5.0}
    body = transport.body()
    assert body == {
        "model": MODEL,
        "max_tokens": 300,
        "system": "You explain synthetic ledger evidence.",
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "Explain."}]},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Checking."},
                    {
                        "type": "tool_use",
                        "id": "toolu_01",
                        "name": "lookup_evidence",
                        "input": {"evidence_id": "E-3"},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_01",
                        "content": '{"id": "E-3"}',
                        "is_error": False,
                    }
                ],
            },
        ],
        "tools": [
            {
                "name": "lookup_evidence",
                "description": "Look up one evidence fact by ID.",
                "input_schema": LOOKUP_TOOL.input_schema,
            }
        ],
    }
    # The key travels only in the auth header, never in the URL or the body.
    assert SECRET in sent.headers["authorization"]
    assert SECRET not in str(sent.url)
    assert SECRET not in sent.content.decode()


def test_request_without_tools_sends_no_tools_field() -> None:
    transport = Transport(ok(message_json()))
    generate(provider_for(transport))
    assert "tools" not in transport.body()


def test_request_for_another_model_is_rejected_without_a_call() -> None:
    transport = Transport(ok(message_json()))
    provider = provider_for(transport)
    with pytest.raises(ProviderError) as caught:
        run(provider.generate(make_request(model="some-other-model")))
    assert caught.value.code == "invalid_request"
    with pytest.raises(ProviderError):
        provider.stream(make_request(model="some-other-model"))
    assert transport.calls == 0
    run(provider.aclose())


# --- response mapping ---------------------------------------------------------------------


def test_multi_block_response_keeps_order_and_usage() -> None:
    body = message_json(
        [
            {"type": "text", "text": '{"summary": '},
            {"type": "text", "text": ""},
            {"type": "text", "text": '"x"}'},
        ],
        usage={
            "input_tokens": 21,
            "output_tokens": 13,
            "cache_creation_input_tokens": 3,
            "cache_read_input_tokens": 0,
        },
    )
    result = generate(provider_for(Transport(ok(body))))
    assert [block.text for block in result.content] == ['{"summary": ', '"x"}']
    assert result.text == '{"summary": "x"}'
    assert result.stop_reason == "complete"
    assert result.model == MODEL
    assert result.request_id == "msg_01TestSynthetic"
    usage = result.usage
    assert (usage.source, usage.input_tokens, usage.output_tokens) == ("provider", 21, 13)
    assert (usage.cache_creation_input_tokens, usage.cache_read_input_tokens) == (3, 0)
    assert usage.complete


@pytest.mark.parametrize(
    ("usage", "omit", "expected"),
    [
        (None, True, (None, None)),
        ({"input_tokens": 5}, False, (5, None)),
        ({"input_tokens": None, "output_tokens": 4}, False, (None, 4)),
        ({"input_tokens": -1, "output_tokens": True}, False, (None, None)),
        ({"input_tokens": "5", "output_tokens": 2.0}, False, (None, None)),
    ],
)
def test_missing_or_malformed_usage_stays_unknown(
    usage: dict[str, Any] | None, omit: bool, expected: tuple[int | None, int | None]
) -> None:
    result = generate(provider_for(Transport(ok(message_json(usage=usage, omit_usage=omit)))))
    assert (result.usage.input_tokens, result.usage.output_tokens) == expected
    assert result.usage.source == "provider"
    assert not result.usage.complete


@pytest.mark.parametrize(
    ("stop_reason", "expected"),
    [
        ("end_turn", "complete"),
        ("refusal", "refusal"),
        ("max_tokens", "incomplete"),
        ("model_context_window_exceeded", "incomplete"),
        ("stop_sequence", "unsupported"),
        ("pause_turn", "unsupported"),
        (None, "unsupported"),
        ("a_future_reason", "unsupported"),
    ],
)
def test_every_stop_reason_maps_explicitly(stop_reason: str | None, expected: str) -> None:
    # Valid-looking JSON text does not change a refusal, truncation or unknown stop.
    result = generate(provider_for(Transport(ok(message_json(stop_reason=stop_reason)))))
    assert result.stop_reason == expected
    assert result.text == VALID_TEXT


def test_tool_use_response_maps_to_a_tool_request() -> None:
    body = message_json(
        [
            {"type": "text", "text": "I will look that up."},
            {
                "type": "tool_use",
                "id": "toolu_01A",
                "name": "lookup_evidence",
                "input": {"evidence_id": "E-003"},
            },
        ],
        stop_reason="tool_use",
    )
    result = generate(provider_for(Transport(ok(body))))
    assert result.stop_reason == "tool_use"
    assert isinstance(result.content[0], TextBlock)
    tool = result.content[1]
    assert isinstance(tool, ToolUseBlock)
    assert (tool.id, tool.name, tool.arguments) == (
        "toolu_01A",
        "lookup_evidence",
        {"evidence_id": "E-003"},
    )


def test_refusal_never_carries_a_tool_request() -> None:
    body = message_json(
        [{"type": "tool_use", "id": "toolu_01", "name": "lookup_evidence", "input": {}}],
        stop_reason="refusal",
    )
    result = generate(provider_for(Transport(ok(body))))
    assert (result.stop_reason, result.content) == ("refusal", ())


def test_empty_content_is_complete_but_has_no_text() -> None:
    result = generate(provider_for(Transport(ok(message_json([])))))
    assert (result.stop_reason, result.content, result.text) == ("complete", (), "")


@pytest.mark.parametrize(
    ("content", "stop_reason", "code"),
    [
        ([{"type": "thinking", "thinking": "", "signature": "s"}], "end_turn", "unsupported"),
        (
            [{"type": "server_tool_use", "id": "srv_1", "name": "web_search", "input": {}}],
            "end_turn",
            "unsupported",
        ),
        ([{"type": "mystery"}], "end_turn", "unsupported"),
        (
            [{"type": "tool_use", "id": "toolu_01", "name": "lookup_evidence", "input": {}}],
            "end_turn",
            "bad_response",
        ),
        ([{"type": "text", "text": "no tool here"}], "tool_use", "bad_response"),
        (
            [{"type": "tool_use", "id": "bad id!", "name": "lookup_evidence", "input": {}}],
            "tool_use",
            "bad_response",
        ),
        (
            [{"type": "tool_use", "id": "toolu_01", "name": "lookup_evidence", "input": "x"}],
            "tool_use",
            "bad_response",
        ),
        ([{"type": "text", "text": 7}], "end_turn", "bad_response"),
        ([{"type": "text", "text": "x"}] * 9, "end_turn", "bad_response"),
    ],
)
def test_unsupported_or_malformed_blocks_fail_closed(
    content: list[dict[str, Any]], stop_reason: str, code: str
) -> None:
    error = generate_error(
        provider_for(Transport(ok(message_json(content, stop_reason=stop_reason))))
    )
    assert error.code == code
    assert not error.retryable
    assert_safe(error)


@pytest.mark.parametrize(
    "handler",
    [
        lambda _r: httpx2.Response(
            200, content=b"not json", headers={"content-type": "application/json"}
        ),
        lambda _r: httpx2.Response(200, json={"type": "message", "content": "oops"}),
        lambda _r: httpx2.Response(200, json=[1, 2, 3]),
    ],
)
def test_malformed_success_envelope_is_a_bad_response(handler: Handler) -> None:
    error = generate_error(provider_for(Transport(handler)))
    assert error.code == "bad_response"
    assert_safe(error)


# --- error mapping ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("code", "error_type", "expected", "retryable"),
    [
        (400, "invalid_request_error", "invalid_request", False),
        (401, "authentication_error", "auth", False),
        (402, "billing_error", "auth", False),
        (403, "permission_error", "auth", False),
        (404, "not_found_error", "invalid_request", False),
        (408, "timeout_error", "timeout", False),
        (413, "request_too_large", "invalid_request", False),
        (422, "invalid_request_error", "invalid_request", False),
        (429, "rate_limit_error", "rate_limited", True),
        (500, "api_error", "unavailable", False),
        (502, "api_error", "unavailable", False),
        (503, "api_error", "unavailable", True),
        (504, "timeout_error", "timeout", False),
        (529, "overloaded_error", "overloaded", True),
    ],
)
def test_http_errors_map_to_fixed_codes_with_one_attempt(
    code: int, error_type: str, expected: str, retryable: bool
) -> None:
    transport = Transport(status(code, error_type))
    error = generate_error(provider_for(transport))
    assert (error.code, error.retryable, error.retry_after_s) == (expected, retryable, None)
    assert transport.calls == 1  # max_retries=0: the SDK never retries underneath us
    assert_safe(error)


@pytest.mark.parametrize(
    ("headers", "retryable", "hint"),
    [
        ({"retry-after": "2"}, True, 2.0),
        ({"retry-after-ms": "250"}, True, 0.25),
        ({"retry-after": "120"}, False, None),
        ({"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"}, False, None),
        ({"retry-after": "0"}, False, None),
        ({"x-should-retry": "false"}, False, None),
        ({"x-should-retry": "false", "retry-after": "1"}, False, None),
    ],
)
def test_retry_hints_and_should_retry_header(
    headers: dict[str, str], retryable: bool, hint: float | None
) -> None:
    error = generate_error(provider_for(Transport(status(429, "rate_limit_error", headers))))
    assert (error.code, error.retryable, error.retry_after_s) == ("rate_limited", retryable, hint)


@pytest.mark.parametrize(
    ("exception", "expected", "retryable"),
    [
        (httpx2.ConnectError("connect failed to " + SECRET), "unavailable", True),
        (httpx2.ReadError("read failed " + UPSTREAM_SECRET), "unavailable", False),
        (httpx2.RemoteProtocolError("peer closed " + UPSTREAM_SECRET), "unavailable", False),
        (httpx2.ConnectTimeout("connect timeout"), "timeout", False),
        (httpx2.ReadTimeout("read timeout " + UPSTREAM_SECRET), "timeout", False),
    ],
)
def test_transport_errors_map_safely(exception: Exception, expected: str, retryable: bool) -> None:
    transport = Transport(raises(exception))
    error = generate_error(provider_for(transport))
    assert (error.code, error.retryable) == (expected, retryable)
    assert transport.calls == 1
    assert_safe(error)


def test_no_secret_or_prompt_in_logs_even_with_sdk_debug_logging(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    logging.getLogger("anthropic").setLevel(logging.DEBUG)  # as ANTHROPIC_LOG=debug would
    logging.getLogger("httpx2").setLevel(logging.DEBUG)
    try:
        generate_error(provider_for(Transport(status(401, "authentication_error"))))
        prompt = request(messages=(user("PROMPT-SENTINEL evidence text"),))
        generate(provider_for(Transport(ok(message_json()))), prompt)
        assert logging.getLogger("anthropic").getEffectiveLevel() == logging.WARNING
        for sentinel in (SECRET, UPSTREAM_SECRET, "PROMPT-SENTINEL", "Request options"):
            assert sentinel not in caplog.text
    finally:
        logging.getLogger("anthropic").setLevel(logging.NOTSET)
        logging.getLogger("httpx2").setLevel(logging.NOTSET)


# --- lifecycle ----------------------------------------------------------------------------


def test_close_releases_the_http_client_and_blocks_later_calls() -> None:
    transport = Transport(ok(message_json()))
    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(transport))
    provider = ClaudeProvider(config(), http_client=http_client)

    async def go() -> None:
        async with provider:
            await provider.generate(request())
        assert provider.closed and http_client.is_closed
        await provider.aclose()  # idempotent
        with pytest.raises(ProviderError) as caught:
            await provider.generate(request())
        assert caught.value.code == "not_configured"

    run(go())
    assert transport.calls == 1


# --- retries stay with the application ----------------------------------------------------


class FakeTime:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def test_application_retry_owns_transient_errors_end_to_end() -> None:
    transport = Transport(
        status(529, "overloaded_error"),
        status(429, "rate_limit_error", {"retry-after": "0.3"}),
        ok(message_json()),
    )
    fake = FakeTime()

    async def go():
        async with provider_for(transport) as provider:
            return await explain(context(), provider, sleep=fake.sleep, clock=fake.clock)

    outcome = run(go())
    assert outcome.status == "validated"
    assert outcome.provider_kind == "claude"
    assert (outcome.attempts, transport.calls) == (3, 3)
    assert fake.sleeps == [0.1, 0.3]  # backoff 0.1; then max(backoff 0.2, hint 0.3)
    assert outcome.usage.source == "provider"
    assert not outcome.usage.usage_complete  # the two failed attempts reported no usage


def test_permanent_error_is_not_retried_by_anyone() -> None:
    transport = Transport(status(401, "authentication_error"))
    fake = FakeTime()

    async def go():
        async with provider_for(transport) as provider:
            return await explain(context(), provider, sleep=fake.sleep, clock=fake.clock)

    with pytest.raises(ExplanationFailure) as caught:
        run(go())
    assert (caught.value.code, transport.calls, fake.sleeps) == ("auth", 1, [])
    assert SECRET not in "".join(traceback.format_exception(caught.value))
    assert UPSTREAM_SECRET not in "".join(traceback.format_exception(caught.value))


def test_timeout_is_not_retried() -> None:
    transport = Transport(raises(httpx2.ReadTimeout("slow")))
    fake = FakeTime()
    policy = ExplainPolicy(retry=RetryPolicy())

    async def go():
        async with provider_for(transport) as provider:
            return await explain(context(), provider, policy, sleep=fake.sleep, clock=fake.clock)

    with pytest.raises(ExplanationFailure) as caught:
        run(go())
    assert (caught.value.code, transport.calls) == ("timeout", 1)


def test_refusal_from_the_sdk_abstains_without_another_call() -> None:
    transport = Transport(ok(message_json(stop_reason="refusal")))

    async def go():
        async with provider_for(transport) as provider:
            return await explain(context(), provider)

    outcome = run(go())
    assert (outcome.status, outcome.reason_code, transport.calls) == (
        "abstained",
        ReasonCode.REFUSAL,
        1,
    )
    assert outcome.explanation is None


# --- streaming ----------------------------------------------------------------------------


def stream_payload(*chunks: str, stop_reason: str | None = "end_turn") -> bytes:
    return sse(
        start_event(),
        {"type": "ping"},
        *text_block_events(0, *chunks),
        *end_events(stop_reason),
    )


def stream_outcome(transport: Transport):
    async def go():
        async with provider_for(transport) as provider:
            return await stream_explanation(context(), provider)

    return run(go())


def test_stream_maps_sdk_events_and_validates_only_after_the_terminal() -> None:
    chunks = split(VALID_TEXT, 5)
    transport = Transport(sse_response(stream_payload(*chunks)))
    outcome = stream_outcome(transport)
    assert outcome.status == "validated"
    assert outcome.terminal == "stop"
    assert outcome.preview_chunks == len(chunks)
    assert outcome.usage is not None
    assert (outcome.usage.input_tokens, outcome.usage.output_tokens) == (21, 13)
    assert outcome.usage.source == "provider"
    assert transport.body()["stream"] is True
    assert transport.calls == 1


def test_stream_event_sequence_is_normalized() -> None:
    transport = Transport(sse_response(stream_payload('{"a"', ": 1}")))

    async def go():
        async with provider_for(transport) as provider:
            return await collect(provider.stream(request()))

    events = run(go())
    assert [event.type for event in events] == [
        "start",
        "usage",
        "text_delta",
        "text_delta",
        "usage",
        "stop",
    ]
    deltas = [event for event in events if isinstance(event, TextDelta)]
    assert [(d.seq, d.text) for d in deltas] == [(0, '{"a"'), (1, ": 1}")]
    assert events[-1].reason == "complete"


@pytest.mark.parametrize(
    ("stop_reason", "reason"),
    [("refusal", ReasonCode.REFUSAL), ("max_tokens", ReasonCode.INCOMPLETE)],
)
def test_stream_refusal_and_truncation_override_valid_looking_text(
    stop_reason: str, reason: ReasonCode
) -> None:
    transport = Transport(sse_response(stream_payload(VALID_TEXT, stop_reason=stop_reason)))
    outcome = stream_outcome(transport)
    assert (outcome.status, outcome.reason_code, outcome.explanation) == ("abstained", reason, None)


def test_stream_unknown_stop_reason_fails_closed() -> None:
    transport = Transport(sse_response(stream_payload(VALID_TEXT, stop_reason="pause_turn")))
    outcome = stream_outcome(transport)
    assert (outcome.status, outcome.error_code) == ("failed", "unsupported")


def test_stream_without_message_stop_is_incomplete_even_if_text_parses() -> None:
    payload = sse(start_event(), *text_block_events(0, VALID_TEXT))
    outcome = stream_outcome(Transport(sse_response(payload)))
    assert (outcome.status, outcome.reason_code, outcome.terminal) == (
        "abstained",
        ReasonCode.INCOMPLETE,
        "missing",
    )


def test_stream_usage_without_input_count_is_incomplete_usage() -> None:
    payload = sse(start_event(input_tokens=None), *text_block_events(0, VALID_TEXT), *end_events())
    outcome = stream_outcome(Transport(sse_response(payload)))
    assert outcome.status == "validated"
    assert outcome.usage is not None
    assert (outcome.usage.input_tokens, outcome.usage.output_tokens) == (None, 13)
    assert not outcome.usage_complete


def test_stream_tool_use_is_never_executed() -> None:
    payload = sse(
        start_event(),
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {
                "type": "tool_use",
                "id": "toolu_01",
                "name": "lookup_evidence",
                "input": {},
            },
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "input_json_delta", "partial_json": '{"evidence_id": "E-0'},
        },
        {"type": "content_block_stop", "index": 0},
        *end_events("tool_use"),
    )
    outcome = stream_outcome(Transport(sse_response(payload)))
    assert (outcome.status, outcome.reason_code) == ("abstained", ReasonCode.TOOL_REJECTED)


@pytest.mark.parametrize(
    "events",
    [
        [
            start_event(),
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "thinking", "thinking": "", "signature": ""},
            },
        ],
        [
            start_event(),
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
            {"type": "content_block_delta", "index": 0, "delta": {"type": "citations_delta"}},
        ],
    ],
)
def test_stream_unsupported_blocks_fail_closed(events: list[dict[str, Any]]) -> None:
    outcome = stream_outcome(Transport(sse_response(sse(*events, *end_events()))))
    assert (outcome.status, outcome.error_code) == ("failed", "unsupported")


@pytest.mark.parametrize(
    "events",
    [
        [*text_block_events(0, "x")],  # no message_start first
        [start_event(), start_event()],
        [start_event(), *text_block_events(1, "x")],  # block index skips 0
        [
            start_event(),
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
            {
                "type": "content_block_delta",
                "index": 3,
                "delta": {"type": "text_delta", "text": "x"},
            },
        ],
        [
            start_event(),
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
            *end_events(),  # message_stop while a block is still open
        ],
    ],
)
def test_stream_out_of_order_events_are_bad_responses(events: list[dict[str, Any]]) -> None:
    outcome = stream_outcome(Transport(sse_response(sse(*events))))
    assert (outcome.status, outcome.error_code) == ("failed", "bad_response")


def test_stream_error_event_after_partial_output_is_not_retryable() -> None:
    error_event = {
        "type": "error",
        "error": {"type": "overloaded_error", "message": UPSTREAM_SECRET},
    }
    payload = sse(start_event(), *text_block_events(0, VALID_TEXT[:10])[:2], error_event)
    transport = Transport(sse_response(payload))

    async def go():
        async with provider_for(transport) as provider:
            events = provider.stream(request())
            collected = []
            with pytest.raises(ProviderError) as caught:
                async for event in events:
                    collected.append(event)
            return collected, caught.value

    collected, error = run(go())
    assert [event.type for event in collected] == ["start", "usage", "text_delta"]
    assert (error.code, error.retryable) == ("overloaded", False)
    assert_safe(error)
    assert transport.calls == 1


def test_stream_http_error_before_output_maps_safely() -> None:
    transport = Transport(status(529, "overloaded_error"))
    outcome = stream_outcome(transport)
    assert (outcome.status, outcome.error_code, outcome.preview_chunks) == (
        "failed",
        "overloaded",
        0,
    )
    assert transport.calls == 1


class BlockingBody:
    """A response body that sends a first SSE chunk, then waits forever. Records closing."""

    def __init__(self, first: bytes) -> None:
        self.first = first
        self.closed = 0
        self.sent = asyncio.Event()

    async def chunks(self) -> AsyncIterator[bytes]:
        try:
            yield self.first
            self.sent.set()
            await asyncio.Event().wait()
        finally:
            self.closed += 1

    def handler(self, _request: httpx2.Request) -> httpx2.Response:
        headers = {"content-type": "text/event-stream"}
        return httpx2.Response(200, content=self.chunks(), headers=headers)


@pytest.fixture
def sdk_stream_closes(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Counts calls of the SDK's `AsyncStream.close`, which releases the HTTP response."""
    from anthropic import AsyncStream

    closes: list[int] = []
    original = AsyncStream.close

    async def counting_close(self: Any) -> None:
        closes.append(1)
        await original(self)

    monkeypatch.setattr(AsyncStream, "close", counting_close)
    return closes


def test_stream_cancellation_closes_the_sdk_response(sdk_stream_closes: list[int]) -> None:
    body = BlockingBody(sse(start_event(), *text_block_events(0, '{"summary"')[:2]))
    transport = Transport(body.handler)
    previews: list[Any] = []

    async def go() -> None:
        async with provider_for(transport) as provider:
            task = asyncio.create_task(
                stream_explanation(context(), provider, on_preview=previews.append)
            )
            await body.sent.wait()
            for _ in range(5):
                await asyncio.sleep(0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    run(go())
    assert len(previews) == 1
    assert body.closed == 1
    assert len(sdk_stream_closes) == 1


def test_stream_deadline_closes_a_stalled_response(sdk_stream_closes: list[int]) -> None:
    from agentic_ai_lab.models.stream import StreamPolicy, collect_stream

    body = BlockingBody(sse(start_event()))
    transport = Transport(body.handler)

    async def go():
        async with provider_for(transport) as provider:
            events = provider.stream(request())
            return await collect_stream(
                events, context=context(), policy=StreamPolicy(deadline_s=0.05)
            )

    outcome = run(go())
    assert (outcome.status, outcome.error_code) == ("failed", "timeout")
    assert body.closed == 1
    assert len(sdk_stream_closes) == 1


def test_stream_error_events_are_only_codes() -> None:
    assert StreamError(code="unsupported").model_dump() == {"type": "error", "code": "unsupported"}


# --- no implicit live call ----------------------------------------------------------------


def test_importing_the_adapter_does_not_import_the_sdk_or_read_a_key() -> None:
    script = (
        "import os, socket, sys\n"
        "def blocked(*a, **k): raise SystemExit('network used')\n"
        "socket.socket.connect = blocked\n"
        "socket.create_connection = blocked\n"
        "socket.getaddrinfo = blocked\n"
        "import agentic_ai_lab.models.claude_provider as cp\n"
        "assert 'anthropic' not in sys.modules\n"
        "from agentic_ai_lab.api.main import create_app\n"
        "from agentic_ai_lab.api.settings import Settings\n"
        "create_app(Settings.from_env(), enable_explain=True)\n"
        "assert 'anthropic' not in sys.modules\n"
        "print('ok')\n"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")}
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        env=env,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "ok"


def test_no_committed_file_contains_a_real_looking_key() -> None:
    needle = "sk-" + "ant-"
    roots = [REPO_ROOT / "src", REPO_ROOT / "tests", REPO_ROOT / "fixtures", REPO_ROOT / "labs"]
    for root in roots:
        for path in Path(root).rglob("*"):
            if path.is_file() and path.suffix in {".py", ".json", ".md", ".csv", ".toml"}:
                assert needle not in path.read_text(encoding="utf-8", errors="ignore"), path
