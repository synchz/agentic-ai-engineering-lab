"""D02: an optional adapter from the provider contract to the official Claude Messages SDK.

Nothing in the default lab uses this module: the demo, the tests of the other modules and
`POST /explain` all run on `MockProvider`. The adapter exists to show how a real SDK maps
onto the contract in `provider.py`, and its tests run offline against SDK-shaped JSON served
by an in-memory `httpx2.MockTransport` (the HTTP library the pinned SDK uses).

Rules this adapter follows:

- Importing this module does not import the SDK, read the environment or open a socket. The
  SDK is imported when a `ClaudeProvider` is constructed.
- Configuration is explicit. `ClaudeConfig(api_key, model, timeout_s)` is built by the
  caller; only `ClaudeConfig.from_env()` reads environment variables, and only when called.
  A missing or blank value raises `ProviderError("not_configured")` before any client
  exists. The key never appears in `repr`, `str`, logs, errors or exception chains.
- The SDK client gets `max_retries=0` and an explicit timeout, so the application's
  `call_with_retry` is the only retry owner. The base URL is fixed, so an environment
  variable cannot redirect requests (and the key) elsewhere.
- `end_turn` becomes `complete` only after every content block is a known, valid block.
  `refusal` stays a refusal even when the text looks fine; `max_tokens` and
  `model_context_window_exceeded` become `incomplete`; `tool_use` becomes a tool request;
  `stop_sequence`, `pause_turn`, a missing or an unknown stop reason become `unsupported`.
- Every SDK exception becomes a `ProviderError` with a fixed code. The `ProviderError` is
  raised outside the `except` block, so neither `__cause__` nor `__context__` points at the
  SDK exception (whose text can contain hosts, bodies or request details).

Mapping consulted against the installed `anthropic==2.23.0` package (`types/stop_reason.py`,
`types/raw_message_stream_event.py`, `_exceptions.py`, `_client.py`).
"""

from __future__ import annotations

import logging
import math
import os
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

from pydantic import ValidationError

from agentic_ai_lab.models.provider import (
    MAX_BLOCK_CHARS,
    MAX_RETRY_HINT_S,
    ProviderError,
    ProviderErrorCode,
    ProviderRequest,
    ProviderResult,
    StopReason,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
    Usage,
)
from agentic_ai_lab.models.stream import (
    StreamError,
    StreamEvent,
    StreamStart,
    StreamStop,
    TextDelta,
    UsageUpdate,
)

if TYPE_CHECKING:
    import httpx2
    from anthropic import AsyncAnthropic

SDK_PACKAGE: Final = "anthropic"
SDK_VERSION: Final = "2.23.0"
API_BASE_URL: Final = "https://api.anthropic.com"
MAX_TIMEOUT_S: Final = 10.0
"""Per-call timeout ceiling from the Week 04 brief (10 seconds)."""

ENV_API_KEY: Final = "ANTHROPIC_API_KEY"
ENV_MODEL: Final = "LAB_CLAUDE_MODEL"
ENV_TIMEOUT: Final = "LAB_CLAUDE_TIMEOUT_S"

STOP_REASON_MAP: Final[Mapping[str, StopReason]] = {
    "end_turn": "complete",
    "tool_use": "tool_use",
    "refusal": "refusal",
    "max_tokens": "incomplete",
    "model_context_window_exceeded": "incomplete",
    # "stop_sequence" (this adapter never sends stop sequences) and "pause_turn" (a turn
    # the caller would have to resume) are deliberately absent: they map to "unsupported".
}

_MODEL_CHARS: Final = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._:@/-"
)


def _not_configured() -> ProviderError:
    return ProviderError("not_configured")


@dataclass(frozen=True, slots=True)
class ClaudeConfig:
    """Explicit settings for the optional Claude adapter. Validated on construction.

    `model` is required and is never guessed. `timeout_s` must be in (0, 10]. Any problem
    raises `ProviderError("not_configured")`, whose message never contains the values.
    """

    api_key: str = field(repr=False)
    model: str
    timeout_s: float = MAX_TIMEOUT_S

    def __post_init__(self) -> None:
        key = self.api_key
        if (
            not isinstance(key, str)
            or not key.strip()
            or len(key) > 512
            or any(ch.isspace() or not ch.isprintable() for ch in key)
        ):
            raise _not_configured()
        model = self.model
        if (
            not isinstance(model, str)
            or not 1 <= len(model) <= 128
            or not set(model) <= _MODEL_CHARS
        ):
            raise _not_configured()
        timeout = self.timeout_s
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, int | float)
            or not math.isfinite(timeout)
            or not 0 < timeout <= MAX_TIMEOUT_S
        ):
            raise _not_configured()
        object.__setattr__(self, "timeout_s", float(timeout))

    def __repr__(self) -> str:
        return f"ClaudeConfig(api_key='***', model={self.model!r}, timeout_s={self.timeout_s})"

    __str__ = __repr__

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> ClaudeConfig:
        """Read `ANTHROPIC_API_KEY`, `LAB_CLAUDE_MODEL` and `LAB_CLAUDE_TIMEOUT_S`.

        This is the only place the adapter reads the environment, and only when a caller
        explicitly selects the Claude adapter. The mock path never calls it.
        """
        env = os.environ if environ is None else environ
        raw_timeout = env.get(ENV_TIMEOUT)
        timeout: float | None = MAX_TIMEOUT_S
        if raw_timeout is not None:
            try:
                timeout = float(raw_timeout)
            except ValueError:
                timeout = None
        if timeout is None:
            raise _not_configured()  # raised outside `except`: no chained input text
        return cls(
            api_key=env.get(ENV_API_KEY, ""), model=env.get(ENV_MODEL, ""), timeout_s=timeout
        )


# --- request mapping ---------------------------------------------------------------------


def to_sdk_params(request: ProviderRequest) -> dict[str, Any]:
    """Translate a `ProviderRequest` into keyword arguments for `messages.create`.

    The system instruction stays separate from the messages, block order is preserved, and
    a tool result is sent as the `tool_result` block that answers its `tool_use`.
    """
    messages: list[dict[str, Any]] = []
    for message in request.messages:
        blocks: list[dict[str, Any]] = []
        for block in message.content:
            match block:
                case TextBlock(text=text):
                    blocks.append({"type": "text", "text": text})
                case ToolUseBlock(id=block_id, name=name, arguments=arguments):
                    blocks.append(
                        {"type": "tool_use", "id": block_id, "name": name, "input": dict(arguments)}
                    )
                case ToolResultBlock(tool_use_id=tool_use_id, data=data, is_error=is_error):
                    blocks.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": tool_use_id,
                            "content": data,
                            "is_error": is_error,
                        }
                    )
                case _:  # pragma: no cover - ContentBlock is a closed union
                    raise ProviderError("invalid_request")
        messages.append({"role": message.role, "content": blocks})
    params: dict[str, Any] = {
        "model": request.model,
        "max_tokens": request.max_tokens,
        "system": request.system,
        "messages": messages,
    }
    if request.tools:
        params["tools"] = [
            {"name": t.name, "description": t.description, "input_schema": dict(t.input_schema)}
            for t in request.tools
        ]
    return params


# --- response mapping --------------------------------------------------------------------


def _count(value: object) -> int | None:
    """A token count as reported, or None. Never coerces, never invents a zero."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def map_usage(usage: object) -> Usage:
    """SDK usage -> contract usage. Missing or malformed counts stay unknown (`None`)."""
    return Usage(
        input_tokens=_count(getattr(usage, "input_tokens", None)),
        output_tokens=_count(getattr(usage, "output_tokens", None)),
        source="provider",
        cache_creation_input_tokens=_count(getattr(usage, "cache_creation_input_tokens", None)),
        cache_read_input_tokens=_count(getattr(usage, "cache_read_input_tokens", None)),
    )


def map_stop_reason(value: object) -> StopReason:
    """Normalized stop reason. Missing or unknown values are `unsupported`, never complete."""
    if isinstance(value, str):
        return STOP_REASON_MAP.get(value, "unsupported")
    return "unsupported"


def _request_id(value: object) -> str | None:
    if isinstance(value, str) and 1 <= len(value) <= 64:
        if all(ch.isascii() and (ch.isalnum() or ch in "_-") for ch in value):
            return value
    return None


def map_message(message: object, *, model: str) -> ProviderResult:
    """Translate an SDK `Message` into a `ProviderResult`, failing closed.

    Raises `ProviderError("unsupported")` for a content block this lab does not handle
    (thinking, server tools, citations...) and `ProviderError("bad_response")` for a reply
    whose blocks or stop reason do not fit together.
    """
    stop = map_stop_reason(getattr(message, "stop_reason", None))
    raw_blocks = getattr(message, "content", None)
    if not isinstance(raw_blocks, list):
        raise ProviderError("bad_response")
    blocks: list[TextBlock | ToolUseBlock] = []
    try:
        for raw in raw_blocks:
            kind = getattr(raw, "type", None)
            if kind == "text":
                text = getattr(raw, "text", None)
                if not isinstance(text, str):
                    raise ProviderError("bad_response")
                if text:  # an empty text block carries nothing; it is not kept
                    blocks.append(TextBlock(text=text))
            elif kind == "tool_use":
                arguments = getattr(raw, "input", None)
                if not isinstance(arguments, dict):
                    raise ProviderError("bad_response")
                blocks.append(
                    ToolUseBlock(
                        id=getattr(raw, "id", None),  # type: ignore[arg-type]
                        name=getattr(raw, "name", None),  # type: ignore[arg-type]
                        arguments=arguments,
                    )
                )
            else:
                raise ProviderError("unsupported")
        if stop in ("refusal", "incomplete", "unsupported"):
            # Not a usable answer whatever it contains: keep text only, never a tool request.
            blocks = [block for block in blocks if isinstance(block, TextBlock)]
        return ProviderResult(
            content=tuple(blocks),
            stop_reason=stop,
            usage=map_usage(getattr(message, "usage", None)),
            model=model,
            request_id=_request_id(getattr(message, "id", None)),
        )
    except ValidationError:
        pass
    raise ProviderError("bad_response")


# --- error mapping -----------------------------------------------------------------------


def _retry_hint(headers: object) -> tuple[bool, float | None]:
    """(usable, seconds) from `retry-after-ms` / `retry-after`. Dates are not parsed.

    A hint that is present but unparseable or longer than 60 s makes the error not
    retryable: retrying earlier than the provider asked is never allowed.
    """
    get = getattr(headers, "get", None)
    if get is None:
        return True, None
    for name, scale in (("retry-after-ms", 0.001), ("retry-after", 1.0)):
        raw = get(name)
        if raw is None:
            continue
        try:
            seconds = float(raw) * scale
        except (TypeError, ValueError):
            return False, None
        if not math.isfinite(seconds) or not 0 < seconds <= MAX_RETRY_HINT_S:
            return False, None
        return True, seconds
    return True, None


def map_sdk_error(error: BaseException, *, output_started: bool = False) -> ProviderError:
    """Translate an exception from the pinned SDK into a safe `ProviderError`.

    Uses the SDK's classes and HTTP status codes, never its message text. Only 429, 503,
    529 and a connection that failed before the request was sent are retryable, and only
    when no output has been received and the provider did not send `x-should-retry: false`.
    Timeouts, 500/502 and unknown failures are not retried, because the request may already
    have been processed.
    """
    import anthropic
    import httpx2

    code: ProviderErrorCode
    retryable = False
    hint: float | None = None
    if isinstance(error, anthropic.APITimeoutError):
        code = "timeout"
    elif isinstance(error, anthropic.APIConnectionError):
        code = "unavailable"
        retryable = isinstance(error.__cause__, httpx2.ConnectError)
    elif isinstance(error, anthropic.APIResponseValidationError):
        code = "bad_response"
    elif isinstance(error, anthropic.APIStatusError):
        status = error.status_code
        headers = getattr(error.response, "headers", None)
        error_type = error.type if isinstance(error.type, str) else None
        if status in (401, 402, 403):
            code = "auth"
        elif status == 429 or error_type == "rate_limit_error":
            code = "rate_limited"
            retryable = True
        elif status == 529 or error_type == "overloaded_error":
            code = "overloaded"
            retryable = True
        elif status == 503:
            code = "unavailable"
            retryable = True
        elif status in (408, 504):
            code = "timeout"
        elif 400 <= status < 500:
            code = "invalid_request"
        elif status >= 500 or error_type == "api_error":
            code = "unavailable"
        else:
            code = "bad_response"  # an error event inside a 200 stream with an unknown type
        if retryable:
            should_retry = headers.get("x-should-retry") if headers is not None else None
            usable, hint = _retry_hint(headers)
            if should_retry == "false" or not usable:
                retryable, hint = False, None
    elif isinstance(error, anthropic.CredentialsError):
        code = "not_configured"
    else:
        code = "bad_response"
    if output_started:
        retryable, hint = False, None
    return ProviderError(code, retryable=retryable, retry_after_s=hint if retryable else None)


# --- logging -----------------------------------------------------------------------------

SDK_LOGGERS: Final = ("anthropic", "httpx2")


def _quiet_sdk_logging() -> None:
    """Cap the SDK and HTTP library loggers at WARNING.

    At DEBUG level the SDK logs the full request options, including the prompt and evidence
    text (`ANTHROPIC_LOG=debug` turns this on). The key itself is masked by the SDK, but the
    Week 04 rule is that raw prompts are not logged either, so the adapter suppresses those
    records. Child loggers without their own level inherit this cap.
    """
    for name in SDK_LOGGERS:
        sdk_logger = logging.getLogger(name)
        if sdk_logger.getEffectiveLevel() < logging.WARNING:
            sdk_logger.setLevel(logging.WARNING)
    for name, item in list(logging.root.manager.loggerDict.items()):
        if (
            isinstance(item, logging.Logger)
            and name.startswith(tuple(f"{n}." for n in SDK_LOGGERS))
            and logging.NOTSET < item.level < logging.WARNING
        ):
            item.setLevel(logging.WARNING)


# --- the provider ------------------------------------------------------------------------


class ClaudeProvider:
    """`Provider` implementation over `anthropic.AsyncAnthropic` (optional, never default).

    Pass `http_client` (an `httpx2.AsyncClient`, for example with an `httpx2.MockTransport`)
    to keep tests offline, or `client` to inject a prepared SDK client. Use it as an async
    context manager, or call `aclose()`, to release the HTTP client.
    """

    def __init__(
        self,
        config: ClaudeConfig,
        *,
        http_client: httpx2.AsyncClient | None = None,
        client: AsyncAnthropic | None = None,
    ) -> None:
        if not isinstance(config, ClaudeConfig):
            raise _not_configured()
        from anthropic import AsyncAnthropic

        self._config = config
        self._closed = False
        if client is not None:
            if http_client is not None:
                raise ValueError("pass either client or http_client, not both")
            if client.max_retries != 0:
                raise ValueError("the injected SDK client must use max_retries=0")
            self._client = client
        else:
            self._client = AsyncAnthropic(
                api_key=config.api_key,
                base_url=API_BASE_URL,
                timeout=config.timeout_s,
                max_retries=0,
                http_client=http_client,
                open_telemetry=False,  # no spans, so no request content in traces
            )
        _quiet_sdk_logging()

    @property
    def kind(self) -> str:
        return "claude"

    @property
    def model(self) -> str:
        return self._config.model

    @property
    def closed(self) -> bool:
        return self._closed

    def __repr__(self) -> str:
        return f"ClaudeProvider(model={self.model!r}, timeout_s={self._config.timeout_s})"

    async def aclose(self) -> None:
        """Close the SDK client and its HTTP client. Safe to call more than once."""
        if not self._closed:
            self._closed = True
            await self._client.close()

    async def __aenter__(self) -> ClaudeProvider:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    def _params(self, request: ProviderRequest) -> dict[str, Any]:
        if self._closed:
            raise _not_configured()
        if not isinstance(request, ProviderRequest) or request.model != self._config.model:
            raise ProviderError("invalid_request")  # the adapter never switches models
        return to_sdk_params(request)

    async def generate(self, request: ProviderRequest) -> ProviderResult:
        params = self._params(request)
        failure: ProviderError | None = None
        message: object = None
        try:
            message = await self._client.messages.create(**params, timeout=self._config.timeout_s)
        except Exception as error:  # every SDK failure is normalized
            failure = map_sdk_error(error)
        if failure is not None:
            raise failure  # raised outside `except`: no SDK exception in the chain
        return map_message(message, model=self._config.model)

    def stream(self, request: ProviderRequest) -> AsyncIterator[StreamEvent]:
        """Stream normalized events. The request is checked now; the call starts lazily.

        Only text blocks become `text_delta` events. A `tool_use` block is tracked but its
        argument fragments are dropped and never executed; any other block or delta type
        ends the stream with `error(unsupported)`. Errors raised while iterating are
        `ProviderError`s with no SDK exception attached. The SDK stream (and its HTTP
        response) is closed in `finally`, including on cancellation.
        """
        params = self._params(request)
        return self._stream(params)

    async def _stream(self, params: dict[str, Any]) -> AsyncIterator[StreamEvent]:
        sdk_stream: Any = None
        failure: ProviderError | None = None
        try:
            try:
                sdk_stream = await self._client.messages.create(
                    **params, stream=True, timeout=self._config.timeout_s
                )
            except Exception as error:
                failure = map_sdk_error(error)
            if failure is not None:
                raise failure

            seq = 0
            input_tokens: int | None = None
            output_tokens: int | None = None
            stop: StopReason | None = None
            open_index: int | None = None
            open_kind: str | None = None
            next_index = 0
            started = False
            events = aiter(sdk_stream)
            while True:
                try:
                    event = await anext(events)
                except StopAsyncIteration:
                    break
                except Exception as error:
                    failure = map_sdk_error(error, output_started=True)
                if failure is not None:
                    raise failure
                kind = getattr(event, "type", None)
                if kind == "message_start":
                    if started:
                        yield StreamError(code="bad_response")
                        return
                    started = True
                    usage = map_usage(getattr(getattr(event, "message", None), "usage", None))
                    input_tokens, output_tokens = usage.input_tokens, usage.output_tokens
                    yield StreamStart(model=self._config.model)
                    yield UsageUpdate(usage=usage)
                elif not started:
                    yield StreamError(code="bad_response")
                    return
                elif kind == "content_block_start":
                    index = getattr(event, "index", None)
                    block_kind = getattr(getattr(event, "content_block", None), "type", None)
                    if open_index is not None or index != next_index:
                        yield StreamError(code="bad_response")
                        return
                    if block_kind not in ("text", "tool_use"):
                        yield StreamError(code="unsupported")
                        return
                    open_index, open_kind = index, block_kind
                    next_index += 1
                elif kind == "content_block_delta":
                    if getattr(event, "index", None) != open_index:
                        yield StreamError(code="bad_response")
                        return
                    delta = getattr(event, "delta", None)
                    delta_kind = getattr(delta, "type", None)
                    if open_kind == "text" and delta_kind == "text_delta":
                        text = getattr(delta, "text", None)
                        if not isinstance(text, str) or len(text) > MAX_BLOCK_CHARS:
                            yield StreamError(code="bad_response")
                            return
                        if text:
                            yield TextDelta(seq=seq, text=text)
                            seq += 1
                    elif open_kind == "tool_use" and delta_kind == "input_json_delta":
                        continue  # tool arguments are never assembled or run on this path
                    else:
                        yield StreamError(code="unsupported")
                        return
                elif kind == "content_block_stop":
                    if getattr(event, "index", None) != open_index:
                        yield StreamError(code="bad_response")
                        return
                    open_index, open_kind = None, None
                elif kind == "message_delta":
                    stop = map_stop_reason(
                        getattr(getattr(event, "delta", None), "stop_reason", None)
                    )
                    snapshot = getattr(event, "usage", None)
                    # Cumulative snapshots: a later value replaces an earlier one.
                    reported_in = _count(getattr(snapshot, "input_tokens", None))
                    reported_out = _count(getattr(snapshot, "output_tokens", None))
                    input_tokens = reported_in if reported_in is not None else input_tokens
                    output_tokens = reported_out if reported_out is not None else output_tokens
                    yield UsageUpdate(
                        usage=Usage(
                            input_tokens=input_tokens,
                            output_tokens=output_tokens,
                            source="provider",
                        )
                    )
                elif kind == "message_stop":
                    if open_index is not None:
                        yield StreamError(code="bad_response")
                        return
                    yield StreamStop(
                        reason=stop or "unsupported",
                        usage=Usage(
                            input_tokens=input_tokens,
                            output_tokens=output_tokens,
                            source="provider",
                        ),
                    )
                    return
                else:
                    yield StreamError(code="unsupported")
                    return
            # The SDK stream ended without message_stop: no terminal event is produced, so
            # the collector treats the reply as incomplete.
        finally:
            if sdk_stream is not None:
                await sdk_stream.close()
