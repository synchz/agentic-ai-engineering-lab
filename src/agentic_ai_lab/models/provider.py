"""D01: a typed, provider-independent contract for one model call.

The application builds an immutable `ProviderRequest`, a provider turns it into one
`ProviderResult` (or a stream of events, see `stream.py`), and anything that goes wrong in
transport becomes a `ProviderError` with a fixed, safe message. Nothing here knows about a
specific vendor, reads the environment, opens a file or uses the network.

A successful `ProviderResult` only means the transport worked and the reply has a known
shape. Whether the reply is a valid explanation is decided later, by `structured.py`.
"""

from __future__ import annotations

import math
from collections.abc import AsyncIterator, Sequence
from typing import TYPE_CHECKING, Annotated, Final, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, JsonValue, StringConstraints, model_validator

if TYPE_CHECKING:
    from agentic_ai_lab.models.stream import StreamEvent

_STRICT = ConfigDict(strict=True, extra="forbid", frozen=True)

MOCK_MODEL_ID: Final = "mock-v1"
# Teaching limits from the Week 04 brief, enforced the same way for every provider.
MAX_OUTPUT_TOKENS: Final = 512
MAX_SYSTEM_CHARS: Final = 16_384
MAX_BLOCK_CHARS: Final = 65_536
MAX_MESSAGES: Final = 8
MAX_BLOCKS_PER_MESSAGE: Final = 8
MAX_TOOLS: Final = 4
MAX_RETRY_HINT_S: Final = 60.0

Role = Literal["user", "assistant"]
StopReason = Literal["complete", "tool_use", "refusal", "incomplete", "unsupported"]
"""Normalized terminal outcomes. A missing or unknown provider value is never `complete`."""

NonBlank = Annotated[str, StringConstraints(min_length=1, max_length=256, pattern=r"\S")]
ToolName = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,63}$")]
BlockId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,64}$")]
BlockText = Annotated[str, StringConstraints(min_length=1, max_length=MAX_BLOCK_CHARS)]


class TextBlock(BaseModel):
    """Plain text, in the order the provider produced it."""

    model_config = _STRICT

    type: Literal["text"] = "text"
    text: BlockText


class ToolUseBlock(BaseModel):
    """The model asks the application to run a tool. A request, never a permission."""

    model_config = _STRICT

    type: Literal["tool_use"] = "tool_use"
    id: BlockId
    name: ToolName
    arguments: dict[str, JsonValue]


class ToolResultBlock(BaseModel):
    """The application's answer to one earlier `tool_use`, matched by `tool_use_id`."""

    model_config = _STRICT

    type: Literal["tool_result"] = "tool_result"
    tool_use_id: BlockId
    data: BlockText
    is_error: bool = False


ContentBlock = Annotated[TextBlock | ToolUseBlock | ToolResultBlock, Field(discriminator="type")]
ResultBlock = Annotated[TextBlock | ToolUseBlock, Field(discriminator="type")]


class Message(BaseModel):
    """One turn of the conversation. The system instruction is not a message."""

    model_config = _STRICT

    role: Role
    content: Annotated[
        tuple[ContentBlock, ...], Field(min_length=1, max_length=MAX_BLOCKS_PER_MESSAGE)
    ]

    @model_validator(mode="after")
    def _blocks_fit_role(self) -> Message:
        for block in self.content:
            if isinstance(block, ToolUseBlock) and self.role != "assistant":
                raise ValueError("tool_use blocks belong to assistant messages")
            if isinstance(block, ToolResultBlock) and self.role != "user":
                raise ValueError("tool_result blocks belong to user messages")
        return self


class ToolSpec(BaseModel):
    """A tool the application offers. `input_schema` is the JSON Schema of its arguments."""

    model_config = _STRICT

    name: ToolName
    description: NonBlank
    input_schema: dict[str, JsonValue]


class ProviderRequest(BaseModel):
    """Everything one model call needs. It never carries a credential or a base URL.

    `model` comes from server configuration, never from an HTTP caller. `messages` must
    start and end with a user turn and alternate roles, and every `tool_result` must answer
    a `tool_use` from the assistant turn right before it.
    """

    model_config = _STRICT

    system: Annotated[
        str, StringConstraints(min_length=1, max_length=MAX_SYSTEM_CHARS, pattern=r"\S")
    ]
    messages: Annotated[tuple[Message, ...], Field(min_length=1, max_length=MAX_MESSAGES)]
    model: NonBlank
    max_tokens: Annotated[int, Field(ge=1, le=MAX_OUTPUT_TOKENS)]
    prompt_version: NonBlank
    tools: Annotated[tuple[ToolSpec, ...], Field(max_length=MAX_TOOLS)] = ()

    @model_validator(mode="after")
    def _conversation_is_well_formed(self) -> ProviderRequest:
        if self.messages[0].role != "user" or self.messages[-1].role != "user":
            raise ValueError("messages must start and end with a user turn")
        tool_names = [tool.name for tool in self.tools]
        if len(set(tool_names)) != len(tool_names):
            raise ValueError("tool names must be unique")
        seen_ids: set[str] = set()
        for index, message in enumerate(self.messages):
            if index and message.role == self.messages[index - 1].role:
                raise ValueError("message roles must alternate")
            requested = _tool_use_ids(message)
            if requested & seen_ids or len(requested) != _count(message, ToolUseBlock):
                raise ValueError("tool_use ids must be unique")
            seen_ids |= requested
            for block in message.content:
                if isinstance(block, ToolUseBlock) and block.name not in tool_names:
                    raise ValueError("tool_use names a tool the request does not declare")
            answered = {b.tool_use_id for b in message.content if isinstance(b, ToolResultBlock)}
            previous = _tool_use_ids(self.messages[index - 1]) if index else set()
            if answered and answered != previous:
                raise ValueError("tool_result must answer the previous assistant tool_use")
            if requested:
                following = self.messages[index + 1] if index + 1 < len(self.messages) else None
                given = (
                    {b.tool_use_id for b in following.content if isinstance(b, ToolResultBlock)}
                    if following
                    else set()
                )
                if given != requested:
                    raise ValueError("every tool_use needs a tool_result in the next turn")
        return self


def _tool_use_ids(message: Message) -> set[str]:
    return {block.id for block in message.content if isinstance(block, ToolUseBlock)}


def _count(message: Message, kind: type[BaseModel]) -> int:
    return sum(isinstance(block, kind) for block in message.content)


TokenCount = Annotated[int, Field(ge=0)]


class Usage(BaseModel):
    """Token accounting for one call, as reported. Not money, not confidence.

    A count the provider did not report is `None`, never 0. `source` says who reported it:
    `mock` counts are written into fixtures by hand and measure nothing.
    """

    model_config = _STRICT

    input_tokens: TokenCount | None
    output_tokens: TokenCount | None
    source: Literal["mock", "provider"]
    cache_creation_input_tokens: TokenCount | None = None
    cache_read_input_tokens: TokenCount | None = None

    @property
    def complete(self) -> bool:
        return self.input_tokens is not None and self.output_tokens is not None


class UsageSummary(BaseModel):
    """Known usage added up over every provider call of one operation.

    `usage_complete` is False when any call's input or output count is unknown, including a
    call that failed before reporting usage. Sums cover known counts only; `None` means no
    call reported that count at all.
    """

    model_config = _STRICT

    source: Literal["mock", "provider", "mixed", "none"]
    provider_calls: TokenCount
    input_tokens: TokenCount | None
    output_tokens: TokenCount | None
    usage_complete: bool


def summarize_usage(usages: Sequence[Usage | None]) -> UsageSummary:
    """Add up usage once per provider call. `None` stands for a call with unknown usage."""
    known = [usage for usage in usages if usage is not None]
    sources = {usage.source for usage in known}
    source: Literal["mock", "provider", "mixed", "none"]
    if not sources:
        source = "none"
    elif len(sources) == 1:
        source = "mock" if "mock" in sources else "provider"
    else:
        source = "mixed"
    inputs = [u.input_tokens for u in known if u.input_tokens is not None]
    outputs = [u.output_tokens for u in known if u.output_tokens is not None]
    if not usages:
        return UsageSummary(
            source="none", provider_calls=0, input_tokens=0, output_tokens=0, usage_complete=True
        )
    return UsageSummary(
        source=source,
        provider_calls=len(usages),
        input_tokens=sum(inputs) if inputs else None,
        output_tokens=sum(outputs) if outputs else None,
        usage_complete=len(known) == len(usages) and all(u.complete for u in known),
    )


class ProviderResult(BaseModel):
    """One finished reply: ordered content blocks, a normalized stop reason and usage.

    `tool_use` blocks may only appear when the stop reason is `tool_use`, and a `tool_use`
    stop must contain at least one. Any other mix is a malformed reply.
    """

    model_config = _STRICT

    content: Annotated[tuple[ResultBlock, ...], Field(max_length=MAX_BLOCKS_PER_MESSAGE)]
    stop_reason: StopReason
    usage: Usage
    model: NonBlank
    request_id: BlockId | None = None

    @model_validator(mode="after")
    def _stop_matches_blocks(self) -> ProviderResult:
        has_tool = any(isinstance(block, ToolUseBlock) for block in self.content)
        if self.stop_reason == "tool_use" and not has_tool:
            raise ValueError("a tool_use stop needs a tool_use block")
        if has_tool and self.stop_reason != "tool_use":
            raise ValueError("tool_use blocks need a tool_use stop")
        return self

    @property
    def text(self) -> str:
        """All text blocks joined in order. Tool blocks are not text."""
        return "".join(block.text for block in self.content if isinstance(block, TextBlock))


ProviderErrorCode = Literal[
    "not_configured",
    "auth",
    "invalid_request",
    "rate_limited",
    "overloaded",
    "unavailable",
    "timeout",
    "bad_response",
    "unsupported",
]

PROVIDER_ERROR_MESSAGES: Final[dict[str, str]] = {
    "not_configured": "the model provider is not configured",
    "auth": "the model provider rejected the server credentials",
    "invalid_request": "the model provider rejected the request",
    "rate_limited": "the model provider is rate limiting requests",
    "overloaded": "the model provider is overloaded",
    "unavailable": "the model provider is unavailable",
    "timeout": "the model provider did not answer in time",
    "bad_response": "the model provider answered with a malformed response",
    "unsupported": "the model provider returned an unsupported outcome",
}

RETRYABLE_CODES: Final = frozenset({"rate_limited", "overloaded", "unavailable"})


class ProviderError(Exception):
    """A transport or provider failure with a fixed, safe message.

    The message comes from `PROVIDER_ERROR_MESSAGES`, never from upstream text, so it can be
    logged and returned safely. Only rate limiting, overload and unavailability may be
    retryable. A timeout is not retryable by default, because the provider may already have
    processed (and billed) the request. Configuration and authentication errors are always
    permanent. `retry_after_s` is the provider's wait hint, finite and at most 60 seconds.
    """

    def __init__(
        self,
        code: ProviderErrorCode,
        *,
        retryable: bool | None = None,
        retry_after_s: float | None = None,
    ) -> None:
        if code not in PROVIDER_ERROR_MESSAGES:
            raise ValueError("unknown provider error code")
        if retryable is None:
            retryable = code in RETRYABLE_CODES
        if retryable and code not in RETRYABLE_CODES:
            raise ValueError(f"{code} errors are never retryable")
        if retry_after_s is not None and (
            isinstance(retry_after_s, bool)
            or not isinstance(retry_after_s, int | float)
            or not math.isfinite(retry_after_s)
            or not 0 < retry_after_s <= MAX_RETRY_HINT_S
        ):
            raise ValueError("retry_after_s must be a finite number in (0, 60]")
        super().__init__(PROVIDER_ERROR_MESSAGES[code])
        self.code: ProviderErrorCode = code
        self.retryable = retryable
        self.retry_after_s = None if retry_after_s is None else float(retry_after_s)

    @property
    def message(self) -> str:
        return PROVIDER_ERROR_MESSAGES[self.code]

    def __repr__(self) -> str:
        return (
            f"ProviderError(code={self.code!r}, retryable={self.retryable}, "
            f"retry_after_s={self.retry_after_s})"
        )


@runtime_checkable
class Provider(Protocol):
    """What the application needs from any model provider.

    `generate` returns one finished result or raises `ProviderError`. `stream` returns an
    async iterator of normalized events (see `stream.py`); the caller must close it. Neither
    may change the request, and a provider owns no application facts.
    """

    @property
    def kind(self) -> str: ...

    @property
    def model(self) -> str: ...

    async def generate(self, request: ProviderRequest) -> ProviderResult: ...

    def stream(self, request: ProviderRequest) -> AsyncIterator[StreamEvent]: ...
