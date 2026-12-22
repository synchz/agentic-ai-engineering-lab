"""D04: normalized stream events and safe assembly of a streamed reply.

A provider streams a reply as ordered events: one `start`, numbered `text_delta` chunks,
optional `usage` snapshots and exactly one terminal event, `stop` or `error`. Text that has
arrived before the terminal event is only a preview: it may be cut off, refused or wrong,
so it is never parsed as the final answer.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agentic_ai_lab.models.prompts import PromptVariant, build_prompt
from agentic_ai_lab.models.provider import (
    MAX_BLOCK_CHARS,
    NonBlank,
    Provider,
    ProviderError,
    ProviderErrorCode,
    StopReason,
    Usage,
)
from agentic_ai_lab.models.structured import (
    MAX_RESULT_BYTES,
    EvidenceContext,
    EvidenceFact,
    Explanation,
    ExplanationValidationError,
    ReasonCode,
    ValidationCategory,
    validate_explanation,
)

_STRICT = ConfigDict(strict=True, extra="forbid", frozen=True)


class StreamStart(BaseModel):
    """The first event of every stream."""

    model_config = _STRICT

    type: Literal["start"] = "start"
    model: NonBlank


class TextDelta(BaseModel):
    """One chunk of text. `seq` counts chunks from 0 with no gaps or repeats."""

    model_config = _STRICT

    type: Literal["text_delta"] = "text_delta"
    seq: Annotated[int, Field(ge=0)]
    text: Annotated[str, Field(min_length=1, max_length=MAX_BLOCK_CHARS)]


class UsageUpdate(BaseModel):
    """A usage snapshot so far. A later snapshot replaces an earlier one; they never add."""

    model_config = _STRICT

    type: Literal["usage"] = "usage"
    usage: Usage


class StreamStop(BaseModel):
    """Terminal event: the reply finished with a normalized stop reason and final usage."""

    model_config = _STRICT

    type: Literal["stop"] = "stop"
    reason: StopReason
    usage: Usage


class StreamError(BaseModel):
    """Terminal event: the stream failed. Only a fixed error code, never upstream text."""

    model_config = _STRICT

    type: Literal["error"] = "error"
    code: ProviderErrorCode


StreamEvent = Annotated[
    StreamStart | TextDelta | UsageUpdate | StreamStop | StreamError, Field(discriminator="type")
]


class StreamPolicy(BaseModel):
    """Bounds for collecting one stream."""

    model_config = _STRICT

    max_buffer_bytes: Annotated[int, Field(ge=1, le=MAX_RESULT_BYTES)] = MAX_RESULT_BYTES
    max_events: Annotated[int, Field(ge=1, le=4096)] = 1024
    deadline_s: Annotated[float, Field(gt=0, le=300, allow_inf_nan=False)] = 30.0


class PreviewChunk(BaseModel):
    """A labeled piece of partial text for display while streaming. Never a result."""

    model_config = _STRICT

    seq: int
    text: str
    label: Literal["partial preview, not validated"] = "partial preview, not validated"


PreviewCallback = Callable[[PreviewChunk], None]

Terminal = Literal["stop", "error", "missing"]


class StreamOutcome(BaseModel):
    """What a collected stream amounts to. Only `validated` carries an explanation.

    `received_chars` and `preview_chunks` describe what arrived; the partial text itself is
    not kept here, so it cannot leak into a final result.
    """

    model_config = _STRICT

    status: Literal["validated", "abstained", "failed"]
    explanation: Explanation | None
    facts: tuple[EvidenceFact, ...]
    reason_code: ReasonCode | None
    error_code: ProviderErrorCode | None
    terminal: Terminal
    preview_chunks: int
    received_chars: int
    usage: Usage | None
    rejected: ValidationCategory | None = None

    @model_validator(mode="after")
    def _status_matches_content(self) -> StreamOutcome:
        if (self.status == "validated") != (self.explanation is not None):
            raise ValueError("only a validated stream carries an explanation")
        if self.status == "abstained" and self.reason_code is None:
            raise ValueError("an abstained stream needs a reason")
        if self.status == "failed" and self.error_code is None:
            raise ValueError("a failed stream needs an error code")
        return self

    @property
    def usage_complete(self) -> bool:
        return self.usage is not None and self.usage.complete


class _StreamProtocolError(Exception):
    """The event sequence broke the stream rules. Becomes a `bad_response` failure."""


async def collect_stream(
    events: AsyncIterator[object],
    *,
    context: EvidenceContext,
    policy: StreamPolicy | None = None,
    on_preview: PreviewCallback | None = None,
) -> StreamOutcome:
    """Consume a normalized event stream and decide, only at the end, what it amounts to.

    Rules: exactly one `start` first; `text_delta.seq` counts 0, 1, 2... with no gap or
    repeat; usage snapshots replace each other; exactly one terminal event and nothing after
    it; unknown objects are rejected. Text is validated with `validate_explanation` only
    after a `complete` stop. A missing terminal is `incomplete`, even if the text parses.
    Refusal and incomplete stops override whatever text arrived. A tool request is never
    executed on this path. There is no retry and no repair once text has arrived.

    The iterator is always closed exactly once, in `finally`. Cancellation propagates.
    """
    policy = policy or StreamPolicy()
    iterator = aiter(events)
    chunks: list[str] = []
    size = 0
    started = False
    next_seq = 0
    seen = 0
    last_usage: Usage | None = None
    stop: StreamStop | None = None
    error: StreamError | None = None
    failure: ProviderErrorCode | None = None
    too_large = False
    try:
        async with asyncio.timeout(policy.deadline_s):
            async for event in iterator:
                seen += 1
                if seen > policy.max_events or stop is not None or error is not None:
                    raise _StreamProtocolError()
                match event:
                    case StreamStart():
                        if started:
                            raise _StreamProtocolError()
                        started = True
                    case _ if not started:
                        raise _StreamProtocolError()
                    case TextDelta(seq=seq, text=text):
                        if seq != next_seq:
                            raise _StreamProtocolError()
                        next_seq += 1
                        size += len(text.encode("utf-8"))
                        if size > policy.max_buffer_bytes:
                            too_large = True
                            break
                        chunks.append(text)
                        if on_preview is not None:
                            on_preview(PreviewChunk(seq=seq, text=text))
                    case UsageUpdate(usage=usage):
                        last_usage = usage
                    case StreamStop():
                        stop = event
                    case StreamError():
                        error = event
                    case _:
                        raise _StreamProtocolError()
    except TimeoutError:
        failure = "timeout"
    except _StreamProtocolError:
        failure = "bad_response"
    except ProviderError as err:
        failure = err.code
    finally:
        aclose = getattr(iterator, "aclose", None)
        if aclose is not None:
            await aclose()

    received = sum(len(chunk) for chunk in chunks)
    usage = stop.usage if stop is not None else last_usage

    def outcome(
        status: Literal["validated", "abstained", "failed"],
        terminal: Terminal,
        *,
        explanation: Explanation | None = None,
        reason: ReasonCode | None = None,
        code: ProviderErrorCode | None = None,
        rejected: ValidationCategory | None = None,
    ) -> StreamOutcome:
        return StreamOutcome(
            status=status,
            explanation=explanation,
            facts=context.facts,
            reason_code=reason,
            error_code=code,
            terminal=terminal,
            preview_chunks=len(chunks),
            received_chars=received,
            usage=usage,
            rejected=rejected,
        )

    if failure is not None:
        return outcome("failed", "missing", code=failure)
    if error is not None:
        return outcome("failed", "error", code=error.code)
    if too_large:
        return outcome(
            "abstained", "missing", reason=ReasonCode.INVALID_OUTPUT, rejected="too_large"
        )
    if stop is None:
        return outcome("abstained", "missing", reason=ReasonCode.INCOMPLETE)
    match stop.reason:
        case "refusal":
            return outcome("abstained", "stop", reason=ReasonCode.REFUSAL)
        case "incomplete":
            return outcome("abstained", "stop", reason=ReasonCode.INCOMPLETE)
        case "tool_use":
            return outcome("abstained", "stop", reason=ReasonCode.TOOL_REJECTED)
        case "unsupported":
            return outcome("failed", "stop", code="unsupported")
    try:
        explanation = validate_explanation("".join(chunks), allowed_ids=context.ids)
    except ExplanationValidationError as err:
        reason = (
            ReasonCode.UNKNOWN_EVIDENCE
            if err.category == "unknown_evidence"
            else ReasonCode.INVALID_OUTPUT
        )
        return outcome("abstained", "stop", reason=reason, rejected=err.category)
    return outcome("validated", "stop", explanation=explanation)


async def stream_explanation(
    context: EvidenceContext,
    provider: Provider,
    *,
    variant: PromptVariant = "evidence-only-v1",
    policy: StreamPolicy | None = None,
    on_preview: PreviewCallback | None = None,
) -> StreamOutcome:
    """Stream one explanation: one provider call, no retry, no repair and no tool.

    An empty context abstains without calling the provider.
    """
    if not context.facts:
        return StreamOutcome(
            status="abstained",
            explanation=None,
            facts=(),
            reason_code=ReasonCode.NO_EVIDENCE,
            error_code=None,
            terminal="missing",
            preview_chunks=0,
            received_chars=0,
            usage=None,
        )
    request = build_prompt(context.facts, variant=variant, model=provider.model)
    try:
        events = provider.stream(request)
    except ProviderError as err:
        return StreamOutcome(
            status="failed",
            explanation=None,
            facts=context.facts,
            reason_code=None,
            error_code=err.code,
            terminal="missing",
            preview_chunks=0,
            received_chars=0,
            usage=None,
        )
    return await collect_stream(events, context=context, policy=policy, on_preview=on_preview)
