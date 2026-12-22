"""D04: stream assembly, terminal handling, cancellation and bounded retries."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from week04_support import VALID_TEXT, error_step, run, text_step

from agentic_ai_lab.models.mock_provider import MockProvider, load_scenarios, scenario
from agentic_ai_lab.models.provider import ProviderError, Usage
from agentic_ai_lab.models.retry import (
    BudgetExhaustedError,
    CallBudget,
    RetryPolicy,
    call_with_retry,
)
from agentic_ai_lab.models.stream import (
    PreviewChunk,
    StreamError,
    StreamOutcome,
    StreamPolicy,
    StreamStart,
    StreamStop,
    TextDelta,
    UsageUpdate,
    collect_stream,
    stream_explanation,
)
from agentic_ai_lab.models.structured import (
    EvidenceContext,
    EvidenceFact,
    ExplanationFailure,
    ReasonCode,
    explain,
)

CONTEXT = EvidenceContext(
    facts=(
        EvidenceFact(id="E-001", text="The synthetic import accepted 7 transaction records."),
        EvidenceFact(id="E-002", text="Transaction txn-0002 is in the category groceries."),
    )
)
USAGE = Usage(input_tokens=120, output_tokens=40, source="mock")


class ScriptedStream:
    """An async iterator over fixed events that can hang, raise and counts `aclose` calls."""

    def __init__(
        self,
        events: Sequence[object],
        *,
        hang_at_end: bool = False,
        raise_at_end: ProviderError | None = None,
    ) -> None:
        self._events = list(events)
        self._hang = hang_at_end
        self._raise = raise_at_end
        self.closes = 0
        self.delivered = 0

    def __aiter__(self) -> ScriptedStream:
        return self

    async def __anext__(self) -> object:
        if self._events:
            self.delivered += 1
            return self._events.pop(0)
        if self._raise is not None:
            raise self._raise
        if self._hang:
            await asyncio.Event().wait()
        raise StopAsyncIteration

    async def aclose(self) -> None:
        self.closes += 1


def _deltas(*chunks: str) -> list[object]:
    return [TextDelta(seq=i, text=chunk) for i, chunk in enumerate(chunks)]


def _events(*chunks: str, stop: str | None = "complete") -> list[object]:
    events: list[object] = [StreamStart(model="mock-v1"), *_deltas(*chunks)]
    if stop is not None:
        events.append(StreamStop(reason=stop, usage=USAGE))  # type: ignore[arg-type]
    return events


def _collect(
    events: Sequence[object], *, policy: StreamPolicy | None = None, **kwargs: Any
) -> tuple[StreamOutcome, ScriptedStream]:
    stream = ScriptedStream(events, **kwargs)
    outcome = run(collect_stream(stream, context=CONTEXT, policy=policy))
    assert stream.closes == 1
    return outcome, stream


# --- assembly ---------------------------------------------------------------------------


def test_split_chunks_assemble_and_validate() -> None:
    outcome, _ = _collect(_events(VALID_TEXT[:7], VALID_TEXT[7:50], VALID_TEXT[50:]))
    assert outcome.status == "validated"
    assert outcome.explanation is not None
    assert outcome.terminal == "stop"
    assert outcome.preview_chunks == 3
    assert outcome.usage == USAGE


def test_split_inside_escape_and_unicode() -> None:
    text = json.dumps(
        {
            "summary": 'Café "records" \U0001f600 are available.',
            "findings": ["Two facts."],
            "evidence_ids": ["E-001"],
            "caveats": [],
        }
    )
    assert "\\ud83d\\ude00" in text  # ensure_ascii escapes the emoji as a surrogate pair
    cut_escape = text.index("\\u00e9") + 3
    cut_pair = text.index("\\ude00") - 2
    cut_quote = text.index('\\"records') + 1
    cuts = sorted({cut_escape, cut_pair, cut_quote})
    pieces = [text[a:b] for a, b in zip([0, *cuts], [*cuts, len(text)], strict=True)]
    outcome, _ = _collect(_events(*pieces))
    assert outcome.status == "validated"
    assert outcome.explanation is not None
    assert "\U0001f600" in outcome.explanation.summary
    raw_unicode = json.dumps(json.loads(text), ensure_ascii=False)
    middle = raw_unicode.index("é")
    outcome, _ = _collect(_events(raw_unicode[:middle], raw_unicode[middle:]))
    assert outcome.status == "validated"


def test_preview_is_labeled_partial_and_not_kept() -> None:
    previews: list[PreviewChunk] = []
    stream = ScriptedStream(_events(VALID_TEXT[:20], stop=None) + [StreamError(code="overloaded")])
    outcome = run(collect_stream(stream, context=CONTEXT, on_preview=previews.append))
    assert [p.seq for p in previews] == [0]
    assert previews[0].label == "partial preview, not validated"
    assert outcome.status == "failed"
    assert outcome.explanation is None
    assert VALID_TEXT[:20] not in outcome.model_dump_json()


# --- terminal rules ---------------------------------------------------------------------


def test_missing_terminal_is_incomplete_even_if_json_parses() -> None:
    outcome, _ = _collect(_events(VALID_TEXT, stop=None))
    assert outcome.status == "abstained"
    assert outcome.reason_code is ReasonCode.INCOMPLETE
    assert outcome.terminal == "missing"


def test_empty_stream_is_incomplete() -> None:
    outcome, _ = _collect([])
    assert outcome.reason_code is ReasonCode.INCOMPLETE
    assert outcome.preview_chunks == 0


@pytest.mark.parametrize(
    ("stop", "reason"),
    [
        ("refusal", ReasonCode.REFUSAL),
        ("incomplete", ReasonCode.INCOMPLETE),
        ("tool_use", ReasonCode.TOOL_REJECTED),
    ],
)
def test_terminal_reason_overrides_valid_looking_json(stop: str, reason: ReasonCode) -> None:
    outcome, _ = _collect(_events(VALID_TEXT, stop=stop))
    assert outcome.status == "abstained"
    assert outcome.reason_code is reason
    assert outcome.explanation is None


def test_unsupported_stop_fails_closed() -> None:
    outcome, _ = _collect(_events(VALID_TEXT, stop="unsupported"))
    assert (outcome.status, outcome.error_code) == ("failed", "unsupported")


@pytest.mark.parametrize(
    "events",
    [
        [StreamStart(model="mock-v1"), StreamStart(model="mock-v1")],
        [TextDelta(seq=0, text="{"), StreamStart(model="mock-v1")],
        [StreamStart(model="mock-v1"), TextDelta(seq=1, text="{")],
        [StreamStart(model="mock-v1"), TextDelta(seq=0, text="{"), TextDelta(seq=0, text="}")],
        [StreamStart(model="mock-v1"), TextDelta(seq=0, text="{"), TextDelta(seq=2, text="}")],
        _events(VALID_TEXT) + [StreamStop(reason="complete", usage=USAGE)],
        _events(VALID_TEXT) + [TextDelta(seq=1, text=" ")],
        _events(VALID_TEXT, stop=None) + [{"type": "ping"}],
        _events(VALID_TEXT, stop=None) + ["raw text"],
    ],
    ids=[
        "duplicate-start",
        "delta-before-start",
        "first-seq-not-zero",
        "duplicate-seq",
        "gap-in-seq",
        "extra-terminal",
        "event-after-terminal",
        "unknown-event-dict",
        "unknown-event-str",
    ],
)
def test_malformed_sequences_fail_closed(events: list[object]) -> None:
    outcome, _ = _collect(events)
    assert outcome.status == "failed"
    assert outcome.error_code == "bad_response"
    assert outcome.explanation is None


def test_error_event_before_and_after_partial_text() -> None:
    before, _ = _collect([StreamStart(model="mock-v1"), StreamError(code="unavailable")])
    assert (before.status, before.error_code, before.preview_chunks) == (
        "failed",
        "unavailable",
        0,
    )
    after, _ = _collect(_events(VALID_TEXT[:30], stop=None) + [StreamError(code="overloaded")])
    assert (after.status, after.error_code, after.preview_chunks) == ("failed", "overloaded", 1)
    assert after.terminal == "error"


def test_transport_error_raised_mid_stream() -> None:
    outcome, stream = _collect(
        _events(VALID_TEXT[:30], stop=None), raise_at_end=ProviderError("unavailable")
    )
    assert (outcome.status, outcome.error_code) == ("failed", "unavailable")
    assert stream.delivered == 2


def test_malformed_final_json_and_unknown_evidence_abstain() -> None:
    bad, _ = _collect(_events(VALID_TEXT[:-1]))
    assert (bad.status, bad.reason_code, bad.rejected) == (
        "abstained",
        ReasonCode.INVALID_OUTPUT,
        "invalid_json",
    )
    unknown = VALID_TEXT.replace("E-002", "E-999")
    outcome, _ = _collect(_events(unknown))
    assert outcome.reason_code is ReasonCode.UNKNOWN_EVIDENCE


def test_buffer_and_event_bounds() -> None:
    small = StreamPolicy(max_buffer_bytes=16)
    outcome, stream = _collect(_events("x" * 10, "y" * 10, "z"), policy=small)
    assert (outcome.reason_code, outcome.rejected) == (ReasonCode.INVALID_OUTPUT, "too_large")
    assert stream.delivered == 3  # stopped reading at the chunk that broke the bound
    few = StreamPolicy(max_events=2)
    outcome, _ = _collect(_events("a", "b"), policy=few)
    assert outcome.error_code == "bad_response"


def test_stream_policy_rejects_invalid_values() -> None:
    for values in ({"max_buffer_bytes": 0}, {"deadline_s": 0}, {"max_events": "5"}):
        with pytest.raises(ValidationError):
            StreamPolicy(**values)  # type: ignore[arg-type]


# --- usage ------------------------------------------------------------------------------


def test_usage_snapshots_replace_not_add() -> None:
    first = Usage(input_tokens=100, output_tokens=5, source="mock")
    second = Usage(input_tokens=100, output_tokens=9, source="mock")
    events = [StreamStart(model="mock-v1"), UsageUpdate(usage=first), UsageUpdate(usage=second)]
    outcome, _ = _collect(events)
    assert outcome.usage == second
    final = Usage(input_tokens=100, output_tokens=40, source="mock")
    events = _events(VALID_TEXT, stop=None)
    events[2:2] = [UsageUpdate(usage=first)]
    events.append(StreamStop(reason="complete", usage=final))
    outcome, _ = _collect(events)
    assert outcome.usage == final


def test_missing_usage_is_marked_incomplete() -> None:
    outcome, _ = _collect(_events(VALID_TEXT, stop=None))
    assert outcome.usage is None
    assert outcome.usage_complete is False
    partial = Usage(input_tokens=None, output_tokens=3, source="mock")
    events = _events(VALID_TEXT, stop=None) + [StreamStop(reason="complete", usage=partial)]
    outcome, _ = _collect(events)
    assert outcome.usage_complete is False


# --- timeout and cancellation -----------------------------------------------------------


def test_stalled_stream_hits_the_deadline_and_closes() -> None:
    policy = StreamPolicy(deadline_s=0.01)
    outcome, _ = _collect(_events(VALID_TEXT[:5], stop=None), policy=policy, hang_at_end=True)
    assert (outcome.status, outcome.error_code) == ("failed", "timeout")
    assert outcome.explanation is None


def test_cancellation_propagates_closes_once_and_leaves_no_task() -> None:
    stream = ScriptedStream(_events(VALID_TEXT[:5], stop=None), hang_at_end=True)

    async def scenario_run() -> set[asyncio.Task[Any]]:
        task = asyncio.create_task(collect_stream(stream, context=CONTEXT))
        while stream.delivered < 2:
            await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return asyncio.all_tasks() - {asyncio.current_task()}  # type: ignore[operator]

    leftover = run(scenario_run())
    assert leftover == set()
    assert stream.closes == 1


# --- stream_explanation with the mock provider ----------------------------------------


def test_fixture_streams(fixture_dir: Path) -> None:
    scenarios = load_scenarios(fixture_dir / "provider_responses.json")
    expected = {
        "stream_valid": ("validated", None, None),
        "stream_missing_terminal": ("abstained", ReasonCode.INCOMPLETE, None),
        "stream_refusal": ("abstained", ReasonCode.REFUSAL, None),
        "stream_truncated": ("abstained", ReasonCode.INCOMPLETE, None),
        "stream_error_after_partial": ("failed", None, "unavailable"),
        "stream_unknown_evidence": ("abstained", ReasonCode.UNKNOWN_EVIDENCE, None),
    }
    for scenario_id, (status, reason, code) in expected.items():
        provider = MockProvider(scenarios[scenario_id])
        outcome = run(stream_explanation(CONTEXT, provider))
        assert (outcome.status, outcome.reason_code, outcome.error_code) == (status, reason, code)
        assert provider.call_count == 1
        assert provider.streams_closed == 1


def test_no_retry_after_first_chunk(fixture_dir: Path) -> None:
    scenarios = load_scenarios(fixture_dir / "provider_responses.json")
    two_steps = scenarios["stream_error_after_partial"].model_copy(
        update={"steps": scenarios["stream_error_after_partial"].steps * 2}
    )
    provider = MockProvider(two_steps)
    outcome = run(stream_explanation(CONTEXT, provider))
    assert outcome.status == "failed"
    assert provider.call_count == 1
    assert provider.remaining_steps == 1


def test_stream_with_empty_context_makes_no_call() -> None:
    provider = MockProvider(scenario("s", [text_step()]))
    outcome = run(stream_explanation(EvidenceContext(facts=()), provider))
    assert outcome.reason_code is ReasonCode.NO_EVIDENCE
    assert provider.call_count == 0


def test_stream_error_before_output_is_safe() -> None:
    provider = MockProvider(scenario("s", [error_step("overloaded")]))
    outcome = run(stream_explanation(CONTEXT, provider))
    assert (outcome.status, outcome.error_code, outcome.preview_chunks) == (
        "failed",
        "overloaded",
        0,
    )
    assert provider.streams_closed == 1


# --- retry policy -----------------------------------------------------------------------


class FakeTime:
    """A clock that only moves when the fake sleeper is called."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class Flaky:
    """An operation that raises the scripted errors in order, then returns 'ok'."""

    def __init__(self, *errors: ProviderError) -> None:
        self.errors = list(errors)
        self.calls = 0

    async def __call__(self) -> str:
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return "ok"


def _retry(
    operation: Flaky,
    *,
    policy: RetryPolicy | None = None,
    retry_safe: bool = True,
    time: FakeTime | None = None,
    budget: CallBudget | None = None,
) -> tuple[str, FakeTime, CallBudget]:
    policy = policy or RetryPolicy()
    time = time or FakeTime()
    budget = budget or CallBudget.start(policy, time.clock)
    result = run(
        call_with_retry(
            operation,
            policy=policy,
            budget=budget,
            retry_safe=retry_safe,
            sleep=time.sleep,
            clock=time.clock,
        )
    )
    return result, time, budget


def test_transient_then_success() -> None:
    operation = Flaky(ProviderError("rate_limited"))
    result, time, budget = _retry(operation)
    assert result == "ok"
    assert operation.calls == 2
    assert time.sleeps == [0.1]
    assert budget.calls == 2


def test_repeated_transient_stops_at_cap_without_final_sleep() -> None:
    operation = Flaky(*(ProviderError("unavailable") for _ in range(5)))
    time = FakeTime()
    with pytest.raises(ProviderError) as info:
        _retry(operation, time=time)
    assert info.value.code == "unavailable"
    assert operation.calls == 3
    assert time.sleeps == [0.1, 0.2]


def test_exact_backoff_sequence_is_capped() -> None:
    operation = Flaky(*(ProviderError("overloaded") for _ in range(4)))
    result, time, _ = _retry(operation, policy=RetryPolicy(max_attempts=5, max_provider_calls=5))
    assert result == "ok"
    assert time.sleeps == [0.1, 0.2, 0.4, 0.5]


@pytest.mark.parametrize(
    "code", ["auth", "invalid_request", "not_configured", "bad_response", "unsupported", "timeout"]
)
def test_permanent_errors_are_tried_once(code: str) -> None:
    operation = Flaky(ProviderError(code))  # type: ignore[arg-type]
    time = FakeTime()
    with pytest.raises(ProviderError):
        _retry(operation, time=time)
    assert operation.calls == 1
    assert time.sleeps == []


def test_retryable_marked_permanent_is_not_retried() -> None:
    operation = Flaky(ProviderError("unavailable", retryable=False))
    with pytest.raises(ProviderError):
        _retry(operation)
    assert operation.calls == 1


def test_missing_configuration_makes_zero_transport_calls() -> None:
    transport_calls = 0

    async def operation() -> str:
        nonlocal transport_calls
        configured = False  # what an adapter would check before building a client
        if not configured:
            raise ProviderError("not_configured")
        transport_calls += 1
        return "unreachable"

    time = FakeTime()
    policy = RetryPolicy()
    budget = CallBudget.start(policy, time.clock)
    with pytest.raises(ProviderError):
        run(
            call_with_retry(
                operation,
                policy=policy,
                budget=budget,
                retry_safe=True,
                sleep=time.sleep,
                clock=time.clock,
            )
        )
    assert transport_calls == 0
    assert time.sleeps == []


def test_no_retry_when_not_retry_safe() -> None:
    operation = Flaky(ProviderError("rate_limited"))
    with pytest.raises(ProviderError):
        _retry(operation, retry_safe=False)
    assert operation.calls == 1


def test_valid_retry_hint_lengthens_the_wait() -> None:
    operation = Flaky(ProviderError("rate_limited", retry_after_s=0.3))
    _, time, _ = _retry(operation)
    assert time.sleeps == [0.3]


def test_too_long_retry_hint_stops_instead_of_retrying_early() -> None:
    operation = Flaky(ProviderError("rate_limited", retry_after_s=2.0))
    time = FakeTime()
    with pytest.raises(ProviderError) as info:
        _retry(operation, time=time)
    assert info.value.retry_after_s == 2.0
    assert operation.calls == 1
    assert time.sleeps == []


def test_deadline_stops_retries() -> None:
    policy = RetryPolicy(deadline_s=0.25, attempt_timeout_s=0.25)
    operation = Flaky(*(ProviderError("unavailable") for _ in range(3)))
    time = FakeTime()
    with pytest.raises(ProviderError) as info:
        _retry(operation, policy=policy, time=time)
    assert info.value.code == "unavailable"
    assert time.sleeps == [0.1]  # the next wait (0.2) would pass the deadline
    assert operation.calls == 2


def test_expired_deadline_raises_timeout_before_dispatch() -> None:
    time = FakeTime()
    policy = RetryPolicy()
    budget = CallBudget.start(policy, time.clock)
    time.now = 31.0
    operation = Flaky()
    with pytest.raises(ProviderError) as info:
        _retry(operation, policy=policy, time=time, budget=budget)
    assert info.value.code == "timeout"
    assert operation.calls == 0


def test_attempt_timeout_is_not_retried() -> None:
    calls = 0

    async def hang() -> str:
        nonlocal calls
        calls += 1
        await asyncio.Event().wait()
        return "unreachable"

    policy = RetryPolicy(attempt_timeout_s=0.01)
    time = FakeTime()
    budget = CallBudget.start(policy, time.clock)
    with pytest.raises(ProviderError) as info:
        run(
            call_with_retry(
                hang,
                policy=policy,
                budget=budget,
                retry_safe=True,
                sleep=time.sleep,
                clock=time.clock,
            )
        )
    assert info.value.code == "timeout"
    assert calls == 1


def test_shared_budget_limits_retries() -> None:
    policy = RetryPolicy(max_provider_calls=2)
    operation = Flaky(*(ProviderError("unavailable") for _ in range(3)))
    time = FakeTime()
    with pytest.raises(ProviderError):
        _retry(operation, policy=policy, time=time)
    assert operation.calls == 2
    assert time.sleeps == [0.1]
    spent = CallBudget(max_calls=1, deadline_at=10.0, calls=1)
    with pytest.raises(BudgetExhaustedError):
        _retry(Flaky(), budget=spent)


def test_cancellation_during_backoff_propagates() -> None:
    operation = Flaky(ProviderError("unavailable"))

    async def blocked_sleep(seconds: float) -> None:
        await asyncio.Event().wait()

    async def scenario_run() -> None:
        policy = RetryPolicy()
        budget = CallBudget(max_calls=5, deadline_at=100.0)
        task = asyncio.create_task(
            call_with_retry(
                operation,
                policy=policy,
                budget=budget,
                retry_safe=True,
                sleep=blocked_sleep,
                clock=lambda: 0.0,
            )
        )
        while operation.calls < 1:
            await asyncio.sleep(0)
        await asyncio.sleep(0)
        task.cancel()
        await task

    with pytest.raises(asyncio.CancelledError):
        run(scenario_run())
    assert operation.calls == 1


@pytest.mark.parametrize(
    "values",
    [
        {"max_attempts": 0},
        {"max_attempts": 6},
        {"max_attempts": "3"},
        {"initial_delay_s": 0},
        {"initial_delay_s": -0.1},
        {"max_delay_s": float("nan")},
        {"deadline_s": float("inf")},
        {"initial_delay_s": 1.0, "max_delay_s": 0.5},
        {"attempt_timeout_s": 40.0},
        {"max_provider_calls": 0},
        {"unknown": 1},
    ],
)
def test_invalid_policy_values(values: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        RetryPolicy(**values)


def test_backoff_needs_a_failure() -> None:
    with pytest.raises(ValueError):
        RetryPolicy().backoff_s(0)


# --- retry inside explain ---------------------------------------------------------------


def test_explain_outage_is_a_safe_failure(fixture_dir: Path) -> None:
    scenarios = load_scenarios(fixture_dir / "provider_responses.json")
    time = FakeTime()
    provider = MockProvider(scenarios["outage"])
    with pytest.raises(ExplanationFailure) as info:
        run(explain(CONTEXT, provider, sleep=time.sleep, clock=time.clock))
    assert info.value.code == "unavailable"
    assert info.value.attempts == 3
    assert info.value.usage.usage_complete is False
    assert info.value.usage.input_tokens is None
    assert time.sleeps == [0.1, 0.2]


def test_explain_transient_recovery_delays(fixture_dir: Path) -> None:
    scenarios = load_scenarios(fixture_dir / "provider_responses.json")
    time = FakeTime()
    provider = MockProvider(scenarios["transient_then_valid"])
    outcome = run(explain(CONTEXT, provider, sleep=time.sleep, clock=time.clock))
    assert outcome.status == "validated"
    assert outcome.attempts == 3
    assert time.sleeps == [0.2, 0.2]  # 0.1 raised to the 0.2 s hint, then 0.2 backoff
    assert outcome.usage.usage_complete is False  # two attempts reported no usage
    assert outcome.usage.input_tokens == 120
