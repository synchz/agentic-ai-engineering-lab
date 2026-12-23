"""Week 04 demo: provider contracts, validated explanations, tools, streams, retries, API.

Run with: uv run --locked python -m labs.week04.demo

Everything uses committed synthetic fixtures and the scripted mock provider. No API key, no
network, no real model and no wall-clock waits: retries use a fake sleep that only records
the delays. Every expected outcome is checked before anything is printed, so a broken
fixture or an unexpected result prints one error line and exits 1, never a success banner.
"""

from __future__ import annotations

import asyncio
import hashlib
import sys
import tempfile
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient

from agentic_ai_lab.api.llm_routes import ExplainService, load_explain_cases
from agentic_ai_lab.api.main import create_app
from agentic_ai_lab.api.settings import Settings
from agentic_ai_lab.models.mock_provider import MockProvider, MockScenario, load_scenarios
from agentic_ai_lab.models.prompt_comparison import (
    PromptComparison,
    compare_prompts,
    load_prompt_cases,
)
from agentic_ai_lab.models.prompts import build_prompt
from agentic_ai_lab.models.provider import ProviderRequest, ProviderResult, ToolUseBlock
from agentic_ai_lab.models.retry import RetryPolicy
from agentic_ai_lab.models.stream import (
    PreviewChunk,
    StreamOutcome,
    StreamStart,
    TextDelta,
    collect_stream,
    stream_explanation,
)
from agentic_ai_lab.models.strict_json import FixtureError
from agentic_ai_lab.models.structured import (
    EvidenceContext,
    ExplanationFailure,
    ExplanationOutcome,
    ExplanationValidationError,
    context_for,
    explain,
    load_ledger_facts,
    validate_explanation,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_DIR = REPO_ROOT / "fixtures" / "synthetic" / "week04"
FIXTURE_FILES = (
    "ledger_facts.json",
    "provider_responses.json",
    "prompt_cases.json",
    "explain_cases.json",
)
MAIN_EVIDENCE = ("E-001", "E-002")
TOOL_EVIDENCE = ("E-001", "E-002", "E-003")


class DemoCheckError(Exception):
    """An outcome did not match what the demo expects from the committed fixtures."""


def check(condition: bool, what: str) -> None:
    if not condition:
        raise DemoCheckError(f"unexpected outcome: {what}")


class FakeTime:
    """Fake clock and sleep: records each requested delay instead of waiting."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class Fixtures:
    def __init__(self, fixture_dir: Path) -> None:
        self.dir = fixture_dir
        self.facts = load_ledger_facts(fixture_dir / "ledger_facts.json")
        self.scenarios = load_scenarios(fixture_dir / "provider_responses.json")
        self.cases = load_prompt_cases(
            fixture_dir / "prompt_cases.json", facts=self.facts, scenarios=self.scenarios
        )
        self.explain_cases = load_explain_cases(
            fixture_dir / "explain_cases.json", facts=self.facts, scenarios=self.scenarios
        )
        for needed in (
            "valid",
            "valid_unknown_usage",
            "schema_invalid_then_valid",
            "unknown_evidence_then_valid",
            "malformed_twice",
            "refusal",
            "truncated",
            "tool_then_valid",
            "tool_repeated",
            "tool_unknown",
            "transient_then_valid",
            "outage",
            "permanent",
            "stream_valid",
            "stream_missing_terminal",
            "stream_error_after_partial",
            "known_id_unsupported_claim",
        ):
            if needed not in self.scenarios:
                raise FixtureError(
                    f"{fixture_dir / 'provider_responses.json'}: missing scenario {needed!r}"
                )
        for fact_id in TOOL_EVIDENCE:
            if fact_id not in self.facts:
                raise FixtureError(f"{fixture_dir / 'ledger_facts.json'}: missing {fact_id}")

    def context(self, ids: tuple[str, ...] = MAIN_EVIDENCE) -> EvidenceContext:
        return context_for(self.facts, ids)


def main(fixture_dir: Path = FIXTURE_DIR) -> int:
    try:
        fixtures = Fixtures(fixture_dir)
        lines = asyncio.run(_build(fixtures))
    except FixtureError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    except DemoCheckError as err:
        print(f"error: {err}; check the fixtures in {_relative(fixture_dir)}", file=sys.stderr)
        return 1
    print("\n".join(lines))
    return 0


async def _build(fixtures: Fixtures) -> list[str]:
    out: list[str] = [
        "Week 04: LLM APIs and structured responses",
        "provider=mock | synthetic facts | no API key | no network",
        "Every provider reply below is a hand-written script, not model output.",
        f"Fixtures in {_relative(fixtures.dir)}:",
    ]
    for name in FIXTURE_FILES:
        digest = hashlib.sha256((fixtures.dir / name).read_bytes()).hexdigest()
        out.append(f"  {name} sha256 {digest}")
    out += await _section_provider(fixtures)
    out += await _section_prompts(fixtures)
    out += await _section_validation(fixtures)
    out += await _section_reliability(fixtures)
    out += _section_api(fixtures)
    out += [
        "",
        "Limitations: mock behavior is scripted; no live model, billing or inference quality",
        "was measured. 'validated' means schema + known evidence IDs, not that a sentence is",
        "true. Facts and totals come from application code, never from the explanation.",
        "",
        "Demo complete: every expected outcome matched.",
    ]
    return out


# --- 1. provider contract ----------------------------------------------------------------


async def _section_provider(fixtures: Fixtures) -> list[str]:
    context = fixtures.context()
    request = build_prompt(context.facts, variant="evidence-only-v1")
    provider = MockProvider(fixtures.scenarios["valid"])
    result = await provider.generate(request)
    unknown = await MockProvider(fixtures.scenarios["valid_unknown_usage"]).generate(request)
    check(result.stop_reason == "complete", "valid scenario stops complete")
    check(unknown.usage.input_tokens is None, "unknown usage stays None")
    out = [
        "",
        "1. Provider request and result (typed contract, mock provider)",
        f"   Request: model={request.model} max_tokens={request.max_tokens} "
        f"prompt_version={request.prompt_version}",
        f"   system: {len(request.system)} characters of fixed application instructions",
        f"   messages: {_roles(request)} | tools: {', '.join(t.name for t in request.tools)}",
        f"   evidence in the user message as JSON data: {', '.join(f.id for f in context.facts)}",
        "   Facts (from application code, authoritative):",
    ]
    out += [f"     {fact.id}: {fact.text}" for fact in context.facts]
    out += [
        f"   Result: stop_reason={result.stop_reason} blocks={_blocks(result)} "
        f"request_id={result.request_id}",
        f"   Usage: source={result.usage.source} input={result.usage.input_tokens} "
        f"output={result.usage.output_tokens} (hand-written fixture numbers, not measured)",
        f"   Usage not reported: input={unknown.usage.input_tokens} "
        f"output={unknown.usage.output_tokens} complete={unknown.usage.complete} "
        "(unknown is never shown as 0)",
        f"   Mock call log: {provider.call_count} call, prompt_version "
        f"{provider.calls[0].prompt_version}, message text not stored",
    ]
    return out


def _roles(request: ProviderRequest) -> str:
    return " -> ".join(message.role for message in request.messages)


def _blocks(result: ProviderResult) -> str:
    return "[" + ", ".join(block.type for block in result.content) + "]"


# --- 2. prompt comparison ----------------------------------------------------------------


async def _section_prompts(fixtures: Fixtures) -> list[str]:
    comparison = await compare_prompts(
        fixtures.cases, facts=fixtures.facts, scenarios=fixtures.scenarios
    )
    check(len(comparison.observations) == 20, "20 prompt observations")
    out = [
        "",
        "2. Prompt comparison: P01..P10, vague-v1 vs evidence-only-v1",
        f"   Label: {comparison.label}",
        "   Expected outcomes were written in prompt_cases.json before running.",
        "   case variant           evidence             first            final      "
        "reason            calls usage         expected",
    ]
    for row in comparison.observations:
        out.append(
            f"   {row.case_id}  {row.variant:<16} {','.join(row.evidence_ids) or '-':<20} "
            f"{row.observed_first:<16} {row.observed_final:<10} "
            f"{row.observed_reason or '-':<17} {row.attempts:>5} {_usage(row.usage):<13} "
            f"{'yes' if row.matches_expectation else 'NO'}"
        )
    out += _comparison_summary(comparison)
    return out


def _comparison_summary(comparison: PromptComparison) -> list[str]:
    out = ["   Per variant (denominator = cases):"]
    for summary in comparison.summaries:
        reasons = ", ".join(f"{k}={v}" for k, v in summary.reasons.items()) or "-"
        out.append(
            f"     {summary.variant:<16} validated {summary.validated}/{summary.denominator}, "
            f"abstained {summary.abstained}/{summary.denominator}, "
            f"failed {summary.failed}/{summary.denominator}, "
            f"first-attempt accepted {summary.first_attempt_accepted}/{summary.denominator}, "
            f"repairs {summary.repairs}, provider calls {summary.provider_calls}"
        )
        out.append(
            f"       no-call cases {summary.no_call_cases}, unknown-usage cases "
            f"{summary.unknown_usage_cases}, known mock tokens in/out "
            f"{summary.known_input_tokens}/{summary.known_output_tokens}, "
            f"matched expectation {summary.matches_expectation}/{summary.denominator}"
        )
        out.append(f"       reasons: {reasons}")
    p10 = [o for o in comparison.observations if o.case_id == "P10"]
    check(all(o.observed_final == "validated" for o in p10), "P10 passes structural checks")
    out += [
        "   P10 (human label: unsupported_claim) is validated by both variants: the reply has",
        "   the right shape and a known ID, but E-002 never says anything was refunded.",
        "   Membership is not truth. These scripts were written to show validator behavior;",
        "   they do not show that either prompt works better with a real model.",
    ]
    return out


# --- 3. validation, repair, tool ---------------------------------------------------------


async def _run(
    fixtures: Fixtures, scenario_id: str, ids: tuple[str, ...] = MAIN_EVIDENCE
) -> tuple[ExplanationOutcome, MockProvider]:
    provider = MockProvider(fixtures.scenarios[scenario_id])
    time = FakeTime()
    outcome = await explain(fixtures.context(ids), provider, sleep=time.sleep, clock=time.clock)
    return outcome, provider


async def _section_validation(fixtures: Fixtures) -> list[str]:
    context = fixtures.context()
    valid_text = _first_text(fixtures.scenarios["valid"])
    explanation = validate_explanation(valid_text, allowed_ids=context.ids)
    out = [
        "",
        "3. Structured output: syntax -> schema -> evidence membership",
        f"   Valid reply -> validated: evidence_ids={explanation.evidence_ids} "
        f"summary={explanation.summary!r}",
    ]
    for label, text in (
        ("Missing 'caveats' field", _first_text(fixtures.scenarios["schema_invalid_then_valid"])),
        ("Cites E-999", _first_text(fixtures.scenarios["unknown_evidence_then_valid"])),
        ("Prose around the JSON", _first_text(fixtures.scenarios["malformed_twice"])),
        ("Same JSON, lower-case id", valid_text.replace("E-001", "e-001")),
    ):
        try:
            validate_explanation(text, allowed_ids=context.ids)
        except ExplanationValidationError as err:
            out.append(f"   {label} -> rejected: {err.category} ({err})")
        else:
            raise DemoCheckError(f"{label} should be rejected")

    repaired, _ = await _run(fixtures, "unknown_evidence_then_valid")
    exhausted, exhausted_provider = await _run(fixtures, "malformed_twice")
    check(repaired.status == "validated" and repaired.repair_count == 1, "repair succeeds")
    check(exhausted.reason_code == "invalid_output", "second invalid reply abstains")
    out += [
        f"   Unknown ID, then valid repair -> {_outcome(repaired)}",
        f"   Invalid, then invalid repair -> {_outcome(exhausted)}; "
        f"steps left unused: {exhausted_provider.remaining_steps}",
    ]
    for scenario_id in ("refusal", "truncated"):
        outcome, _ = await _run(fixtures, scenario_id)
        check(outcome.status == "abstained" and outcome.repair_count == 0, scenario_id)
        out.append(
            f"   {scenario_id.capitalize()} with valid-looking JSON -> {_outcome(outcome)}; "
            f"facts kept: {', '.join(f.id for f in outcome.facts)}"
        )

    out += await _tool_trace(fixtures)
    return out


async def _tool_trace(fixtures: Fixtures) -> list[str]:
    requests: list[ProviderRequest] = []

    class Recording(MockProvider):
        async def generate(self, request: ProviderRequest) -> ProviderResult:
            requests.append(request)
            return await super().generate(request)

    provider = Recording(fixtures.scenarios["tool_then_valid"])
    time = FakeTime()
    outcome = await explain(
        fixtures.context(TOOL_EVIDENCE), provider, sleep=time.sleep, clock=time.clock
    )
    check(outcome.status == "validated" and outcome.tool_count == 1, "tool then valid")
    follow_up = requests[1]
    tool_use = follow_up.messages[1].content[0]
    tool_result = follow_up.messages[2].content[0]
    check(isinstance(tool_use, ToolUseBlock), "tool_use block appended")
    out = [
        "   Tool trace (single read-only tool, at most one dispatch):",
        f"     call 1 -> stop_reason=tool_use: {tool_use.name}({_args(tool_use)}) "  # type: ignore[union-attr]
        f"id={tool_use.id}",  # type: ignore[union-attr]
        "     application checks name, arguments and ID, then dispatches 1 lookup",
        f"     call 2 messages: {_roles(follow_up)} (tool_result for {tool_result.tool_use_id})",  # type: ignore[union-attr]
        f"     final -> {_outcome(outcome)}",
    ]
    for scenario_id, label in (
        ("tool_repeated", "Second tool request"),
        ("tool_unknown", "Unknown tool 'delete_transactions'"),
    ):
        rejected, _ = await _run(fixtures, scenario_id, TOOL_EVIDENCE)
        check(rejected.reason_code == "tool_rejected", scenario_id)
        out.append(f"   {label} -> {_outcome(rejected)}")
    return out


def _args(block: ToolUseBlock) -> str:
    return ", ".join(f"{key}={value!r}" for key, value in block.arguments.items())


def _first_text(scenario: MockScenario) -> str:
    step = scenario.steps[0]
    return "".join(getattr(block, "text", "") for block in getattr(step, "content", ()))


# --- 4. retries and streams --------------------------------------------------------------


async def _section_reliability(fixtures: Fixtures) -> list[str]:
    policy = RetryPolicy()
    out = [
        "",
        "4. Reliability: bounded retries (fake sleep) and stream terminal handling",
        f"   Policy: max_attempts={policy.max_attempts} initial_delay_s={policy.initial_delay_s} "
        f"max_delay_s={policy.max_delay_s} deadline_s={policy.deadline_s} "
        f"max_provider_calls={policy.max_provider_calls}",
        "   Wait after failed attempt n = max(min(max_delay_s, initial_delay_s * 2**(n-1)), "
        "retry_after hint)",
        f"   Backoff alone: {policy.backoff_s(1)}, {policy.backoff_s(2)}; "
        "transient_then_valid's rate limit sends a 0.2 s hint, so its first wait is 0.2",
    ]
    check(
        (policy.backoff_s(1), policy.backoff_s(2)) == (0.1, 0.2),
        "backoff follows the documented exponential rule",
    )
    context = fixtures.context()
    expected = {
        "transient_then_valid": ("validated", 3, [0.2, 0.2]),
        "outage": ("unavailable", 3, [0.1, 0.2]),
        "permanent": ("auth", 1, []),
    }
    for scenario_id, (status, calls, sleeps) in expected.items():
        provider = MockProvider(fixtures.scenarios[scenario_id])
        time = FakeTime()
        try:
            outcome = await explain(context, provider, sleep=time.sleep, clock=time.clock)
            observed, result = outcome.status, _outcome(outcome)
        except ExplanationFailure as failure:
            observed = failure.code
            result = f"failed code={failure.code} attempts={failure.attempts} (safe stop)"
        check(
            (observed, provider.call_count, time.sleeps) == (status, calls, sleeps),
            f"retry trace for {scenario_id}",
        )
        out.append(
            f"   {scenario_id:<20} sleeps={time.sleeps} calls={provider.call_count} -> {result}"
        )

    previews: list[PreviewChunk] = []
    provider = MockProvider(fixtures.scenarios["stream_valid"])
    streamed = await stream_explanation(context, provider, on_preview=previews.append)
    check(streamed.status == "validated", "complete stream validates")
    out.append(
        f"   Stream: {len(previews)} preview chunks labeled {previews[0].label!r}, "
        f"then stop -> {_stream(streamed)}"
    )
    for scenario_id in ("stream_missing_terminal", "stream_error_after_partial"):
        provider = MockProvider(fixtures.scenarios[scenario_id])
        outcome = await stream_explanation(context, provider)
        check(outcome.status != "validated", scenario_id)
        out.append(
            f"   {scenario_id:<27} -> {_stream(outcome)} (closed {provider.streams_closed}x)"
        )
    out.append(await _cancelled_stream(context))
    return out


async def _cancelled_stream(context: EvidenceContext) -> str:
    closes = 0
    delivered = asyncio.Event()

    async def hanging() -> AsyncIterator[object]:
        nonlocal closes
        try:
            yield StreamStart(model="mock-v1")
            yield TextDelta(seq=0, text='{"summary": "The imp')
            delivered.set()
            await asyncio.Event().wait()
        finally:
            closes += 1

    task = asyncio.create_task(collect_stream(hanging(), context=context))
    await delivered.wait()
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        cancelled = True
    else:
        cancelled = False
    check(cancelled and closes == 1, "cancelled stream propagates and closes once")
    return (
        "   Cancelled stream after 1 chunk -> CancelledError propagated, iterator closed "
        f"{closes}x, no explanation"
    )


def _outcome(outcome: ExplanationOutcome) -> str:
    reason = f" reason={outcome.reason_code.value}" if outcome.reason_code else ""
    return (
        f"{outcome.status}{reason} attempts={outcome.attempts} "
        f"repairs={outcome.repair_count} tools={outcome.tool_count}"
    )


def _stream(outcome: StreamOutcome) -> str:
    detail = outcome.reason_code.value if outcome.reason_code else outcome.error_code or ""
    return f"{outcome.status}{' ' + detail if detail else ''} terminal={outcome.terminal}"


def _usage(usage: Any) -> str:
    if usage.provider_calls == 0:
        return "no call"
    if not usage.usage_complete:
        return "unknown"
    return f"{usage.input_tokens}/{usage.output_tokens}"


# --- 5. API ------------------------------------------------------------------------------


def _section_api(fixtures: Fixtures) -> list[str]:
    time = FakeTime()
    service = ExplainService(
        facts=fixtures.facts,
        cases=fixtures.explain_cases,
        scenarios=fixtures.scenarios,
        sleep=time.sleep,
        clock=time.clock,
    )
    out = ["", "5. POST /explain (in-process app, no server, no key, temporary database)"]
    with tempfile.TemporaryDirectory() as tmp:
        settings = Settings(db_path=Path(tmp) / "week04-demo.sqlite3")
        app = create_app(settings, merchant_transport=_no_upstream(), explain_service=service)
        with TestClient(app, raise_server_exceptions=False) as client:
            for case_id, expected in (
                ("valid", 200),
                ("refusal", 200),
                ("unknown-evidence", 200),
                ("outage", 503),
                ("timeout", 504),
                ("does-not-exist", 404),
            ):
                response = client.post("/explain", json={"case_id": case_id})
                check(response.status_code == expected, f"/explain {case_id}")
                out.append(f'   {{"case_id": "{case_id}"}} -> {_api_line(response)}')
            bad = client.post("/explain", json={"case_id": "valid", "model": "x"})
            check(bad.status_code == 422, "extra field rejected")
            out.append(f'   {{"case_id": "valid", "model": "x"}} -> {_api_line(bad)}')
    out.append("   A 200 with status=abstained is not a validated explanation.")
    return out


def _api_line(response: httpx.Response) -> str:
    body = response.json()
    if body["ok"]:
        data = body["data"]
        reason = f" reason={data['reason']}" if data["reason"] else ""
        has = "explanation" if data["explanation"] else "no explanation"
        return (
            f"{response.status_code} status={data['status']}{reason}, {has}, "
            f"{len(data['facts'])} facts, usage source={data['usage']['source']} "
            f"complete={data['usage']['usage_complete']}, attempts={data['attempts']}"
        )
    return f"{response.status_code} error={body['error']['code']}: {body['error']['message']}"


def _no_upstream() -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("the merchant upstream must not be called")

    return httpx.MockTransport(handler)


def _relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


if __name__ == "__main__":
    raise SystemExit(main())
