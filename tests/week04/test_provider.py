"""D01: provider contract and deterministic mock provider."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from week04_support import (
    LOOKUP_TOOL,
    REPO_ROOT,
    VALID_TEXT,
    error_step,
    make_request,
    run,
    text_step,
    tool_step,
    user,
)

from agentic_ai_lab.foundations.csv_import import load_transactions
from agentic_ai_lab.foundations.models import sum_by_currency
from agentic_ai_lab.models.mock_provider import (
    MockProvider,
    MockScriptError,
    MockScriptExhaustedError,
    load_scenarios,
    scenario,
)
from agentic_ai_lab.models.provider import (
    MAX_OUTPUT_TOKENS,
    PROVIDER_ERROR_MESSAGES,
    Message,
    Provider,
    ProviderError,
    ProviderResult,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
    Usage,
    summarize_usage,
)
from agentic_ai_lab.models.strict_json import FixtureError, StrictJsonError, loads_strict

MOCK_USAGE = Usage(input_tokens=10, output_tokens=5, source="mock")


def _result(**overrides: Any) -> ProviderResult:
    values: dict[str, Any] = {
        "content": (TextBlock(text="hello"),),
        "stop_reason": "complete",
        "usage": MOCK_USAGE,
        "model": "mock-v1",
    }
    values.update(overrides)
    return ProviderResult(**values)


def _tool_use(tool_id: str = "toolu_01") -> ToolUseBlock:
    return ToolUseBlock(id=tool_id, name="lookup_evidence", arguments={"evidence_id": "E-001"})


# --- request contract -------------------------------------------------------------------


def test_valid_request_keeps_fields() -> None:
    request = make_request()
    assert request.model == "mock-v1"
    assert request.max_tokens == 256
    assert request.tools == ()
    assert request.messages[0].role == "user"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("system", ""),
        ("system", "   "),
        ("model", ""),
        ("model", " "),
        ("prompt_version", ""),
        ("messages", ()),
        ("max_tokens", 0),
        ("max_tokens", -1),
        ("max_tokens", MAX_OUTPUT_TOKENS + 1),
        ("max_tokens", "256"),
        ("max_tokens", True),
        ("max_tokens", 256.0),
    ],
)
def test_request_rejects_invalid_fields(field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        make_request(**{field: value})


def test_request_rejects_unknown_fields_and_credentials() -> None:
    with pytest.raises(ValidationError):
        make_request(api_key="sk-not-a-real-key")
    with pytest.raises(ValidationError):
        make_request(base_url="http://example.invalid")


def test_request_is_immutable() -> None:
    request = make_request()
    with pytest.raises(ValidationError):
        request.model = "other"  # type: ignore[misc]


def test_messages_must_start_and_end_with_user_and_alternate() -> None:
    assistant = Message(role="assistant", content=(TextBlock(text="ok"),))
    with pytest.raises(ValidationError, match="start and end with a user turn"):
        make_request(messages=(assistant, user()))
    with pytest.raises(ValidationError, match="start and end with a user turn"):
        make_request(messages=(user(), assistant))
    with pytest.raises(ValidationError, match="alternate"):
        make_request(messages=(user(), user()))
    make_request(messages=(user(), assistant, user()))


def test_roles_are_limited() -> None:
    with pytest.raises(ValidationError):
        Message(role="system", content=(TextBlock(text="x"),))  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        Message(role="user", content=())


def test_unknown_block_type_fails_explicitly() -> None:
    with pytest.raises(ValidationError):
        Message.model_validate_json(
            '{"role": "user", "content": [{"type": "image", "source": "x"}]}'
        )


def test_tool_blocks_belong_to_the_right_role() -> None:
    with pytest.raises(ValidationError, match="assistant"):
        Message(role="user", content=(_tool_use(),))
    with pytest.raises(ValidationError, match="user"):
        Message(role="assistant", content=(ToolResultBlock(tool_use_id="toolu_01", data="x"),))


def _tool_conversation(result_id: str = "toolu_01") -> tuple[Message, ...]:
    return (
        user(),
        Message(role="assistant", content=(_tool_use(),)),
        Message(role="user", content=(ToolResultBlock(tool_use_id=result_id, data="{}"),)),
    )


def test_tool_result_must_match_previous_tool_use() -> None:
    request = make_request(messages=_tool_conversation(), tools=(LOOKUP_TOOL,))
    assert isinstance(request.messages[2].content[0], ToolResultBlock)
    with pytest.raises(ValidationError, match="tool_result"):
        make_request(messages=_tool_conversation("toolu_99"), tools=(LOOKUP_TOOL,))


def test_tool_use_must_name_a_declared_tool() -> None:
    with pytest.raises(ValidationError, match="does not declare"):
        make_request(messages=_tool_conversation())


def test_tool_use_needs_an_answer_in_the_next_turn() -> None:
    messages = (
        user(),
        Message(role="assistant", content=(_tool_use(),)),
        user("no tool result here"),
    )
    with pytest.raises(ValidationError, match="needs a tool_result"):
        make_request(messages=messages, tools=(LOOKUP_TOOL,))


def test_duplicate_tool_names_rejected() -> None:
    with pytest.raises(ValidationError, match="unique"):
        make_request(tools=(LOOKUP_TOOL, LOOKUP_TOOL))


# --- result contract --------------------------------------------------------------------


def test_result_keeps_multiple_blocks_in_order() -> None:
    result = _result(
        content=(TextBlock(text="first "), _tool_use(), TextBlock(text="second")),
        stop_reason="tool_use",
    )
    assert [block.type for block in result.content] == ["text", "tool_use", "text"]
    assert result.text == "first second"


@pytest.mark.parametrize("stop", [None, "", "end_turn", "max_tokens", "stop", "COMPLETE"])
def test_missing_or_unknown_stop_reason_is_rejected(stop: object) -> None:
    with pytest.raises(ValidationError):
        _result(stop_reason=stop)


def test_stop_reason_is_required() -> None:
    with pytest.raises(ValidationError):
        ProviderResult(content=(), usage=MOCK_USAGE, model="mock-v1")  # type: ignore[call-arg]


def test_tool_blocks_need_tool_use_stop_and_back() -> None:
    with pytest.raises(ValidationError, match="tool_use stop"):
        _result(content=(_tool_use(),), stop_reason="complete")
    with pytest.raises(ValidationError, match="needs a tool_use block"):
        _result(stop_reason="tool_use")


def test_result_rejects_tool_result_blocks() -> None:
    with pytest.raises(ValidationError):
        _result(content=(ToolResultBlock(tool_use_id="toolu_01", data="x"),))


# --- usage ------------------------------------------------------------------------------


@pytest.mark.parametrize("value", [-1, "5", 5.0, True], ids=["negative", "string", "float", "bool"])
def test_usage_counts_are_strict(value: object) -> None:
    with pytest.raises(ValidationError):
        Usage(input_tokens=value, output_tokens=1, source="mock")  # type: ignore[arg-type]


def test_usage_keeps_missing_counts_as_none() -> None:
    usage = Usage(input_tokens=None, output_tokens=7, source="provider")
    assert usage.input_tokens is None
    assert not usage.complete
    with pytest.raises(ValidationError):
        Usage(input_tokens=1, output_tokens=1, source="estimate")  # type: ignore[arg-type]


def test_usage_summary_marks_unknown_counts() -> None:
    summary = summarize_usage(
        [MOCK_USAGE, Usage(input_tokens=3, output_tokens=None, source="mock")]
    )
    assert summary.input_tokens == 13
    assert summary.output_tokens == 5
    assert summary.usage_complete is False
    assert summary.provider_calls == 2
    assert summary.source == "mock"


def test_usage_summary_failed_call_is_unknown_not_zero() -> None:
    summary = summarize_usage([None])
    assert summary.input_tokens is None
    assert summary.output_tokens is None
    assert summary.usage_complete is False
    assert summary.source == "none"


def test_usage_summary_no_calls_and_mixed_sources() -> None:
    empty = summarize_usage([])
    assert (empty.provider_calls, empty.input_tokens, empty.usage_complete) == (0, 0, True)
    mixed = summarize_usage([MOCK_USAGE, Usage(input_tokens=1, output_tokens=1, source="provider")])
    assert mixed.source == "mixed"
    assert mixed.usage_complete is True


# --- errors -----------------------------------------------------------------------------


@pytest.mark.parametrize("code", sorted(PROVIDER_ERROR_MESSAGES))
def test_every_error_code_has_a_fixed_message(code: str) -> None:
    error = ProviderError(code)  # type: ignore[arg-type]
    assert str(error) == PROVIDER_ERROR_MESSAGES[code]
    assert error.message == str(error)
    assert error.retryable is (code in {"rate_limited", "overloaded", "unavailable"})


@pytest.mark.parametrize("code", ["not_configured", "auth", "invalid_request", "timeout"])
def test_permanent_codes_cannot_be_retryable(code: str) -> None:
    with pytest.raises(ValueError, match="never retryable"):
        ProviderError(code, retryable=True)  # type: ignore[arg-type]


def test_retryable_code_can_be_marked_permanent() -> None:
    assert ProviderError("unavailable", retryable=False).retryable is False


@pytest.mark.parametrize("hint", [0, -1, float("nan"), float("inf"), 61, True, "1"])
def test_retry_hint_must_be_bounded(hint: object) -> None:
    with pytest.raises(ValueError, match="retry_after_s"):
        ProviderError("rate_limited", retry_after_s=hint)  # type: ignore[arg-type]


def test_unknown_error_code_rejected() -> None:
    with pytest.raises(ValueError, match="unknown"):
        ProviderError("exploded")  # type: ignore[arg-type]


def test_error_repr_has_no_upstream_detail() -> None:
    error = ProviderError("rate_limited", retry_after_s=2)
    assert repr(error) == "ProviderError(code='rate_limited', retryable=True, retry_after_s=2.0)"
    assert error.args == (PROVIDER_ERROR_MESSAGES["rate_limited"],)


# --- mock provider ----------------------------------------------------------------------


def test_mock_satisfies_provider_protocol() -> None:
    provider = MockProvider(scenario("s", [text_step()]))
    assert isinstance(provider, Provider)
    assert provider.kind == "mock"
    assert provider.model == "mock-v1"


def test_mock_returns_scripted_steps_in_order() -> None:
    provider = MockProvider(scenario("s", [text_step("first"), text_step("second")]))
    first = run(provider.generate(make_request()))
    second = run(provider.generate(make_request()))
    assert (first.text, second.text) == ("first", "second")
    assert first.usage.source == "mock"
    assert first.request_id == "mock-1"
    assert provider.call_count == 2
    assert provider.remaining_steps == 0


def test_mock_exhaustion_is_explicit() -> None:
    provider = MockProvider(scenario("s", [text_step()]))
    run(provider.generate(make_request()))
    with pytest.raises(MockScriptExhaustedError) as info:
        run(provider.generate(make_request()))
    assert info.value.call_number == 2
    assert provider.call_count == 2


def test_mock_raises_scripted_errors() -> None:
    provider = MockProvider(scenario("s", [error_step("rate_limited", retry_after_s=0.5)]))
    with pytest.raises(ProviderError) as info:
        run(provider.generate(make_request()))
    assert info.value.code == "rate_limited"
    assert info.value.retry_after_s == 0.5


def test_mock_rejects_other_models() -> None:
    provider = MockProvider(scenario("s", [text_step()]))
    with pytest.raises(ProviderError) as info:
        run(provider.generate(make_request(model="other-model")))
    assert info.value.code == "invalid_request"


def test_mock_state_is_per_instance_and_deterministic() -> None:
    script = scenario("s", [text_step("a"), tool_step()])
    one, two = MockProvider(script), MockProvider(script)
    results_one = [run(one.generate(make_request())) for _ in range(2)]
    first_two = run(two.generate(make_request()))
    assert first_two == results_one[0]
    assert one.call_count == 2
    assert two.call_count == 1
    again = MockProvider(script)
    assert [run(again.generate(make_request())) for _ in range(2)] == results_one


def test_mock_call_log_has_no_message_text() -> None:
    provider = MockProvider(scenario("s", [text_step()]))
    run(provider.generate(make_request(messages=(user("SENTINEL-SECRET-TEXT"),))))
    record = provider.calls[0]
    assert record.method == "generate"
    assert record.prompt_version == "test-v1"
    assert record.message_count == 1
    assert "SENTINEL" not in repr(provider.calls)


def test_mock_step_kind_mismatch_is_a_script_error() -> None:
    stream_script = scenario(
        "s", [{"kind": "stream", "events": [{"type": "start", "model": "mock-v1"}]}]
    )
    with pytest.raises(MockScriptError):
        run(MockProvider(stream_script).generate(make_request()))
    with pytest.raises(MockScriptError):
        MockProvider(scenario("s", [text_step()])).stream(make_request())


def test_mock_stream_replays_and_closes() -> None:
    events = [
        {"type": "start", "model": "mock-v1"},
        {"type": "text_delta", "seq": 0, "text": "hi"},
        {"type": "stop", "reason": "complete", "usage": {**MOCK_USAGE.model_dump()}},
    ]
    provider = MockProvider(scenario("s", [{"kind": "stream", "events": events}]))

    async def consume() -> list[str]:
        return [event.type async for event in provider.stream(make_request())]

    assert run(consume()) == ["start", "text_delta", "stop"]
    assert provider.streams_closed == 1
    assert provider.calls[0].method == "stream"


def test_scenario_usage_must_be_labeled_mock() -> None:
    step = text_step()
    step["usage"]["source"] = "provider"
    with pytest.raises(ValidationError, match="source 'mock'"):
        scenario("s", [step])


@pytest.mark.parametrize(
    "step",
    [
        {"kind": "result", "content": [], "stop_reason": "end_turn", "usage": None},
        {"kind": "magic"},
        {"kind": "error", "code": "auth", "retryable": True},
        {"kind": "error", "code": "rate_limited", "retry_after_s": 1000},
        {**text_step(), "extra": 1},
    ],
    ids=["raw-stop", "unknown-kind", "retryable-auth", "huge-hint", "extra-field"],
)
def test_invalid_scenario_steps_rejected(step: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        scenario("s", [step])


class _BlockSdkImport:
    """A meta path finder that fails any import of the `anthropic` SDK."""

    def find_spec(self, name: str, path: object = None, target: object = None) -> None:
        if name == "anthropic" or name.startswith("anthropic."):
            raise AssertionError("the mock path imported the Claude SDK")
        return None


def test_mock_works_without_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        monkeypatch.delenv(name)
    # Other tests in this process may have imported the SDK already; hide it and block a
    # fresh import, so this test proves the mock path never needs it, in any test order.
    for module in [m for m in sys.modules if m == "anthropic" or m.startswith("anthropic.")]:
        monkeypatch.delitem(sys.modules, module)
    monkeypatch.setattr(sys, "meta_path", [_BlockSdkImport(), *sys.meta_path])
    provider = MockProvider(scenario("s", [text_step()]))
    assert run(provider.generate(make_request())).text == VALID_TEXT
    assert "anthropic" not in sys.modules


# --- fixtures ---------------------------------------------------------------------------


def test_scenario_fixture_loads(fixture_dir: Path) -> None:
    scenarios = load_scenarios(fixture_dir / "provider_responses.json")
    assert "valid" in scenarios
    assert scenarios["outage"].steps[0].kind == "error"
    assert all(s.id == key for key, s in scenarios.items())


def test_scenario_fixture_runs_deterministically(fixture_dir: Path) -> None:
    scenarios = load_scenarios(fixture_dir / "provider_responses.json")
    first = run(MockProvider(scenarios["valid"]).generate(make_request()))
    second = run(MockProvider(scenarios["valid"]).generate(make_request()))
    assert first == second
    assert first.usage == Usage(input_tokens=120, output_tokens=40, source="mock")


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("{", "malformed JSON"),
        ('{"version": "provider-responses-v1", "version": "x"}', "duplicate key"),
        ('{"version": NaN}', "non standard constant"),
        (
            '{"version": "provider-responses-v1", "provenance": "model_output", "scenarios": []}',
            "provenance",
        ),
    ],
)
def test_scenario_loader_rejects_bad_files(tmp_path: Path, text: str, message: str) -> None:
    path = tmp_path / "provider_responses.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(FixtureError, match=message):
        load_scenarios(path)


def test_scenario_loader_rejects_duplicate_ids(tmp_path: Path, fixture_dir: Path) -> None:
    data = json.loads((fixture_dir / "provider_responses.json").read_text(encoding="utf-8"))
    data["scenarios"].append(data["scenarios"][0])
    path = tmp_path / "provider_responses.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(FixtureError, match="duplicate scenario id"):
        load_scenarios(path)


def test_scenario_loader_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FixtureError, match="file not found"):
        load_scenarios(tmp_path / "absent.json")


def test_strict_json_rejects_ambiguity() -> None:
    assert loads_strict(' {"a": 1} ') == {"a": 1}
    for bad in ('{"a": 1, "a": 2}', '{"a": Infinity}', "{} {}", "```json\n{}\n```"):
        with pytest.raises(StrictJsonError):
            loads_strict(bad)


def test_ledger_facts_match_the_week01_importer(fixture_dir: Path) -> None:
    """E-001 and E-004 are checked against deterministic Week 01 code, never a model."""
    facts = json.loads((fixture_dir / "ledger_facts.json").read_text(encoding="utf-8"))
    by_id = {fact["id"]: fact for fact in facts["facts"]}
    imported = load_transactions(REPO_ROOT / "fixtures" / "synthetic" / "transactions.csv")
    assert by_id["E-001"]["value"] == str(len(imported.records))
    assert f"accepted {len(imported.records)} " in by_id["E-001"]["text"]
    assert f"rejected {len(imported.errors)} rows" in by_id["E-001"]["text"]
    gbp = sum_by_currency(imported.records)["GBP"]
    assert Decimal(by_id["E-004"]["value"]) == gbp
    assert str(gbp) in by_id["E-004"]["text"]
    assert {"E-001", "E-002", "E-003"} <= set(by_id)
    assert not any(fact_id.startswith("txn-") for fact_id in by_id)


# --- import without network or key -----------------------------------------------------


def test_week04_modules_import_without_network_or_key() -> None:
    script = (
        "import socket, sys\n"
        "def blocked(*a, **k): raise SystemExit('network used')\n"
        "socket.socket.connect = blocked\n"
        "socket.create_connection = blocked\n"
        "socket.getaddrinfo = blocked\n"
        "import agentic_ai_lab.models.provider, agentic_ai_lab.models.mock_provider\n"
        "import agentic_ai_lab.models.stream, agentic_ai_lab.models.strict_json\n"
        "import agentic_ai_lab.models.prompts, agentic_ai_lab.models.structured\n"
        "import agentic_ai_lab.models.retry, agentic_ai_lab.models.prompt_comparison\n"
        "import agentic_ai_lab.api.llm_routes, agentic_ai_lab.api.main\n"
        "import agentic_ai_lab.models.claude_provider\n"
        "assert 'anthropic' not in sys.modules\n"
        "print('ok')\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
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
