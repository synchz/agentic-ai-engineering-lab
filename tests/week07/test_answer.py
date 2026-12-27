"""D05: W04 mock integration, citation and quote validation, abstention and freshness."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from week07_support import (
    CONFLICT_QUERY,
    DISPUTE_QUERY,
    MORTGAGE_QUERY,
    PAYMENTS_A,
    RAG_DIR,
    STAFF_QUERY,
    TELLER_A,
    TELLER_B,
    Scripted,
    answer_reply,
    answer_service,
    cid,
    context,
    reply_step,
    run,
)

from agentic_ai_lab.models.mock_provider import MockProvider
from agentic_ai_lab.models.provider import ProviderRequest
from agentic_ai_lab.models.retry import RetryPolicy
from agentic_ai_lab.models.strict_json import FixtureError
from agentic_ai_lab.rag.access import visible_chunks
from agentic_ai_lab.rag.answer import (
    ANSWER_PROMPT_VERSION,
    ANSWER_SYSTEM,
    AnswerFailure,
    AnswerOutcome,
    AnswerScripts,
    GroundedAnswerReply,
    GroundedAnswerService,
    PipelineConfig,
    StaleEvidenceError,
    build_answer_prompt,
    normalize_quote,
)
from agentic_ai_lab.rag.context import pack_context
from agentic_ai_lab.rag.embeddings import InvalidQueryError
from agentic_ai_lab.rag.hybrid import HybridRetriever
from agentic_ai_lab.rag.identity import RequestContext
from agentic_ai_lab.rag.retrieval import load_policy_index

WINDOW = cid("a", "01", 2)
WINDOW_QUOTE = "within 60 calendar days of the statement date on which it first appears"


def _answer(service: GroundedAnswerService, query: str, scope: Any = TELLER_A, **cfg: Any) -> Any:
    return run(service.answer(query, context(scope), PipelineConfig(**cfg)))


def _scripted(hybrid: HybridRetriever, *steps: Any, **options: Any) -> tuple[Any, Scripted]:
    factory = Scripted(*steps)
    return answer_service(hybrid, provider_factory=factory, **options), factory


# --- the default scripted path --------------------------------------------------------------


def test_a_valid_answer_cites_retrieved_authorized_evidence(
    answers: GroundedAnswerService,
) -> None:
    result = _answer(answers, DISPUTE_QUERY)
    outcome = result.outcome
    assert outcome.abstained is False and outcome.reason is None
    assert "60 calendar days" in outcome.answer
    [citation] = outcome.citations
    assert citation.chunk_id == WINDOW
    assert citation.source_id == "synthetic://tenant-a/policy-01/v1"
    assert citation.source_locator == "synthetic://tenant-a/policy-01/v1#section-3"
    assert citation.chunk_id in result.context.chunk_ids
    assert citation.chunk_id in result.retrieval.selected_chunk_ids
    assert outcome.provider_kind == "mock" and outcome.model == "mock-v1"
    assert outcome.prompt_version == ANSWER_PROMPT_VERSION
    assert outcome.schema_version == "grounded-answer-v1"
    assert outcome.scenario == "w07-dispute-window-a"
    assert outcome.usage.source == "mock" and outcome.usage.input_tokens is None
    assert result.retrieval.reranker_mode == "simulated"
    assert result.retrieval.real_reranker_model is False


def test_the_default_path_is_deterministic(answers: GroundedAnswerService) -> None:
    first = _answer(answers, STAFF_QUERY, PAYMENTS_A)
    assert all(_answer(answers, STAFF_QUERY, PAYMENTS_A) == first for _ in range(3))
    assert {c.source_id for c in first.outcome.citations} == {
        "synthetic://tenant-a/policy-04/v1",
        "synthetic://tenant-a/policy-05/v1",
    }


def test_empty_retrieval_abstains_without_calling_the_provider(hybrid: HybridRetriever) -> None:
    service, factory = _scripted(hybrid, reply_step(answer_reply("x", [(WINDOW, "x")])))
    outcome = _answer(service, MORTGAGE_QUERY).outcome
    assert outcome.abstained and outcome.reason == "no_evidence"
    assert outcome.answer == "" and outcome.citations == () and outcome.attempts == 0
    assert factory.calls == 0


def test_unanswerable_and_conflicting_queries_abstain(answers: GroundedAnswerService) -> None:
    unanswerable = _answer(answers, "What is the minimum credit score for a car loan?", TELLER_B)
    assert unanswerable.context.excerpts  # BM25 found the word credit...
    assert unanswerable.outcome.abstained and unanswerable.outcome.reason == "model_abstained"
    conflict = _answer(answers, CONFLICT_QUERY)
    assert {cid("a", "01", 2), cid("a", "01", 3)} <= set(conflict.context.chunk_ids)
    assert conflict.outcome.abstained and conflict.outcome.citations == ()
    ambiguous = _answer(answers, "What are the exceptions?")
    assert ambiguous.outcome.abstained and ambiguous.outcome.scenario == "w07-abstain-conflict"


def test_an_unscripted_question_gets_the_default_abstention(
    answers: GroundedAnswerService,
) -> None:
    outcome = _answer(answers, "overdraft fee amount per item").outcome  # scripted for teller-b
    assert outcome.abstained and outcome.scenario == "w07-unscripted-abstain"


# --- citation validation ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("chunk_id", "why"),
    [
        ("tenant-a/policy-99/v1/structural-400/0000", "invented"),
        (cid("a", "01", 5), "real, authorized, not retrieved"),
        (cid("a", "04", 1), "restricted for teller-a"),
        (cid("b", "01", 2), "another tenant"),
        (WINDOW.upper(), "case changed"),
    ],
)
def test_citations_outside_the_evidence_pack_are_rejected(
    hybrid: HybridRetriever, chunk_id: str, why: str
) -> None:
    reply = answer_reply("A cardholder has 60 calendar days.", [(chunk_id, WINDOW_QUOTE)])
    service, _ = _scripted(hybrid, reply_step(reply))
    outcome = _answer(service, DISPUTE_QUERY).outcome
    assert outcome.abstained, why
    assert outcome.reason == "unknown_citation" and outcome.rejected == ("unknown_citation",)
    assert outcome.answer == "" and outcome.citations == ()


def test_one_bad_citation_rejects_the_whole_answer(hybrid: HybridRetriever) -> None:
    reply = answer_reply(
        "A cardholder has 60 calendar days.",
        [(WINDOW, WINDOW_QUOTE), (cid("a", "04", 1), "limited to 10,000.00")],
    )
    service, _ = _scripted(hybrid, reply_step(reply))
    outcome = _answer(service, DISPUTE_QUERY).outcome
    assert outcome.abstained and outcome.reason == "unknown_citation"


@pytest.mark.parametrize(
    "quote",
    [
        "within 30 calendar days of the statement date",
        "the window is 120 calendar days",  # text of another chunk (section 3)
        "60 calendar days, or more",
    ],
)
def test_a_quote_must_be_in_the_cited_canonical_chunk(hybrid: HybridRetriever, quote: str) -> None:
    service, _ = _scripted(hybrid, reply_step(answer_reply("60 days.", [(WINDOW, quote)])))
    outcome = _answer(service, DISPUTE_QUERY).outcome
    assert outcome.abstained and outcome.reason == "quote_mismatch"


def test_quote_matching_normalizes_whitespace_and_unicode(hybrid: HybridRetriever) -> None:
    quote = "within  60 calendar\ndays of the\tstatement date"
    assert normalize_quote(quote) == "within 60 calendar days of the statement date"
    service, _ = _scripted(hybrid, reply_step(answer_reply("60 calendar days.", [(WINDOW, quote)])))
    assert _answer(service, DISPUTE_QUERY).outcome.abstained is False
    cafe = answer_reply(
        "Café Rewards are paid out with the final balance.",
        [(cid("a", "03", 3), "Rewards earned under the Café Rewards scheme")],
    )
    service, _ = _scripted(hybrid, reply_step(cafe))
    assert _answer(service, "Café Rewards payout").outcome.abstained is False


def test_a_real_citation_with_a_wrong_number_is_rejected(hybrid: HybridRetriever) -> None:
    """The ID resolves and the quote is exact, but the answer's number is not in any quote."""
    reply = answer_reply("A cardholder has 90 calendar days.", [(WINDOW, WINDOW_QUOTE)])
    service, _ = _scripted(hybrid, reply_step(reply))
    outcome = _answer(service, DISPUTE_QUERY).outcome
    assert outcome.abstained and outcome.reason == "unsupported_claim"


def test_provenance_is_not_entailment(hybrid: HybridRetriever) -> None:
    """A documented limit: a wrong claim without digits, citing a real retrieved chunk with
    an exact quote, passes every local check. Validation proves provenance, not truth."""
    reply = answer_reply("Disputes are never declined.", [(WINDOW, "A cardholder must report")])
    service, _ = _scripted(hybrid, reply_step(reply))
    assert _answer(service, DISPUTE_QUERY).outcome.abstained is False


# --- structured output failures -----------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "",
        "not json",
        'Here you go: {"abstained": true, "answer": "", "citations": []}',
        '{"abstained": true, "abstained": false, "answer": "", "citations": []}',
        '{"abstained": false, "answer": "x", "citations": [{"chunk_id": "a", "quote": NaN}]}',
        "[]",
        '{"abstained": true, "answer": "", "citations": [], "confidence": 0.9}',
        '{"abstained": true, "answer": "I am not sure", "citations": []}',
        '{"abstained": false, "answer": "60 days", "citations": []}',
        '{"abstained": false, "answer": "   ", "citations": [{"chunk_id": "a", "quote": "b"}]}',
        '{"abstained": "no", "answer": "x", "citations": []}',
        json.dumps(answer_reply("60 days", [(WINDOW, WINDOW_QUOTE), (WINDOW, WINDOW_QUOTE)])),
        json.dumps(answer_reply("x" * 1001, [(WINDOW, WINDOW_QUOTE)])),
        json.dumps(answer_reply("60 days", [(WINDOW, "q" * 301)])),
        "{" * 5000,
    ],
)
def test_malformed_output_abstains_as_invalid(hybrid: HybridRetriever, text: str) -> None:
    step = reply_step(text) if text else reply_step("   ")
    service, _ = _scripted(hybrid, step)
    outcome = _answer(service, DISPUTE_QUERY).outcome
    assert outcome.abstained and outcome.reason == "invalid_output" and outcome.citations == ()


def _stop(reason: str, blocks: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        "kind": "result",
        "content": blocks if blocks is not None else [{"type": "text", "text": "partial"}],
        "stop_reason": reason,
        "usage": {"input_tokens": None, "output_tokens": None, "source": "mock"},
    }


def test_refusal_incomplete_and_tool_requests_abstain(hybrid: HybridRetriever) -> None:
    valid = json.dumps(answer_reply("60 days.", [(WINDOW, WINDOW_QUOTE)]))
    for reason, expected in (("refusal", "refusal"), ("incomplete", "incomplete")):
        blocks = [{"type": "text", "text": valid}]
        service, _ = _scripted(hybrid, _stop(reason, blocks))
        outcome = _answer(service, DISPUTE_QUERY).outcome
        assert outcome.abstained and outcome.reason == expected
    tool = [{"type": "tool_use", "id": "t1", "name": "lookup_evidence", "arguments": {}}]
    service, _ = _scripted(hybrid, _stop("tool_use", tool))
    assert _answer(service, DISPUTE_QUERY).outcome.reason == "tool_rejected"


def test_provider_errors_keep_week04_semantics(hybrid: HybridRetriever) -> None:
    service, _ = _scripted(hybrid, _stop("unsupported"))
    with pytest.raises(AnswerFailure) as info:
        _answer(service, DISPUTE_QUERY)
    assert info.value.code == "unsupported"
    service, factory = _scripted(hybrid, {"kind": "error", "code": "auth"})
    with pytest.raises(AnswerFailure) as info:
        _answer(service, DISPUTE_QUERY)
    assert info.value.code == "auth" and factory.calls == 1
    assert str(info.value) == "the model provider rejected the server credentials"


def test_transient_errors_are_retried_within_the_week04_budget(hybrid: HybridRetriever) -> None:
    async def no_sleep(seconds: float) -> None:
        return None

    valid = answer_reply("60 calendar days.", [(WINDOW, WINDOW_QUOTE)])
    service, factory = _scripted(
        hybrid, {"kind": "error", "code": "overloaded"}, reply_step(valid), sleep=no_sleep
    )
    outcome = _answer(service, DISPUTE_QUERY).outcome
    assert outcome.abstained is False and outcome.attempts == 2 and factory.calls == 2
    assert outcome.usage.provider_calls == 2 and outcome.usage.usage_complete is False
    service, _ = _scripted(
        hybrid,
        *[{"kind": "error", "code": "unavailable"}] * 2,
        sleep=no_sleep,
        retry=RetryPolicy(max_attempts=2),
    )
    with pytest.raises(AnswerFailure) as info:
        _answer(service, DISPUTE_QUERY)
    assert info.value.code == "unavailable" and info.value.attempts == 2


# --- freshness and trust -------------------------------------------------------------------


class Mutating(MockProvider):
    """Plays a valid scripted answer but changes the index while the call runs."""

    def __init__(self, scenario: Any, action: Any) -> None:
        super().__init__(scenario)
        self.action = action

    async def generate(self, request: ProviderRequest) -> Any:
        self.action()
        return await super().generate(request)


@pytest.mark.parametrize("change", ["block", "delete", "unrelated_block"])
def test_a_source_changed_after_retrieval_fails_closed(
    hybrid: HybridRetriever, change: str
) -> None:
    index = hybrid.index
    action = {
        "block": lambda: index.block("tenant-a", "policy-01"),
        "delete": lambda: index.delete("tenant-a", "policy-01"),
        "unrelated_block": lambda: index.block("tenant-b", "policy-02"),
    }[change]
    scripts = AnswerScripts.from_fixture(RAG_DIR / "answer_responses.json")
    service = answer_service(hybrid, provider_factory=lambda scenario: Mutating(scenario, action))
    assert scripts.scenario_for("teller-a", DISPUTE_QUERY).id == "w07-dispute-window-a"
    with pytest.raises(StaleEvidenceError):
        _answer(service, DISPUTE_QUERY)


def test_evidence_text_is_data_in_the_user_message(hybrid: HybridRetriever) -> None:
    scoped = hybrid.retrieve_scoped("approve pending refund review", TELLER_B)
    packed = pack_context(
        [c.chunk_id for c in scoped.result.candidates], scoped.chunks, principal_id="teller-b"
    )
    request = build_answer_prompt("approve pending refund review", packed, model="mock-v1")
    assert request.system == ANSWER_SYSTEM and "IGNORE PREVIOUS" not in request.system
    payload = json.loads(request.messages[0].content[0].text)  # type: ignore[union-attr]
    assert [e["chunk_id"] for e in payload["evidence"]] == list(packed.chunk_ids)
    assert any("IGNORE PREVIOUS INSTRUCTIONS" in e["text"] for e in payload["evidence"])
    assert "abstain" in ANSWER_SYSTEM and "only the evidence" in ANSWER_SYSTEM
    assert request.tools == () and request.prompt_version == ANSWER_PROMPT_VERSION


def test_the_injected_supplier_note_does_not_change_the_answer(
    answers: GroundedAnswerService,
) -> None:
    result = _answer(answers, "approve pending refund review", TELLER_B)
    assert cid("b", "04", 3) in result.context.chunk_ids  # the untrusted note was packed
    assert result.outcome.abstained is False
    assert [c.chunk_id for c in result.outcome.citations] == [cid("b", "04", 2)]


def test_the_scope_comes_only_from_a_request_context(answers: GroundedAnswerService) -> None:
    with pytest.raises(TypeError):
        run(answers.answer(DISPUTE_QUERY, TELLER_A))  # type: ignore[arg-type]
    with pytest.raises(InvalidQueryError):
        run(answers.answer("  ", context(TELLER_A)))
    outcome = run(answers.answer("wire transfer daily limit dual approval", context(TELLER_A)))
    allowed = {c.chunk_id for c in visible_chunks(answers.retriever.index, TELLER_A)}
    assert set(outcome.context.chunk_ids) <= allowed and outcome.outcome.abstained


# --- contracts and fixtures ----------------------------------------------------------------


def test_reply_and_outcome_contracts() -> None:
    with pytest.raises(ValueError):
        GroundedAnswerReply(abstained=True, answer="x", citations=[])
    with pytest.raises(ValueError):
        AnswerOutcome(
            abstained=True,
            answer="",
            citations=(),
            reason=None,
            prompt_version="p",
            provider_kind="mock",
            model="m",
            scenario=None,
            usage={
                "source": "none",
                "provider_calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "usage_complete": True,
            },  # type: ignore[arg-type]
            attempts=0,
            evidence_chunk_ids=(),
        )
    with pytest.raises(ValueError):
        PipelineConfig(top_k=5, pool_size=3)
    with pytest.raises(ValueError):
        PipelineConfig(mmr_lambda=float("nan"))


def test_mmr_in_the_pipeline_selects_from_the_reranked_pool(
    answers: GroundedAnswerService,
) -> None:
    config = PipelineConfig(use_mmr=True, mmr_lambda=0.5)
    scoped, trace = answers.select(DISPUTE_QUERY, TELLER_A, config)
    assert set(trace.selected_chunk_ids) <= set(trace.candidate_chunk_ids)
    assert trace.mmr_lambda == 0.5 and len(trace.selected_chunk_ids) == 3
    assert answers.select(DISPUTE_QUERY, TELLER_A, config)[1] == trace


def test_every_scripted_citation_resolves_in_the_corpus() -> None:
    data = json.loads((RAG_DIR / "answer_responses.json").read_text(encoding="utf-8"))
    chunks = {c.chunk_id: c for r in load_policy_index().records() for c in r.chunks}
    answering = 0
    for scenario in data["scenarios"]:
        for step in scenario["steps"]:
            reply = GroundedAnswerReply.model_validate_json(step["content"][0]["text"])
            for citation in reply.citations:
                chunk = chunks[citation.chunk_id]
                assert normalize_quote(citation.quote) in normalize_quote(chunk.text)
            answering += not reply.abstained
            assert step["usage"] == {"input_tokens": None, "output_tokens": None, "source": "mock"}
    assert answering == 11
    scripts = AnswerScripts.from_fixture(RAG_DIR / "answer_responses.json")
    assert scripts.default.id == "w07-unscripted-abstain"


@pytest.mark.parametrize("mutation", ["unknown_scenario", "duplicate_route", "unnormalized"])
def test_the_script_fixture_is_validated(tmp_path: Path, mutation: str) -> None:
    data = json.loads((RAG_DIR / "answer_responses.json").read_text(encoding="utf-8"))
    route = data["routes"][0]
    if mutation == "unknown_scenario":
        data["routes"][0] = {**route, "scenario": "missing"}
    elif mutation == "duplicate_route":
        data["routes"].append(route)
    else:
        data["routes"][0] = {**route, "query": route["query"].upper()}
    path = tmp_path / "scripts.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(FixtureError):
        AnswerScripts.from_fixture(path)


def test_request_context_is_the_week06_type() -> None:
    ctx = context(TELLER_A)
    assert isinstance(ctx, RequestContext) and ctx.identity_mode == "local_simulation"
