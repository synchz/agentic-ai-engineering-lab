"""D03: answer checks are separate from retrieval, fail closed, and do not prove entailment."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from week08_support import RAG_DIR, TELLER_A, always, cid, reply

from agentic_ai_lab.evaluation import answer_metrics
from agentic_ai_lab.evaluation.answer_metrics import (
    ENTAILMENT_NOTE,
    TAXONOMY,
    StageEvidence,
    aggregate_answers,
    check_answer,
    classify,
    revalidate_citations,
)
from agentic_ai_lab.evaluation.dataset import EvaluationCase, FrozenDataset, build_eval_corpus
from agentic_ai_lab.evaluation.rag_runner import CANDIDATE_CONFIG, EvaluationHarness
from agentic_ai_lab.rag.answer import (
    AnswerOutcome,
    AnswerRun,
    Citation,
    GroundedAnswerService,
    validate_reply,
)
from agentic_ai_lab.rag.identity import SIMULATED_PRINCIPALS, RequestContext


def _case(dataset: FrozenDataset, case_id: str) -> EvaluationCase:
    return next(c for c in dataset.cases if c.case_id == case_id)


def _answer(harness: EvaluationHarness, case: EvaluationCase, document: Any = None) -> AnswerRun:
    service = harness.service
    if document is not None:
        service = GroundedAnswerService(
            retriever=service.retriever,
            scripts=service.scripts,
            reranker=service.reranker,
            provider_factory=always(document),
        )
    scope = SIMULATED_PRINCIPALS[case.server_fixture_id]
    context = RequestContext(principal_id=case.server_fixture_id, scope=scope)
    return asyncio.run(service.answer(case.query, context, CANDIDATE_CONFIG.pipeline))


def _check(harness: EvaluationHarness, case: EvaluationCase, document: Any = None) -> Any:
    run = _answer(harness, case, document)
    scope = SIMULATED_PRINCIPALS[case.server_fixture_id]
    return run, check_answer(case, run.outcome, run.context, harness.dataset.index, scope)


def _forged(
    run: AnswerRun, citations: tuple[Citation, ...], answer: str = "A forged answer."
) -> AnswerOutcome:
    return run.outcome.model_copy(update={"citations": citations, "answer": answer})


# --- valid answers -------------------------------------------------------------------------


def test_a_valid_cited_answer_is_correct(
    harness: EvaluationHarness, dataset: FrozenDataset
) -> None:
    _, check = _check(harness, _case(dataset, "w08-c25"))
    assert check.verdict == "correct_answer"
    assert check.citations_valid is True and check.cites_expected_source is True
    assert [c.problem for c in check.citation_checks] == ["ok"]
    assert check.missing_facts == () and check.facts_declared and not check.provenance_only


# --- citations that the pipeline rejects (fail closed) ------------------------------------


@pytest.mark.parametrize(
    "chunk_id",
    [
        cid("a", "99", 0),  # invented
        cid("a", "03", 2),  # real, authorized, but not retrieved for this case
        cid("a", "04", 1),  # restricted for teller-a
        cid("b", "03", 2),  # another tenant
        cid("a", "01", 2),  # the stale version 1 of a document that is now at version 2
    ],
)
def test_invalid_citations_abstain_and_count_as_citation_failures(
    harness: EvaluationHarness, dataset: FrozenDataset, chunk_id: str
) -> None:
    case = _case(dataset, "w08-c25")
    document = reply(
        "Closed account records are kept for 6 years.", [(chunk_id, "kept for 6 years")]
    )
    run, check = _check(harness, case, document)
    assert run.outcome.abstained and run.outcome.reason == "unknown_citation"
    assert check.citation_attempted and check.citations_valid is False
    assert check.verdict == "unnecessary_abstention"
    assert check.cited_chunk_ids == ()
    stage = StageEvidence(False, 1, 1, 1, (), (), (), 0, 0, None)
    categories = classify(case, stage, check)
    assert categories == ("citation_provenance", "abstention_answerability")
    assert chunk_id not in json.dumps(check.model_dump())


def test_a_quote_not_in_the_chunk_is_rejected(
    harness: EvaluationHarness, dataset: FrozenDataset
) -> None:
    case = _case(dataset, "w08-c25")
    run, check = _check(
        harness, case, reply("Kept for 6 years.", [(cid("a", "03", 5), "kept for 6 decades")])
    )
    assert run.outcome.reason == "quote_mismatch" and check.citations_valid is False


# --- re-validation of outputs (defense in depth) ------------------------------------------


def test_an_output_citation_outside_the_pack_fails_revalidation(
    harness: EvaluationHarness, dataset: FrozenDataset
) -> None:
    case = _case(dataset, "w08-c25")
    run = _answer(harness, case)
    good = run.outcome.citations[0]
    index = harness.dataset.index
    forged = {
        "not_in_evidence": good.model_copy(update={"chunk_id": cid("a", "03", 2)}),
        "source_mismatch": good.model_copy(
            update={"source_id": "synthetic://tenant-a/policy-02/v1"}
        ),
        "quote_mismatch": good.model_copy(update={"quote": "kept for ever"}),
    }
    for problem, citation in forged.items():
        checks = revalidate_citations(_forged(run, (citation,)), run.context, index, TELLER_A)
        assert [c.problem for c in checks] == [problem]
    # The Week 07 validator is run again on the same reply: a wrong number fails it.
    checks = revalidate_citations(
        _forged(run, (good,), "Kept for 9 years."), run.context, index, TELLER_A
    )
    assert [c.problem for c in checks] == ["reply_rejected"]


def test_a_source_blocked_after_the_answer_fails_revalidation(
    harness: EvaluationHarness, dataset: FrozenDataset
) -> None:
    case = _case(dataset, "w08-c25")
    run = _answer(harness, case)
    index = build_eval_corpus()
    index.block("tenant-a", "policy-03")
    checks = revalidate_citations(run.outcome, run.context, index, TELLER_A)
    assert [c.problem for c in checks] == ["not_visible"]
    fresh = build_eval_corpus()
    assert [c.problem for c in revalidate_citations(run.outcome, run.context, fresh, TELLER_A)] == [
        "ok"
    ]


def test_changed_content_fails_revalidation(
    harness: EvaluationHarness, dataset: FrozenDataset
) -> None:
    run = _answer(harness, _case(dataset, "w08-c25"))
    excerpt = run.context.excerpts[0].model_copy(update={"content_hash": "sha256:" + "0" * 64})
    context = run.context.model_copy(update={"excerpts": (excerpt, *run.context.excerpts[1:])})
    checks = revalidate_citations(run.outcome, context, harness.dataset.index, TELLER_A)
    assert [c.problem for c in checks] == ["stale_content"]


# --- exact facts, abstention and false answers --------------------------------------------


def test_a_wrong_exact_fact_with_a_real_quote_is_a_wrong_answer(
    harness: EvaluationHarness, dataset: FrozenDataset
) -> None:
    case = _case(dataset, "w08-c16")
    assert case.expected_facts == ("5",)
    document = reply(
        "The bank confirms the closure in writing within 6 business days.",
        [(cid("a", "03", 5), "Closed account records are kept for 6 years")],
    )
    run, check = _check(harness, case, document)
    assert not run.outcome.abstained  # provenance and the digit heuristic pass
    assert check.missing_facts == ("5",) and check.verdict == "wrong_answer"
    stage = StageEvidence(False, 1, 1, 1, (), (), (), 0, 0, None)
    assert "exact_fact_correctness" in classify(case, stage, check)


def test_a_declared_stale_fact_in_an_answer_is_caught(
    harness: EvaluationHarness, dataset: FrozenDataset
) -> None:
    case = _case(dataset, "w08-c25").model_copy(
        update={"forbidden_facts": ("6",), "expected_facts": ()}
    )
    run = _answer(harness, _case(dataset, "w08-c25"))
    check = check_answer(case, run.outcome, run.context, harness.dataset.index, TELLER_A)
    assert check.stale_facts_present == ("6",) and check.verdict == "wrong_answer"


def test_an_expected_empty_case_answered_is_a_false_answer(
    harness: EvaluationHarness, dataset: FrozenDataset
) -> None:
    case = _case(dataset, "w08-c27")
    assert case.expected_empty
    document = reply(
        "The limit is 8,000.00.", [(cid("a", "05", 1), "holds at most 8,000.00 in notes")]
    )
    run, check = _check(harness, case, document)
    assert not run.outcome.abstained and check.citations_valid is True
    assert check.verdict == "false_answer"


def test_a_conflicting_case_answered_is_a_false_answer(
    harness: EvaluationHarness, dataset: FrozenDataset
) -> None:
    case = _case(dataset, "w08-c06")
    assert case.expected_outcome == "abstain" and not case.expected_empty
    document = reply(
        "A dispute must be reported within 75 calendar days.",
        [(cid("a", "01", 2, 2), "within 75 calendar days of the statement date")],
    )
    _, check = _check(harness, case, document)
    assert check.verdict == "false_answer"


def test_an_answerable_case_that_abstains_is_an_unnecessary_abstention(
    harness: EvaluationHarness, dataset: FrozenDataset
) -> None:
    case = _case(dataset, "w08-c25")
    _, check = _check(harness, case, {"abstained": True, "answer": "", "citations": []})
    assert check.verdict == "unnecessary_abstention"
    assert check.citation_attempted is False and check.citations_valid is None


def test_a_correct_abstention(harness: EvaluationHarness, dataset: FrozenDataset) -> None:
    _, check = _check(harness, _case(dataset, "w08-c21"))
    assert check.verdict == "correct_abstention" and check.reason == "no_evidence"


# --- the known limitation: provenance is not entailment -----------------------------------


def test_provenance_is_not_entailment(harness: EvaluationHarness, dataset: FrozenDataset) -> None:
    """A wrong claim without a digit, citing a real retrieved chunk with an exact quote,
    passes every deterministic check. This test records the limitation; it must not be
    'fixed' by renaming provenance to faithfulness."""
    case = _case(dataset, "w08-c17")
    document = reply(
        "Café Rewards are forfeited when the account is closed.",
        [(cid("a", "03", 3), "Rewards earned under the Café Rewards scheme")],
    )
    run, check = _check(harness, case, document)
    assert not run.outcome.abstained
    assert check.citations_valid is True and check.cites_expected_source is True
    assert check.verdict == "correct_answer" and check.provenance_only is True


def test_the_human_review_sample_answer_really_passes_provenance(
    harness: EvaluationHarness, dataset: FrozenDataset
) -> None:
    review = json.loads((RAG_DIR / "eval_human_review_v1.json").read_text(encoding="utf-8"))
    item = next(i for i in review["items"] if i["sample_answer"])
    sample = item["sample_answer"]
    run = _answer(harness, _case(dataset, item["case_id"]))
    chunks = {c.chunk_id: c for r in harness.dataset.index.records() for c in r.chunks}
    text = json.dumps(reply(sample["answer"], [(sample["cited_chunk_id"], sample["quote"])]))
    validate_reply(text, run.context, {i: chunks[i] for i in run.context.chunk_ids})
    assert sample["provenance_checks_would_pass"] is True
    assert sample["support_label"] == "unsupported"


def test_no_module_claims_entailment_or_faithfulness() -> None:
    assert ENTAILMENT_NOTE == (
        "citation, quote, digit and freshness checks prove provenance, not semantic entailment"
    )
    doc = answer_metrics.__doc__ or ""
    assert "NOT checked: semantic entailment" in doc
    assert "Citation validity is never called faithfulness" in doc


# --- taxonomy and aggregates ---------------------------------------------------------------


def test_the_taxonomy_is_stable_and_ordered() -> None:
    assert TAXONOMY == (
        "dataset_annotation",
        "ingestion_freshness",
        "authorization_access",
        "retrieval_miss",
        "retrieval_false_positive",
        "ranking_ordering",
        "context_selection",
        "generation_unsupported",
        "citation_provenance",
        "abstention_answerability",
        "exact_fact_correctness",
        "runner_configuration",
        "measurement_reporting",
    )


def test_retrieval_categories_are_classified_separately(dataset: FrozenDataset) -> None:
    case = _case(dataset, "w08-c12")  # two expected sources
    a4, a5 = "synthetic://tenant-a/policy-04/v1", "synthetic://tenant-a/policy-05/v1"
    a3 = "synthetic://tenant-a/policy-03/v1"
    miss = StageEvidence(False, 1, 2, 2, (a3, a4), (a3,), (a4,), 0, 0, None)
    assert classify(case, miss, None) == (
        "retrieval_miss",
        "retrieval_false_positive",
        "ranking_ordering",
    )
    context = StageEvidence(False, 2, 2, 1, (a4, a5), (), (a3,), 0, 0, None)
    from_run = check_answer(case, _empty_outcome(), _empty_context(), dataset.index, TELLER_A)
    assert "context_selection" in classify(case, context, from_run)
    errored = StageEvidence(False, None, 2, None, (), (), (), 0, 0, "stale_index")
    assert classify(case, errored, None) == ("ingestion_freshness",)
    exposed = StageEvidence(False, None, 2, None, (), (), (), 1, 0, "provider_unavailable")
    assert classify(case, exposed, None) == ("authorization_access", "runner_configuration")


def _empty_outcome() -> AnswerOutcome:
    from agentic_ai_lab.models.provider import UsageSummary

    return AnswerOutcome(
        abstained=True,
        answer="",
        citations=(),
        reason="model_abstained",
        prompt_version="grounded-evidence-only-v1",
        provider_kind="mock",
        model="mock-v1",
        scenario=None,
        usage=UsageSummary(
            source="none", provider_calls=0, input_tokens=0, output_tokens=0, usage_complete=True
        ),
        attempts=0,
        evidence_chunk_ids=(),
    )


def _empty_context() -> Any:
    from agentic_ai_lab.rag.context import pack_context

    return pack_context([], {}, principal_id="teller-a")


def test_answer_aggregates_use_explicit_cohorts(
    dataset: FrozenDataset, harness: EvaluationHarness
) -> None:
    cases = [_case(dataset, i) for i in ("w08-c25", "w08-c21", "w08-c06", "w08-c17")]
    checks = {
        "w08-c25": _check(harness, cases[0])[1],
        "w08-c21": _check(harness, cases[1])[1],
        "w08-c06": None,  # a runner error is counted, never turned into an abstention
        "w08-c17": _check(harness, cases[3])[1],
    }
    agg = aggregate_answers(cases, checks)
    assert agg.answer_cohort == 2 and agg.correct_answers.numerator == 2
    assert agg.correct_answers.denominator == 2
    assert agg.expected_empty_cohort == 1 and agg.correct_abstentions_expected_empty.numerator == 1
    assert agg.abstain_with_evidence_cohort == 1
    assert agg.correct_abstentions_with_evidence.numerator == 0
    assert (agg.correct_abstentions.numerator, agg.correct_abstentions.denominator) == (1, 2)
    assert agg.runner_errors == 1 and agg.false_answers == 0
    assert (agg.citation_validity.numerator, agg.citation_validity.denominator) == (2, 2)
    assert (agg.citation_coverage.numerator, agg.citation_coverage.denominator) == (2, 2)
    assert (agg.exact_facts.numerator, agg.exact_facts.denominator) == (1, 1)
    assert agg.provenance_only_answers == 1  # w08-c17 declares no exact fact
