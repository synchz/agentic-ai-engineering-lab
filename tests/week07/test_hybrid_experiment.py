"""D06: the fixed 20-case comparison, its denominators and its reproducibility."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import pytest
from week07_support import RAG_DIR

from agentic_ai_lab.models.strict_json import FixtureError
from agentic_ai_lab.rag.answer import GroundedAnswerService
from agentic_ai_lab.rag.hybrid_experiment import (
    CONFIGS,
    EXPECTED_CASE_COUNT,
    HybridCase,
    HybridReport,
    load_hybrid_cases,
    measure_stage_timings,
    report_json,
    run_hybrid_comparison,
    validate_hybrid_cases,
)
from agentic_ai_lab.rag.identity import SIMULATED_PRINCIPALS

CASES = RAG_DIR / "hybrid_dev.jsonl"


@pytest.fixture
def report(answers: GroundedAnswerService) -> HybridReport:
    return run_hybrid_comparison(load_hybrid_cases(CASES), answers, SIMULATED_PRINCIPALS)


def test_the_case_file_is_valid_and_reuses_week06(answers: GroundedAnswerService) -> None:
    cases = load_hybrid_cases(CASES)
    assert len(cases) == EXPECTED_CASE_COUNT
    assert sum(c.reused_from is not None for c in cases) == 15
    assert {c.expected_outcome for c in cases} == {"answer", "abstain"}
    assert {"exact_identifier", "unanswerable", "ambiguous_conflicting", "named_entity"} <= {
        c.category for c in cases
    }
    validate_hybrid_cases(cases, answers.retriever.index, SIMULATED_PRINCIPALS)


def _write(tmp_path: Path, rows: list[dict[str, object]]) -> Path:
    path = tmp_path / "cases.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_invalid_case_files_are_rejected(tmp_path: Path, answers: GroundedAnswerService) -> None:
    rows = [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines()]
    index = answers.retriever.index
    bad_rows = [
        {**rows[0], "expected_outcome": "maybe"},
        {**rows[2], "expected_outcome": "answer"},  # no evidence must abstain
        {**rows[0], "expect_no_evidence": True},
        {**rows[0], "extra": 1},
    ]
    for row in bad_rows:
        with pytest.raises(FixtureError):
            load_hybrid_cases(_write(tmp_path, [row]))
    with pytest.raises(FixtureError):
        load_hybrid_cases(_write(tmp_path, [rows[0], rows[0]]))
    for row in (
        {**rows[0], "server_fixture_id": "nobody"},
        {**rows[0], "expected_accessible_source_ids": ["synthetic://tenant-b/policy-01/v1"]},
        {**rows[0], "query": "changed query"},
    ):
        cases = (HybridCase.model_validate_json(json.dumps(row)),)
        with pytest.raises(FixtureError):
            validate_hybrid_cases(cases, index, SIMULATED_PRINCIPALS)
    with pytest.raises(FixtureError):
        load_hybrid_cases(tmp_path / "missing.jsonl")


def test_every_configuration_runs_on_identical_cases(report: HybridReport) -> None:
    assert len(report.rows) == EXPECTED_CASE_COUNT
    assert [name for name, _ in report.summaries] == list(CONFIGS)
    assert (report.top_k, report.pool_size, report.rrf_k, report.branch_depth) == (3, 5, 60, 10)
    assert report.reranker_mode == "simulated" and report.real_reranker_model is False
    assert report.generation == "scripted_mock"
    for row in report.rows:
        for name in CONFIGS:
            outcome = getattr(row, name)
            assert len(outcome.chunk_ids) <= 3
            assert (outcome.answer is None) == (name == "bm25_only")


def test_denominators_and_forbidden_results(report: HybridReport) -> None:
    for name in CONFIGS:
        summary = report.summary(name)
        assert summary.checked_cases == 20
        assert (summary.nonempty_cases, summary.empty_cases) == (14, 6)
        assert (summary.answer_cases, summary.abstain_cases) == (12, 8)
        assert summary.forbidden_results == 0


def test_observed_results_are_reproduced(report: HybridReport) -> None:
    """The observed comparison on the committed fixtures (see reports/week07/results.md)."""
    vector = report.summary("vector_only")
    assert (vector.hit_cases, vector.recall_sum, vector.retrieval_abstained) == (9, 8.5, 4)
    assert (vector.grounded_correct, vector.correct_abstentions, vector.false_answers) == (8, 8, 0)
    bm25 = report.summary("bm25_only")
    assert (bm25.hit_cases, bm25.recall_sum, bm25.retrieval_abstained) == (14, 14.0, 1)
    assert bm25.grounded_correct is None
    for name in ("hybrid", "hybrid_rerank"):
        summary = report.summary(name)  # type: ignore[arg-type]
        assert (summary.hit_cases, summary.recall_sum, summary.retrieval_abstained) == (14, 14.0, 1)
        assert (summary.grounded_correct, summary.correct_abstentions) == (12, 8)
    rows = {row.case_id: row for row in report.rows}
    c14 = rows["w07-c14"]
    assert c14.vector_only.answer is not None
    assert c14.vector_only.answer.reason == "unknown_citation"  # a scripted citation not retrieved
    assert c14.hybrid.answer is not None and c14.hybrid.answer.correct


def test_metric_calculations(report: HybridReport) -> None:
    rows = {row.case_id: row for row in report.rows}
    two_sources = rows["w07-c14"].vector_only
    assert two_sources.hit is True and two_sources.recall == 0.5
    assert two_sources.first_relevant_rank == 2
    empty = rows["w07-c10"].hybrid
    assert empty.hit is None and empty.recall is None and empty.retrieval_abstained is True
    lexical_false_match = rows["w07-c17"].hybrid
    assert lexical_false_match.retrieval_abstained is False
    assert lexical_false_match.answer is not None and lexical_false_match.answer.abstained
    reranked = rows["w07-c01"].hybrid_rerank
    assert reranked.score_metric == "simulated_rerank" and reranked.input_ranks
    assert len(reranked.pool_chunk_ids) == 5
    fused = rows["w07-c01"].hybrid
    assert fused.score_metric == "rrf" and len(fused.branch_ranks) == 3


def test_repeated_runs_have_the_same_digest(
    report: HybridReport, answers: GroundedAnswerService
) -> None:
    again = run_hybrid_comparison(load_hybrid_cases(CASES), answers, SIMULATED_PRINCIPALS)
    assert again.digest() == report.digest() and again == report
    assert json.loads(report_json(report))["rows"][0]["case_id"] == "w07-c01"


def test_stage_timing_uses_the_injected_timer(answers: GroundedAnswerService) -> None:
    ticks = itertools.count()
    timings = measure_stage_timings(
        load_hybrid_cases(CASES),
        answers,
        SIMULATED_PRINCIPALS,
        repetitions=2,
        timer=lambda: next(ticks) * 0.001,
    )
    assert [t.stage for t in timings] == [
        "dense_branch",
        "bm25_branch",
        "hybrid_rrf",
        "simulated_rerank_pool5",
        "context_packing",
        "pipeline_hybrid_rerank_total",
    ]
    assert all(t.calls == 2 * EXPECTED_CASE_COUNT for t in timings)
    assert all(t.median_ms == pytest.approx(1.0) for t in timings)
    with pytest.raises(ValueError):
        measure_stage_timings((), answers, SIMULATED_PRINCIPALS, repetitions=0)
