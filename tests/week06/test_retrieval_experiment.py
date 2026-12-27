"""D03: the 15 labeled cases, both methods on every case, denominators and repeatability."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from week06_support import RAG_DIR

from agentic_ai_lab.models.strict_json import FixtureError
from agentic_ai_lab.rag.embeddings import FixedVectorEmbedder, normalize_query
from agentic_ai_lab.rag.identity import SIMULATED_PRINCIPALS
from agentic_ai_lab.rag.ingestion import DocumentIndex
from agentic_ai_lab.rag.retrieval import RetrievalService, load_policy_index
from agentic_ai_lab.rag.retrieval_experiment import (
    EXPECTED_CASE_COUNT,
    ComparisonReport,
    load_cases,
    run_comparison,
    validate_cases,
)
from agentic_ai_lab.rag.vector_store import InMemoryVectorStore

CASES = RAG_DIR / "retrieval_dev.jsonl"


@pytest.fixture
def report(index: DocumentIndex, service: RetrievalService) -> ComparisonReport:
    return run_comparison(load_cases(CASES), index, service, SIMULATED_PRINCIPALS)


def _lines() -> list[dict[str, Any]]:
    return [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines()]


def test_exactly_fifteen_distinct_cases_with_full_coverage() -> None:
    cases = load_cases(CASES)
    assert len(cases) == EXPECTED_CASE_COUNT == 15
    assert len({c.case_id for c in cases}) == 15
    categories = {c.category for c in cases}
    assert {
        "literal_overlap",
        "paraphrase",
        "ambiguous",
        "no_evidence",
        "tenant_only_other_match",
        "restricted_only_match",
        "restricted_authorized",
        "same_query_other_scope",
        "multiple_sources",
    } == categories
    principals = {c.server_fixture_id for c in cases}
    assert principals == {"teller-a", "payments-a", "teller-b"}
    assert sum(1 for c in cases if c.expect_no_evidence) == 4
    assert any(len(c.expected_accessible_source_ids) > 1 for c in cases)
    queries = [c.query for c in cases]
    assert "card dispute window calendar days" in queries  # reused Week 05 demo queries
    assert "wire transfer daily limit dual approval" in queries
    assert "approve pending refund review" in queries


def test_same_query_is_labeled_under_different_scopes() -> None:
    by_query: dict[str, set[str]] = {}
    for case in load_cases(CASES):
        by_query.setdefault(case.query, set()).add(case.server_fixture_id)
    assert by_query["card dispute window calendar days"] == {"teller-a", "teller-b"}
    assert by_query["wire transfer daily limit dual approval"] == {"teller-a", "payments-a"}


def test_expected_sources_are_version_bound_and_accessible(index: DocumentIndex) -> None:
    cases = load_cases(CASES)
    validate_cases(cases, index, SIMULATED_PRINCIPALS)
    for case in cases:
        for source in case.expected_accessible_source_ids:
            assert source.startswith("synthetic://") and source.endswith("/v1")
            assert "#" not in source


def test_unknown_principal_or_inaccessible_source_is_rejected(
    tmp_path: Path, index: DocumentIndex
) -> None:
    lines = _lines()
    lines[0]["server_fixture_id"] = "auditor-x"
    bad_principal = tmp_path / "principal.jsonl"
    bad_principal.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
    with pytest.raises(FixtureError, match="principal"):
        validate_cases(load_cases(bad_principal), index, SIMULATED_PRINCIPALS)
    lines = _lines()
    lines[0]["expected_accessible_source_ids"] = ["synthetic://tenant-a/policy-04/v1"]
    hidden = tmp_path / "hidden.jsonl"
    hidden.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
    with pytest.raises(FixtureError, match="not accessible"):
        validate_cases(load_cases(hidden), index, SIMULATED_PRINCIPALS)


@pytest.mark.parametrize(
    "change",
    [
        lambda c: c.__setitem__("tenant_id", "tenant-b"),
        lambda c: c.__setitem__("expect_no_evidence", True),
        lambda c: c.__setitem__("expected_accessible_source_ids", []),
        lambda c: c.__setitem__(
            "expected_accessible_source_ids", ["synthetic://tenant-a/policy-01/v1#section-3"]
        ),
        lambda c: c.__setitem__(
            "expected_accessible_source_ids", ["synthetic://tenant-a/policy-01/v1"] * 2
        ),
        lambda c: c.__setitem__("category", "anything"),
        lambda c: c.__setitem__("case_id", "case-1"),
        lambda c: c.pop("rationale"),
    ],
)
def test_malformed_cases_are_rejected(tmp_path: Path, change: Any) -> None:
    lines = _lines()
    change(lines[0])
    path = tmp_path / "cases.jsonl"
    path.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
    with pytest.raises(FixtureError):
        load_cases(path)


def test_duplicate_keys_and_ids_are_rejected(tmp_path: Path) -> None:
    text = CASES.read_text(encoding="utf-8")
    first = text.splitlines()[0]
    duplicate_key = tmp_path / "dup-key.jsonl"
    duplicate_key.write_text(first[:-1] + ', "case_id": "w06-c99"}\n', encoding="utf-8")
    with pytest.raises(FixtureError, match="duplicate key"):
        load_cases(duplicate_key)
    duplicate_id = tmp_path / "dup-id.jsonl"
    duplicate_id.write_text(first + "\n" + first + "\n", encoding="utf-8")
    with pytest.raises(FixtureError, match="unique"):
        load_cases(duplicate_id)


def test_vectors_do_not_depend_on_labels(fixed: FixedVectorEmbedder) -> None:
    """Same query text in two cases with different principals gets one vector."""
    keys = {entry.query for entry in fixed.fixture.queries}
    for case in load_cases(CASES):
        normalized = normalize_query(case.query)
        match = fixed.embed_query(case.query).query_match
        assert (normalized in keys) == (match == "fixture_exact")


def test_both_methods_run_every_case_with_explicit_denominators(report: ComparisonReport) -> None:
    assert len(report.rows) == 15 and report.top_k == 3
    for method in ("lexical", "dense"):
        summary = getattr(report, method)
        outcomes = [getattr(row, method) for row in report.rows]
        assert summary.checked_cases == 15
        assert summary.nonempty_cases == 11 and summary.empty_cases == 4
        assert summary.hit_cases == sum(1 for o in outcomes if o.hit)
        assert summary.abstained_cases == sum(1 for o in outcomes if o.abstained)
        assert summary.recall_sum == pytest.approx(sum(o.recall or 0 for o in outcomes))
        assert summary.forbidden_results == 0
        for row, outcome in zip(report.rows, outcomes, strict=True):
            if row.expected:
                assert outcome.abstained is None and outcome.hit is not None
                found = {s for s in outcome.source_ids if s in row.expected}
                assert outcome.recall == len(found) / len(row.expected)
            else:
                assert outcome.hit is None and outcome.recall is None
                assert outcome.abstained == (not outcome.chunk_ids)


def test_recorded_aggregates(report: ComparisonReport) -> None:
    """The numbers recorded in reports/week06/results.md."""
    lexical, dense = report.lexical, report.dense
    assert (lexical.hit_cases, lexical.recall_sum, lexical.abstained_cases) == (11, 11.0, 0)
    assert (dense.hit_cases, dense.recall_sum, dense.abstained_cases) == (9, 8.5, 2)
    dense_misses = [r.case_id for r in report.rows if r.dense.hit is False]
    assert dense_misses == ["w06-c07", "w06-c09"]
    wrong_dense = [r.case_id for r in report.rows if r.dense.abstained is False]
    assert wrong_dense == ["w06-c11", "w06-c12"]


def test_scores_keep_their_native_scales(report: ComparisonReport) -> None:
    for row in report.rows:
        assert all(s >= 1 and s == int(s) for s in row.lexical.scores)
        assert all(0.25 <= s <= 1.0 for s in row.dense.scores)


def test_repeat_run_is_identical(report: ComparisonReport, fixed: FixedVectorEmbedder) -> None:
    index = load_policy_index()
    service = RetrievalService(index, InMemoryVectorStore(fixed.spec), fixed)
    service.sync()
    again = run_comparison(load_cases(CASES), index, service, SIMULATED_PRINCIPALS)
    assert again == report
    assert again.digest() == report.digest()
