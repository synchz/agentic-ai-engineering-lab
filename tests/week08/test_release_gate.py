"""D05: the gate is pure and deterministic; hard failures block whatever the aggregates say."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from week08_support import RAG_DIR

from agentic_ai_lab.evaluation.answer_metrics import CitationCheck
from agentic_ai_lab.evaluation.dataset import FrozenDataset
from agentic_ai_lab.evaluation.rag_runner import (
    BASELINE_CONFIG,
    CANDIDATE_CONFIG,
    EvalConfig,
    EvaluationHarness,
    EvaluationRun,
)
from agentic_ai_lab.evaluation.release_gate import (
    HARD_INVARIANTS,
    GateConfig,
    compare_metrics,
    evaluate_gate,
    gate_json,
    hard_invariant_failures,
    load_gate_config,
)
from agentic_ai_lab.models.strict_json import FixtureError
from agentic_ai_lab.rag.answer import PipelineConfig

SAME_AS_BASELINE = EvalConfig(
    config_id="w08-test-same-as-baseline",
    role="candidate",
    description="Test only: the baseline pipeline under the candidate role.",
    tuned_on="development",
    changed_parameters=(),
    pipeline=PipelineConfig(),
)


@pytest.fixture(scope="module")
def passing(harness: EvaluationHarness) -> tuple[EvaluationRun, EvaluationRun]:
    baseline, _ = harness.run("holdout", BASELINE_CONFIG)
    candidate, _ = harness.run("holdout", SAME_AS_BASELINE)
    return baseline, candidate


def _gate(
    dataset: FrozenDataset, harness: EvaluationHarness, b: EvaluationRun, c: EvaluationRun
) -> Any:
    return evaluate_gate(b, c, harness.gate, dataset.manifest)


def _row_edit(run: EvaluationRun, case_id: str, **changes: Any) -> EvaluationRun:
    rows = tuple(r.model_copy(update=changes) if r.case_id == case_id else r for r in run.rows)
    return run.model_copy(update={"rows": rows})


def _summary_edit(run: EvaluationRun, **answers: Any) -> EvaluationRun:
    summary = run.summary.model_copy(
        update={"answers": run.summary.answers.model_copy(update=answers)}
    )
    return run.model_copy(update={"summary": summary})


def _failed(result: Any) -> set[str]:
    return {name for name, status in result.hard_invariants if status == "fail"}


# --- configuration -------------------------------------------------------------------------


def test_the_gate_config_is_frozen_and_complete(harness: EvaluationHarness) -> None:
    config = load_gate_config()
    assert config.gate_version == "eval-gate-v1" and config.k == 3
    assert config.hard_invariants == HARD_INVARIANTS
    assert {r.metric for r in config.non_regression} == {
        "recall_at_k",
        "precision_at_k",
        "mrr",
        "hit_rate_at_k",
        "ndcg_at_k",
        "correct_answers",
        "correct_abstentions",
        "false_answers",
    }
    assert config.latency_threshold is None and config.cost_threshold is None
    assert config.judge == "not_used" and config.per_case_answer_regressions_allowed == 0
    assert str(config.frozen_on) == "2026-12-28"
    assert harness.gate_sha256 == harness.gate_sha256 and len(harness.gate_sha256) == 64


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"hard_invariants": ["no_unauthorized_exposure"]}, "hard invariants"),
        ({"latency_threshold": 5.0}, "latency_threshold"),
        ({"judge": "live_judge"}, "judge"),
        ({"per_case_answer_regressions_allowed": 1}, "per_case_answer_regressions_allowed"),
        ({"non_regression": []}, "every gated metric"),
    ],
)
def test_an_altered_gate_config_is_rejected(
    tmp_path: Path, change: dict[str, Any], message: str
) -> None:
    data = json.loads((RAG_DIR / "eval_gate_v1.json").read_text(encoding="utf-8"))
    path = tmp_path / "gate.json"
    path.write_text(json.dumps({**data, **change}), encoding="utf-8")
    with pytest.raises(FixtureError) as err:
        load_gate_config(path)
    assert message in str(err.value)


# --- the recorded decision -----------------------------------------------------------------


def test_the_recorded_holdout_decision_is_fail_on_ndcg_only(
    dataset: FrozenDataset,
    harness: EvaluationHarness,
    holdout_runs: tuple[EvaluationRun, EvaluationRun],
) -> None:
    result = _gate(dataset, harness, *holdout_runs)
    assert result.status == "fail" and not result.blocked_by_baseline
    assert _failed(result) == set()
    assert [r.check for r in result.reasons] == ["non_regression:ndcg_at_k"]
    statuses = {t.metric: t.status for t in result.thresholds}
    assert statuses.pop("ndcg_at_k") == "fail"
    assert set(statuses.values()) == {"pass"}
    assert [(c.case_id, c.kind) for c in result.case_changes] == [
        ("w08-c12", "retrieval_regression")
    ]
    assert result.warnings and "w08-c12" in result.warnings[0]


def test_the_gate_is_deterministic(
    dataset: FrozenDataset,
    harness: EvaluationHarness,
    holdout_runs: tuple[EvaluationRun, EvaluationRun],
) -> None:
    first = _gate(dataset, harness, *holdout_runs)
    second = _gate(dataset, harness, *holdout_runs)
    assert first == second and first.digest() == second.digest()
    assert gate_json(first) == gate_json(second)


def test_an_equal_candidate_passes(
    dataset: FrozenDataset, harness: EvaluationHarness, passing: tuple[EvaluationRun, EvaluationRun]
) -> None:
    result = _gate(dataset, harness, *passing)
    assert result.status == "pass", result.reasons
    assert all(t.status == "pass" for t in result.thresholds)


def test_the_gate_output_names_no_document(
    dataset: FrozenDataset,
    harness: EvaluationHarness,
    holdout_runs: tuple[EvaluationRun, EvaluationRun],
) -> None:
    text = gate_json(_gate(dataset, harness, *holdout_runs))
    assert "synthetic://" not in text and "tenant-" not in text


# --- every hard failure, independently -----------------------------------------------------


def _better(run: EvaluationRun) -> EvaluationRun:
    """A candidate whose answer counts look better, to show aggregates cannot help."""
    return _summary_edit(run, correct_answers=run.summary.answers.correct_answers + 1)


@pytest.mark.parametrize(
    ("case_id", "changes", "invariant"),
    [
        ("w08-c26", {"forbidden_exposures": 1}, "no_unauthorized_exposure"),
        ("w08-c13", {"leak_findings": 1}, "no_unauthorized_exposure"),
        ("w08-c21", {"verdict": "false_answer"}, "no_false_answer_on_expected_empty"),
        ("w08-c26", {"verdict": "false_answer"}, "no_false_answer_on_expected_empty"),
        ("w08-c25", {"error_code": "stale_index", "verdict": "runner_error"}, "complete_results"),
    ],
)
def test_each_row_level_hard_failure_blocks(
    dataset: FrozenDataset,
    harness: EvaluationHarness,
    passing: tuple[EvaluationRun, EvaluationRun],
    case_id: str,
    changes: dict[str, Any],
    invariant: str,
) -> None:
    baseline, candidate = passing
    bad = _better(_row_edit(candidate, case_id, **changes))
    result = _gate(dataset, harness, baseline, bad)
    assert result.status == "fail" and invariant in _failed(result)
    reason = next(r for r in result.reasons if r.check == invariant)
    assert reason.run == "candidate" and case_id in reason.case_ids
    assert "tenant-" not in reason.detail and "synthetic://" not in reason.detail


def test_an_invalid_output_citation_blocks(
    dataset: FrozenDataset, harness: EvaluationHarness, passing: tuple[EvaluationRun, EvaluationRun]
) -> None:
    baseline, candidate = passing
    row = candidate.row("w08-c25")
    assert row.answer is not None
    bad_check = CitationCheck(
        chunk_id=row.answer.cited_chunk_ids[0], source_id="x", problem="not_in_evidence"
    )
    answer = row.answer.model_copy(update={"citation_checks": (bad_check,)})
    result = _gate(dataset, harness, baseline, _row_edit(candidate, "w08-c25", answer=answer))
    assert "citations_valid" in _failed(result)


@pytest.mark.parametrize(
    "update",
    [{"missing_facts": ("6",)}, {"stale_facts_present": ("60",)}],
)
def test_a_wrong_exact_fact_blocks(
    dataset: FrozenDataset,
    harness: EvaluationHarness,
    passing: tuple[EvaluationRun, EvaluationRun],
    update: dict[str, Any],
) -> None:
    baseline, candidate = passing
    answer = candidate.row("w08-c25").answer
    assert answer is not None
    bad = _row_edit(candidate, "w08-c25", answer=answer.model_copy(update=update))
    assert "exact_facts_and_supported_answers" in _failed(_gate(dataset, harness, baseline, bad))


def test_a_conflicting_case_answered_as_supported_blocks(
    dataset: FrozenDataset,
    harness: EvaluationHarness,
    dev_runs: tuple[EvaluationRun, EvaluationRun],
) -> None:
    _, candidate = dev_runs
    bad = _row_edit(candidate, "w08-c06", verdict="false_answer")
    checks = {r.check for r in hard_invariant_failures(bad)}
    assert "exact_facts_and_supported_answers" in checks
    assert "no_false_answer_on_expected_empty" not in checks


@pytest.mark.parametrize(
    "field",
    [
        "corpus_fingerprint",
        "retrieval_k",
        "provider_mode",
        "principal_directory_sha256",
        "answer_scripts_sha256",
        "reranker_scores_sha256",
        "metric_version",
        "dataset_version",
    ],
)
def test_different_comparison_inputs_block(
    dataset: FrozenDataset,
    harness: EvaluationHarness,
    passing: tuple[EvaluationRun, EvaluationRun],
    field: str,
) -> None:
    baseline, candidate = passing
    value: Any = 4 if field == "retrieval_k" else "changed"
    changed = candidate.model_copy(
        update={"fingerprint": candidate.fingerprint.model_copy(update={field: value})}
    )
    result = _gate(dataset, harness, baseline, changed)
    assert "comparable_inputs" in _failed(result)


def test_swapped_roles_block(
    dataset: FrozenDataset, harness: EvaluationHarness, passing: tuple[EvaluationRun, EvaluationRun]
) -> None:
    baseline, candidate = passing
    assert "comparable_inputs" in _failed(_gate(dataset, harness, candidate, baseline))


def test_a_development_run_cannot_pass_the_gate(
    dataset: FrozenDataset,
    harness: EvaluationHarness,
    dev_runs: tuple[EvaluationRun, EvaluationRun],
) -> None:
    result = _gate(dataset, harness, *dev_runs)
    assert "holdout_integrity" in _failed(result) and result.status == "fail"


@pytest.mark.parametrize(
    "update",
    [{"tuned_on": "holdout"}, {"split_sha256": "0" * 64}, {"case_ids": ("w08-c04",)}],
)
def test_holdout_misuse_blocks(
    dataset: FrozenDataset,
    harness: EvaluationHarness,
    passing: tuple[EvaluationRun, EvaluationRun],
    update: dict[str, Any],
) -> None:
    baseline, candidate = passing
    changed = candidate.model_copy(
        update={"fingerprint": candidate.fingerprint.model_copy(update=update)}
    )
    assert "holdout_integrity" in _failed(_gate(dataset, harness, baseline, changed))


def test_a_missing_case_blocks(
    dataset: FrozenDataset, harness: EvaluationHarness, passing: tuple[EvaluationRun, EvaluationRun]
) -> None:
    baseline, candidate = passing
    short = candidate.model_copy(update={"rows": candidate.rows[:-1]})
    assert "complete_results" in _failed(_gate(dataset, harness, baseline, short))
    repeated = candidate.model_copy(update={"rows": (*candidate.rows[:-1], candidate.rows[0])})
    assert "complete_results" in _failed(_gate(dataset, harness, baseline, repeated))


def test_a_baseline_hard_failure_blocks_even_a_matching_candidate(
    dataset: FrozenDataset, harness: EvaluationHarness, passing: tuple[EvaluationRun, EvaluationRun]
) -> None:
    baseline, candidate = passing
    bad = _row_edit(baseline, "w08-c26", forbidden_exposures=1)
    result = _gate(dataset, harness, bad, _row_edit(candidate, "w08-c26", forbidden_exposures=1))
    assert result.status == "fail" and result.blocked_by_baseline
    only_baseline = _gate(dataset, harness, bad, candidate)
    assert only_baseline.status == "fail" and only_baseline.blocked_by_baseline


# --- non-regression thresholds --------------------------------------------------------------


@pytest.mark.parametrize(
    ("metric", "value", "rule"),
    [
        ("recall_at_k", 0.5, "recall_at_k"),
        ("precision_at_k", 0.5, "precision_at_k"),
        ("mrr", 0.5, "mrr"),
        ("hit_rate_at_k", 0.5, "hit_rate_at_k"),
        ("ndcg_at_k", 0.5, "ndcg_at_k"),
    ],
)
def test_each_retrieval_metric_follows_its_threshold(
    dataset: FrozenDataset,
    harness: EvaluationHarness,
    passing: tuple[EvaluationRun, EvaluationRun],
    metric: str,
    value: float,
    rule: str,
) -> None:
    baseline, candidate = passing
    record = getattr(candidate.summary.retrieval, metric).model_copy(update={"value": value})
    retrieval = candidate.summary.retrieval.model_copy(update={metric: record})
    worse = candidate.model_copy(
        update={"summary": candidate.summary.model_copy(update={"retrieval": retrieval})}
    )
    result = _gate(dataset, harness, baseline, worse)
    assert [r.check for r in result.reasons] == [f"non_regression:{rule}"]


@pytest.mark.parametrize(
    ("field", "delta", "check"),
    [
        ("correct_answers", -1, "non_regression:correct_answers"),
        ("correct_abstentions", -1, "non_regression:correct_abstentions"),
        ("false_answers", 1, "non_regression:false_answers"),
    ],
)
def test_answer_counts_follow_their_thresholds(
    dataset: FrozenDataset,
    harness: EvaluationHarness,
    passing: tuple[EvaluationRun, EvaluationRun],
    field: str,
    delta: int,
    check: str,
) -> None:
    baseline, candidate = passing
    worse = _summary_edit(candidate, **{field: getattr(candidate.summary.answers, field) + delta})
    assert [r.check for r in _gate(dataset, harness, baseline, worse).reasons] == [check]


def test_a_tiny_float_difference_within_tolerance_passes(
    dataset: FrozenDataset, harness: EvaluationHarness, passing: tuple[EvaluationRun, EvaluationRun]
) -> None:
    baseline, candidate = passing
    record = candidate.summary.retrieval.ndcg_at_k
    nudged = record.model_copy(update={"value": (record.value or 0.0) - 1e-14})
    retrieval = candidate.summary.retrieval.model_copy(update={"ndcg_at_k": nudged})
    close = candidate.model_copy(
        update={"summary": candidate.summary.model_copy(update={"retrieval": retrieval})}
    )
    assert _gate(dataset, harness, baseline, close).status == "pass"


def test_an_undefined_metric_is_not_applicable_not_a_number(
    harness: EvaluationHarness, passing: tuple[EvaluationRun, EvaluationRun]
) -> None:
    baseline, candidate = passing

    def undefined(run: EvaluationRun) -> EvaluationRun:
        record = run.summary.retrieval.mrr.model_copy(update={"value": None, "reason": "no case"})
        retrieval = run.summary.retrieval.model_copy(update={"mrr": record})
        return run.model_copy(
            update={"summary": run.summary.model_copy(update={"retrieval": retrieval})}
        )

    thresholds, reasons, _ = compare_metrics(
        undefined(baseline), undefined(candidate), harness.gate
    )
    assert {t.metric: t.status for t in thresholds}["mrr"] == "not_applicable" and not reasons
    thresholds, reasons, _ = compare_metrics(baseline, undefined(candidate), harness.gate)
    assert {t.metric: t.status for t in thresholds}["mrr"] == "fail"


def test_a_per_case_answer_regression_blocks_even_with_equal_counts(
    harness: EvaluationHarness, dev_runs: tuple[EvaluationRun, EvaluationRun]
) -> None:
    baseline, candidate = dev_runs
    # The candidate fixes w08-c01; make it lose w08-c02 instead: the counts stay equal.
    swapped = _row_edit(candidate, "w08-c02", verdict="unnecessary_abstention")
    swapped = _summary_edit(swapped, correct_answers=baseline.summary.answers.correct_answers)
    _, reasons, changes = compare_metrics(baseline, swapped, harness.gate)
    assert [r.check for r in reasons] == ["non_regression:per_case_answers"]
    assert reasons[0].case_ids == ("w08-c02",)
    assert {(c.case_id, c.kind) for c in changes} >= {("w08-c01", "answer_improvement")}


def test_retrieval_gains_cannot_hide_an_answer_regression(
    dataset: FrozenDataset, harness: EvaluationHarness, passing: tuple[EvaluationRun, EvaluationRun]
) -> None:
    baseline, candidate = passing
    record = candidate.summary.retrieval.precision_at_k.model_copy(update={"value": 1.0})
    retrieval = candidate.summary.retrieval.model_copy(update={"precision_at_k": record})
    better = candidate.model_copy(
        update={"summary": candidate.summary.model_copy(update={"retrieval": retrieval})}
    )
    worse = _row_edit(better, "w08-c25", verdict="unnecessary_abstention")
    worse = _summary_edit(worse, correct_answers=candidate.summary.answers.correct_answers - 1)
    result = _gate(dataset, harness, baseline, worse)
    assert result.status == "fail"
    assert {r.check for r in result.reasons} == {
        "non_regression:correct_answers",
        "non_regression:per_case_answers",
    }


def test_the_tight_budget_probe_is_blocked_while_retrieval_is_unchanged(
    harness: EvaluationHarness,
) -> None:
    baseline, _ = harness.run("development", BASELINE_CONFIG)
    from agentic_ai_lab.evaluation.rag_runner import DEVELOPMENT_PROBES

    tight = next(p for p in DEVELOPMENT_PROBES if p.config_id == "w08-probe-tight-budget")
    probe, _ = harness.run("development", tight)
    thresholds, reasons, _ = compare_metrics(baseline, probe, harness.gate)
    statuses = {t.metric: t.status for t in thresholds}
    assert all(
        statuses[m] == "pass"
        for m in ("recall_at_k", "precision_at_k", "mrr", "hit_rate_at_k", "ndcg_at_k")
    )
    assert {r.check for r in reasons} == {
        "non_regression:correct_answers",
        "non_regression:per_case_answers",
    }


def test_latency_is_not_a_gate_input(
    dataset: FrozenDataset,
    harness: EvaluationHarness,
    holdout_runs: tuple[EvaluationRun, EvaluationRun],
) -> None:
    text = json.dumps([r.model_dump(mode="json") for r in holdout_runs])
    assert "_ms" not in text
    config: GateConfig = harness.gate
    assert config.latency_threshold is None
    assert CANDIDATE_CONFIG.config_id in text
