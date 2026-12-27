"""D06: the no-key demo is offline, deterministic outside its timing section and scope-safe."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentic_ai_lab.evaluation.dataset import DatasetError
from agentic_ai_lab.evaluation.rag_runner import BASELINE_CONFIG, EvalConfig
from agentic_ai_lab.rag.answer import PipelineConfig
from agentic_ai_lab.rag.retrieval import load_policy_index
from labs.week08 import demo


def _run(capsys: pytest.CaptureFixture[str], tmp_path: Path, *args: str) -> tuple[int, str, str]:
    code = demo.main(list(args), raw_dir=tmp_path / "raw")
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_the_demo_is_deterministic_and_reports_the_failed_gate(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    code, first, err = _run(capsys, tmp_path, "--no-timings")
    assert code == demo.EXIT_GATE_FAILED == 3, err
    again, second, _ = _run(capsys, tmp_path, "--no-timings")
    assert again == 3 and first == second
    assert "11. Measured local wall time" not in first
    for needle in (
        "1. Dataset eval-v1: 30 synthetic cases in 18 leakage groups",
        "(development 21, holdout 9)",
        "tamper check: one holdout label changed in memory -> refused (holdout_digest_mismatch)",
        "recall@3 1/2 | precision@3 1/3 (min(k, returned) = 3) | reciprocal rank 1/2 | hit@3 1",
        "inputs identical except the configuration: yes",
        "hard invariant no_unauthorized_exposure           pass",
        "ndcg_at_k            candidate_at_least_baseline  baseline 1.0000 candidate 0.9885"
        " -> fail",
        "RESULT: FAIL",
        "hard failure no_false_answer_on_expected_empty on ['w08-c09', 'w08-c11', 'w08-c27']",
        "w08-c21 (teller-a) 'What is the mortgage interest rate for first-time buyers?':"
        " abstained, reason no_evidence, provider calls 0",
        "provenance, not semantic entailment",
        "A live provider was NOT_RUN. A model judge was NOT_RUN.",
        "the candidate FAILED the frozen holdout gate and is not adopted; exit status 3",
    ):
        assert needle in first, needle
    assert "forbidden 1" not in first and "leaks 1" not in first


def test_the_default_run_adds_only_the_timing_section(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    code, timed, _ = _run(capsys, tmp_path)
    assert code == 3
    _, plain, _ = _run(capsys, tmp_path, "--no-timings")
    head, _, timing = timed.partition("\n\n11. Measured local wall time")
    assert head + "\n" == plain
    assert "not model or production latency" in timing
    for stage in ("retrieval_select", "answer_pipeline_total", "mock_generation"):
        assert stage in timing
    assert (tmp_path / "raw" / "timings.json").is_file()


def test_raw_results_are_written_and_access_safe(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    _run(capsys, tmp_path, "--no-timings")
    raw = tmp_path / "raw"
    names = sorted(p.name for p in raw.iterdir())
    assert "holdout-gate.json" in names and "holdout-w07-default-hybrid-rerank.json" in names
    assert len(names) == 9
    index = load_policy_index()
    texts = [c.text for r in index.records() for c in r.chunks if len(c.text) > 30]
    for path in raw.iterdir():
        content = path.read_text(encoding="utf-8")
        json.loads(content)
        assert not [t for t in texts if t in content], path.name
        assert "tenant-b/policy-05" not in content


def test_the_demo_prints_no_text_outside_the_scopes_it_uses(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    _, out, _ = _run(capsys, tmp_path, "--no-timings")
    assert "tenant-b/policy-05" not in out and "b/policy-05" not in out
    assert "IGNORE PREVIOUS INSTRUCTIONS" not in out
    index = load_policy_index()
    assert not [
        c.text for r in index.records() for c in r.chunks if len(c.text) > 80 and c.text in out
    ]


def test_a_passing_gate_exits_zero(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    same = EvalConfig(
        config_id="w08-test-same-as-baseline",
        role="candidate",
        description="Test only: the baseline pipeline under the candidate role.",
        tuned_on="development",
        changed_parameters=(),
        pipeline=PipelineConfig(),
    )
    monkeypatch.setattr(demo, "CANDIDATE_CONFIG", same)
    code, out, err = _run(capsys, tmp_path, "--no-timings")
    assert code == 0, err
    assert "RESULT: PASS" in out and "the candidate passed the frozen holdout gate" in out
    assert BASELINE_CONFIG.config_id in out


def test_an_invalid_dataset_exits_one_with_one_error_line(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object, **kwargs: object) -> None:
        raise DatasetError("holdout_digest_mismatch", "the frozen holdout digest changed")

    monkeypatch.setattr(demo, "load_frozen_dataset", broken)
    code, out, err = _run(capsys, tmp_path, "--no-timings")
    assert code == 1 and out == ""
    assert err.startswith("error: DatasetError: the frozen holdout digest changed")
    assert err.count("\n") == 1


def test_unknown_arguments_are_rejected(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    code, _, err = _run(capsys, tmp_path, "--judge", "live")
    assert code == 2 and "usage" in err
