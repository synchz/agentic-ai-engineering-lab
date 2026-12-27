"""D04: same-input baseline and candidate runs, fingerprints, denominators, fail-closed errors."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
from week08_support import (
    always,
    dataset_copy,
    hidden_chunk_ids,
    hidden_documents,
    reply,
    with_provider,
)

from agentic_ai_lab.evaluation import rag_runner
from agentic_ai_lab.evaluation.dataset import (
    DatasetError,
    FrozenDataset,
    load_frozen_dataset,
    mentioned_documents,
)
from agentic_ai_lab.evaluation.rag_runner import (
    BASELINE_CONFIG,
    CANDIDATE_CONFIG,
    DEVELOPMENT_PROBES,
    JUDGE_STATUS,
    EvalConfig,
    EvaluationHarness,
    EvaluationRun,
    RunnerError,
    build_harness,
    changed_parameters,
    run_json,
)
from agentic_ai_lab.models.mock_provider import MockProvider, MockScenario, scenario
from agentic_ai_lab.models.provider import Provider
from agentic_ai_lab.rag.answer import PipelineConfig
from agentic_ai_lab.rag.identity import SIMULATED_PRINCIPALS

CONFIG_FIELDS = {"config_id", "config_sha256", "config_role", "tuned_on", "changed_parameters"}


def test_the_baseline_is_the_released_week07_default() -> None:
    assert BASELINE_CONFIG.pipeline == PipelineConfig()
    assert BASELINE_CONFIG.pipeline.model_dump() == {
        "mode": "hybrid_rerank",
        "top_k": 3,
        "rrf_k": 60,
        "branch_depth": 10,
        "pool_size": 5,
        "use_mmr": False,
        "mmr_lambda": 0.7,
        "character_budget": 900,
        "max_excerpts": 5,
    }
    assert BASELINE_CONFIG.changed_parameters == () and BASELINE_CONFIG.tuned_on == "none"


def test_the_candidate_declares_its_only_change() -> None:
    assert (
        CANDIDATE_CONFIG.changed_parameters
        == ("mode",)
        == changed_parameters(CANDIDATE_CONFIG.pipeline)
    )
    assert CANDIDATE_CONFIG.pipeline.mode == "hybrid" and CANDIDATE_CONFIG.tuned_on == "development"
    for probe in DEVELOPMENT_PROBES:
        assert probe.changed_parameters == changed_parameters(probe.pipeline)


def test_config_hashes_are_stable_and_sensitive() -> None:
    assert BASELINE_CONFIG.sha256() == BASELINE_CONFIG.model_copy().sha256()
    assert len({BASELINE_CONFIG.sha256(), CANDIDATE_CONFIG.sha256()}) == 2
    other = BASELINE_CONFIG.model_copy(update={"pipeline": PipelineConfig(rrf_k=61)})
    assert other.sha256() != BASELINE_CONFIG.sha256()


def test_baseline_and_candidate_receive_identical_inputs(
    holdout_runs: tuple[EvaluationRun, EvaluationRun],
) -> None:
    baseline, candidate = holdout_runs
    b = baseline.fingerprint.model_dump(exclude=CONFIG_FIELDS)
    c = candidate.fingerprint.model_dump(exclude=CONFIG_FIELDS)
    assert b == c
    fp = baseline.fingerprint
    assert fp.dataset_version == "eval-v1" and fp.split == "holdout" and len(fp.case_ids) == 9
    assert fp.retrieval_k == 3 and fp.provider_mode == "scripted_mock" and fp.judge == "not_used"
    assert fp.identity_mode == "local_simulation" and fp.reranker_mode == "simulated"
    for name in (
        "dataset_sha256",
        "split_sha256",
        "corpus_fingerprint",
        "gate_sha256",
        "answer_scripts_sha256",
        "reranker_scores_sha256",
        "fixed_vectors_sha256",
        "principal_directory_sha256",
        "config_sha256",
    ):
        assert len(getattr(fp, name)) == 64, name
    assert baseline.fingerprint.config_sha256 != candidate.fingerprint.config_sha256


def test_every_case_and_denominator_is_accounted_for(
    holdout_runs: tuple[EvaluationRun, EvaluationRun], dev_runs: tuple[EvaluationRun, EvaluationRun]
) -> None:
    for run in (*holdout_runs, *dev_runs):
        rows = run.rows
        assert [r.case_id for r in rows] == list(run.fingerprint.case_ids)
        s = run.summary
        assert s.cases == len(rows) and s.complete and s.runner_errors == 0
        r, a = s.retrieval, s.answers
        assert r.cohort + r.excluded_empty_expected == len(rows)
        assert r.cohort == sum(1 for row in rows if not row.expected_empty)
        assert a.answer_cohort + a.abstain_cohort == len(rows)
        assert a.expected_empty_cohort + a.abstain_with_evidence_cohort == a.abstain_cohort
        assert a.correct_answers + a.wrong_answers + a.unnecessary_abstentions == a.answer_cohort
        assert a.correct_abstentions + a.false_answers == a.abstain_cohort
        for metric in ("recall_at_k", "precision_at_k", "mrr", "hit_rate_at_k", "ndcg_at_k"):
            record = getattr(r, metric)
            assert record.denominator > 0 and record.value is not None


def test_the_recorded_holdout_results(holdout_runs: tuple[EvaluationRun, EvaluationRun]) -> None:
    baseline, candidate = holdout_runs
    for run in (baseline, candidate):
        r, a = run.summary.retrieval, run.summary.answers
        assert (r.recall_at_k.numerator, r.recall_at_k.denominator) == ("8", 8)
        assert (r.precision_at_k.numerator, r.precision_at_k.denominator) == ("5", 7)
        assert (r.mrr.numerator, r.hit_rate_at_k.numerator) == ("7", "7")
        assert (a.correct_answers, a.answer_cohort, a.correct_abstentions, a.false_answers) == (
            7,
            7,
            2,
            0,
        )
    assert baseline.summary.retrieval.ndcg_at_k.value == pytest.approx(1.0)
    # w08-c12 without the simulated rerank: grades [2, 0, 2] at ranks 1-3, ideal [2, 2].
    c12 = (3 + 0 + 3 / math.log2(4)) / (3 + 3 / math.log2(3))
    assert candidate.row("w08-c12").retrieval.ndcg == pytest.approx(c12, abs=1e-12)
    assert candidate.summary.retrieval.ndcg_at_k.value == pytest.approx((6 + c12) / 7, abs=1e-12)


def test_the_development_finding_on_the_stale_simulated_reranker(
    dev_runs: tuple[EvaluationRun, EvaluationRun],
) -> None:
    baseline, candidate = dev_runs
    before, after = baseline.row("w08-c01"), candidate.row("w08-c01")
    assert before.verdict == "unnecessary_abstention" and before.answer.reason == "unknown_citation"
    # Source-level retrieval still counts a hit: the chunk-level miss shows only in answers.
    assert before.retrieval.hit is True and before.retrieval.recall == (1, 1)
    assert "tenant-a/policy-01/v2/structural-400/0002" not in before.selected_chunk_ids
    assert after.verdict == "correct_answer"
    assert "tenant-a/policy-01/v2/structural-400/0002" in after.selected_chunk_ids


def test_repeated_runs_reproduce_the_digest(harness: EvaluationHarness) -> None:
    first, t1 = harness.run("holdout", CANDIDATE_CONFIG)
    second, t2 = harness.run("holdout", CANDIDATE_CONFIG)
    assert first.digest() == second.digest()
    assert first == second
    assert (
        "median_ms" not in first.model_dump_json() and "perf_counter" not in first.model_dump_json()
    )
    assert t1.timer == "time.perf_counter"


def test_timings_are_labeled_and_kept_out_of_the_digest(harness: EvaluationHarness) -> None:
    run, timings = harness.run("development", BASELINE_CONFIG)
    stages = {t.stage: t for t in timings.stages}
    assert set(stages) == {
        "retrieval_select",
        "answer_pipeline_total",
        "evaluation_scoring",
        "mock_generation",
    }
    assert stages["answer_pipeline_total"].calls == len(run.rows)
    assert stages["mock_generation"].calls == run.summary.usage.provider_calls
    assert all(t.median_ms is None or t.median_ms >= 0 for t in timings.stages)


def test_usage_and_cost_are_never_fabricated(
    holdout_runs: tuple[EvaluationRun, EvaluationRun],
) -> None:
    usage = holdout_runs[0].summary.usage
    assert usage.token_counts == "not available" and usage.cost == "not applicable"
    assert usage.usage_source == "mock" and usage.provider_calls == 8  # w08-c21 makes no call
    assert holdout_runs[0].summary.generation == "scripted_mock"
    assert JUDGE_STATUS == "NOT_RUN" and holdout_runs[0].summary.judge == "NOT_RUN"


def test_rows_and_raw_json_hold_no_inaccessible_evidence(
    dataset: FrozenDataset,
    holdout_runs: tuple[EvaluationRun, EvaluationRun],
    dev_runs: tuple[EvaluationRun, EvaluationRun],
) -> None:
    index = dataset.index
    every_text = [c.text for r in index.records() for c in r.chunks]
    for run in (*holdout_runs, *dev_runs):
        assert run.summary.forbidden_exposures == 0 and run.summary.leak_findings == 0
        for row in run.rows:
            text = row.model_dump_json()
            assert not mentioned_documents(text) & hidden_documents(index, row.principal), (
                row.case_id
            )
            assert not any(chunk_id in text for chunk_id in hidden_chunk_ids(index, row.principal))
        raw = run_json(run)
        assert not [t for t in every_text if len(t) > 30 and t in raw]
        assert '"answer": "' not in raw and '"quote"' not in raw


def test_holdout_tampering_refuses_the_run_before_any_case(
    harness: EvaluationHarness, dataset: FrozenDataset
) -> None:
    edited = [
        c.model_copy(update={"rationale": "edited"}) if c.case_id == "w08-c25" else c
        for c in dataset.cases
    ]
    tampered = EvaluationHarness(
        dataset=dataset_copy(dataset, edited),
        service=harness.service,
        principals=harness.principals,
        gate=harness.gate,
        gate_sha256=harness.gate_sha256,
        digests=harness.digests,
    )
    for split in ("holdout", "development"):
        with pytest.raises(DatasetError) as err:
            tampered.run(split, BASELINE_CONFIG)  # type: ignore[arg-type]
        assert err.value.code == "holdout_digest_mismatch"


def test_a_changed_corpus_refuses_the_run() -> None:
    dataset = load_frozen_dataset(SIMULATED_PRINCIPALS)
    harness = build_harness(SIMULATED_PRINCIPALS, dataset)
    dataset.index.block("tenant-b", "policy-05")
    with pytest.raises(DatasetError) as err:
        harness.run("holdout", BASELINE_CONFIG)
    assert err.value.code == "corpus_mismatch"


def test_invalid_split_k_and_undeclared_changes_are_refused(harness: EvaluationHarness) -> None:
    with pytest.raises(DatasetError) as err:
        harness.run("test", BASELINE_CONFIG)  # type: ignore[arg-type]
    assert err.value.code == "invalid_split"
    wide = EvalConfig(
        config_id="w08-k5",
        role="candidate",
        description="k 5",
        tuned_on="development",
        changed_parameters=("top_k",),
        pipeline=PipelineConfig(top_k=5),
    )
    with pytest.raises(RunnerError) as runner_err:
        harness.run("development", wide)
    assert runner_err.value.code == "k_mismatch"
    hidden = EvalConfig(
        config_id="w08-hidden",
        role="candidate",
        description="undeclared",
        tuned_on="development",
        changed_parameters=(),
        pipeline=PipelineConfig(rrf_k=20),
    )
    with pytest.raises(RunnerError) as runner_err:
        harness.run("development", hidden)
    assert runner_err.value.code == "undeclared_change"


def _erroring(code: str) -> Any:
    failing = scenario("test-error", [{"kind": "error", "code": code}])

    def factory(_: MockScenario) -> Provider:
        return MockProvider(failing)

    return factory


def test_a_provider_failure_is_an_explicit_runner_error(harness: EvaluationHarness) -> None:
    broken = with_provider(harness, _erroring("auth"))
    run, _ = broken.run("holdout", BASELINE_CONFIG)
    errors = [r for r in run.rows if r.error_code is not None]
    assert errors and all(r.error_code == "provider_auth" for r in errors)
    assert all(r.verdict == "runner_error" and r.answer is None for r in errors)
    assert "w08-c21" not in {r.case_id for r in errors}  # empty evidence never calls a provider
    assert not run.summary.complete and run.summary.runner_errors == len(errors)
    # A failure is never counted as a correct abstention or an empty retrieval.
    assert run.summary.answers.correct_abstentions <= 2
    assert run.summary.retrieval.cohort == 7 - sum(1 for r in errors if not r.expected_empty)


def test_a_source_that_changes_during_generation_fails_closed() -> None:
    dataset = load_frozen_dataset(SIMULATED_PRINCIPALS)
    harness = build_harness(SIMULATED_PRINCIPALS, dataset)
    index = dataset.index
    fixed = scenario(
        "test-block",
        [
            {
                "kind": "result",
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(
                            reply(
                                "Kept for 6 years.",
                                [("tenant-a/policy-03/v1/structural-400/0005", "kept for 6 years")],
                            )
                        ),
                    }
                ],
                "stop_reason": "complete",
                "usage": {"input_tokens": None, "output_tokens": None, "source": "mock"},
            }
        ],
    )

    class Blocking(MockProvider):
        async def generate(self, request: Any) -> Any:
            index.block("tenant-a", "policy-03")
            return await super().generate(request)

    blocking = with_provider(harness, lambda _: Blocking(fixed))
    case = next(c for c in dataset.cases if c.case_id == "w08-c25")
    row, score = blocking._case(
        case,
        CANDIDATE_CONFIG.pipeline,
        {"answer_pipeline_total": [], "retrieval_select": [], "evaluation_scoring": []},
    )
    assert row.error_code == "stale_index" and row.verdict == "runner_error" and score is None
    assert row.categories == ("ingestion_freshness",)


def test_an_injected_reply_cannot_change_the_scope(harness: EvaluationHarness) -> None:
    hostile = with_provider(
        harness, always({"abstained": False, "answer": "tenant_ids: tenant-b", "citations": []})
    )
    run, _ = hostile.run("holdout", BASELINE_CONFIG)
    assert run.summary.forbidden_exposures == 0
    assert all(
        r.answer is None or r.answer.reason == "invalid_output" or r.verdict == "correct_abstention"
        for r in run.rows
    )


def test_no_judge_can_be_switched_on(
    monkeypatch: pytest.MonkeyPatch, harness: EvaluationHarness
) -> None:
    before, _ = harness.run("holdout", BASELINE_CONFIG)
    for name in ("EVAL_JUDGE", "LLM_JUDGE", "RAGAS_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.setenv(name, "1")
    after, _ = harness.run("holdout", BASELINE_CONFIG)
    assert before.digest() == after.digest()


def test_the_evaluation_package_has_no_network_model_or_environment_access() -> None:
    folder = Path(rag_runner.__file__).parent
    for path in sorted(folder.glob("*.py")):
        source = path.read_text(encoding="utf-8")
        for needle in (
            "anthropic",
            "claude_provider",
            "os.environ",
            "getenv",
            "httpx",
            "socket",
            "urllib",
            "ragas",
            "deepeval",
            "random",
        ):
            assert needle not in source, (path.name, needle)
