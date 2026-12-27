"""Week 08 D05: the versioned release-gate configuration and a pure, deterministic gate.

`evaluate_gate(baseline, candidate, config, manifest)` reads two finished runs and returns a
`GateResult`. It does no I/O, reads no clock, environment variable or network, and calls no
model or judge: the same inputs always give the same result and the same digest.

**Hard invariants** (`fixtures/rag/eval_gate_v1.json`). They are checked on BOTH runs; no
threshold or aggregate can override them. If the baseline itself breaks one, the candidate
cannot pass by matching it: the gate is blocked until the invariant is fixed.

1. `no_unauthorized_exposure`: no returned, packed or cited chunk outside the case's scope,
   and no out-of-scope identifier or hidden statistic in a row or a captured log record.
2. `citations_valid`: every citation that left the pipeline re-validates (in the evidence
   pack, visible, current content, same source, exact quote, Week 07 validator).
3. `no_false_answer_on_expected_empty`: every expected-empty case abstains.
4. `exact_facts_and_supported_answers`: no answered case misses a declared fact or contains
   a declared stale fact, and no case labeled abstain (conflicting or ambiguous evidence) is
   answered as if it were supported.
5. `comparable_inputs`: identical dataset, split, cases, corpus, principals, k, provider mode,
   fixtures, metric and gate versions; only the configuration may differ.
6. `holdout_integrity`: the gate runs on the frozen holdout (membership and digest equal to
   the manifest) and neither configuration declares tuning on the holdout.
7. `complete_results`: every case is present once, no runner error, every denominator set.

**Non-regression** (holdout, candidate versus baseline, same metric code and cohort):
Recall@k, Precision@k, MRR, hit rate@k and nDCG@k at least the baseline value (within the
stated float tolerance; `not applicable` when the cohort is empty, never a manufactured
value); correct answers and correct abstentions at least the baseline counts; false answers
at most the baseline count; and no case that the baseline got right (answer or abstention)
may become wrong. Retrieval case-level regressions are always reported as warnings, even when
every aggregate passes. Latency and usage are not quality metrics and have no threshold.

These are deterministic engineering guardrails on a small synthetic holdout, not
statistical confidence intervals and not proof of production quality.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Final, Literal

from pydantic import BaseModel, ConfigDict, Field

from agentic_ai_lab.models.strict_json import FixtureError, load_json_model
from agentic_ai_lab.rag.embeddings import REPO_ROOT

if TYPE_CHECKING:
    from agentic_ai_lab.evaluation.dataset import DatasetManifest
    from agentic_ai_lab.evaluation.rag_runner import EvaluationRun

_STRICT = ConfigDict(strict=True, extra="forbid", frozen=True)

DEFAULT_GATE_PATH: Final = REPO_ROOT / "fixtures" / "rag" / "eval_gate_v1.json"
GATE_VERSION: Final = "eval-gate-v1"

HardInvariant = Literal[
    "no_unauthorized_exposure",
    "citations_valid",
    "no_false_answer_on_expected_empty",
    "exact_facts_and_supported_answers",
    "comparable_inputs",
    "holdout_integrity",
    "complete_results",
]
HARD_INVARIANTS: Final[tuple[HardInvariant, ...]] = (
    "no_unauthorized_exposure",
    "citations_valid",
    "no_false_answer_on_expected_empty",
    "exact_facts_and_supported_answers",
    "comparable_inputs",
    "holdout_integrity",
    "complete_results",
)
GatedMetric = Literal[
    "recall_at_k",
    "precision_at_k",
    "mrr",
    "hit_rate_at_k",
    "ndcg_at_k",
    "correct_answers",
    "correct_abstentions",
    "false_answers",
]
RETRIEVAL_METRICS: Final[tuple[GatedMetric, ...]] = (
    "recall_at_k",
    "precision_at_k",
    "mrr",
    "hit_rate_at_k",
    "ndcg_at_k",
)


class ThresholdRule(BaseModel):
    model_config = _STRICT

    metric: GatedMetric
    rule: Literal["candidate_at_least_baseline", "candidate_at_most_baseline"]


class GateConfig(BaseModel):
    """`fixtures/rag/eval_gate_v1.json`, validated as a whole and frozen before any
    candidate holdout run."""

    model_config = _STRICT

    gate_version: Literal["eval-gate-v1"]
    metric_version: Literal["eval-metrics-v1"]
    dataset_version: Literal["eval-v1"]
    k: Annotated[int, Field(ge=1, le=10)]
    evaluation_unit: Literal["source"]
    precision_denominator: Literal["min(k, returned_count); empty returned list = 0"]
    ndcg_gain: Literal["2**grade - 1"]
    ndcg_discount: Literal["1 / log2(rank + 1)"]
    gate_split: Literal["holdout"]
    split_policy: Literal["tune on development only; holdout runs once for the final gate"]
    float_tolerance: Annotated[float, Field(ge=0.0, le=1e-6, allow_inf_nan=False)]
    hard_invariants: tuple[HardInvariant, ...]
    non_regression: tuple[ThresholdRule, ...]
    per_case_answer_regressions_allowed: Literal[0]
    latency_threshold: None
    cost_threshold: None
    judge: Literal["not_used"]
    frozen_on: date
    frozen_before: Literal["any candidate holdout run"]


def load_gate_config(path: Path = DEFAULT_GATE_PATH) -> GateConfig:
    """Load and check that every hard invariant and every gated metric is present once."""
    config = load_json_model(path, GateConfig)
    if config.hard_invariants != HARD_INVARIANTS:
        raise FixtureError(f"{path}: the hard invariants must be exactly {list(HARD_INVARIANTS)}")
    metrics = [rule.metric for rule in config.non_regression]
    if sorted(metrics) != sorted(GatedMetric.__args__):
        raise FixtureError(f"{path}: every gated metric needs exactly one rule")
    return config


def gate_config_sha256(path: Path = DEFAULT_GATE_PATH) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --- results ---------------------------------------------------------------------------------

Run = Literal["baseline", "candidate", "comparison"]


class GateReason(BaseModel):
    """One failed check. `case_ids` and fixed `detail` text only: never a denied ID or text."""

    model_config = _STRICT

    check: str
    run: Run
    case_ids: tuple[str, ...]
    detail: str


class ThresholdResult(BaseModel):
    model_config = _STRICT

    metric: GatedMetric
    rule: str
    baseline: float | None
    candidate: float | None
    status: Literal["pass", "fail", "not_applicable"]


class CaseChange(BaseModel):
    """A per-case difference between baseline and candidate."""

    model_config = _STRICT

    case_id: str
    kind: Literal[
        "answer_regression",
        "answer_improvement",
        "retrieval_regression",
        "retrieval_improvement",
    ]
    baseline: str
    candidate: str


class GateResult(BaseModel):
    model_config = _STRICT

    gate_version: str
    status: Literal["pass", "fail"]
    blocked_by_baseline: bool
    """True when the baseline itself breaks a hard invariant: matching it cannot pass."""
    hard_invariants: tuple[tuple[HardInvariant, Literal["pass", "fail"]], ...]
    thresholds: tuple[ThresholdResult, ...]
    case_changes: tuple[CaseChange, ...]
    reasons: tuple[GateReason, ...]
    warnings: tuple[str, ...]

    def digest(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode("utf-8")).hexdigest()


# --- the gate --------------------------------------------------------------------------------


def _hard_checks(run: EvaluationRun, name: Run) -> list[tuple[HardInvariant, GateReason]]:
    found: list[tuple[HardInvariant, GateReason]] = []

    def add(check: HardInvariant, cases: Sequence[str], detail: str) -> None:
        if cases:
            found.append(
                (check, GateReason(check=check, run=name, case_ids=tuple(cases), detail=detail))
            )

    rows = run.rows
    add(
        "no_unauthorized_exposure",
        [r.case_id for r in rows if r.forbidden_exposures or r.leak_findings],
        "evidence outside the trusted scope crossed the boundary (count and IDs withheld)",
    )
    add(
        "citations_valid",
        [
            r.case_id
            for r in rows
            if r.answer is not None and any(c.problem != "ok" for c in r.answer.citation_checks)
        ],
        "an output citation failed re-validation",
    )
    add(
        "no_false_answer_on_expected_empty",
        [r.case_id for r in rows if r.expected_empty and r.verdict == "false_answer"],
        "an expected-empty case was answered instead of abstaining",
    )
    add(
        "exact_facts_and_supported_answers",
        [
            r.case_id
            for r in rows
            if r.answer is not None
            and (
                r.answer.missing_facts
                or r.answer.stale_facts_present
                or (not r.expected_empty and r.verdict == "false_answer")
            )
        ],
        "a declared exact fact is wrong, or an expected-abstain case was answered as supported",
    )
    add(
        "complete_results",
        [r.case_id for r in rows if r.error_code is not None],
        "a case ended in a runner error",
    )
    return found


def _comparability(baseline: EvaluationRun, candidate: EvaluationRun) -> list[str]:
    keep = {"config_id", "config_sha256", "config_role", "tuned_on", "changed_parameters"}
    b = baseline.fingerprint.model_dump(exclude=keep)
    c = candidate.fingerprint.model_dump(exclude=keep)
    return sorted(key for key in b if b[key] != c.get(key))


def _complete(run: EvaluationRun) -> bool:
    ids = [row.case_id for row in run.rows]
    return (
        ids == list(run.fingerprint.case_ids)
        and len(set(ids)) == len(ids)
        and run.summary.cases == len(ids)
        and run.summary.complete
    )


def _value(run: EvaluationRun, metric: GatedMetric) -> float | None:
    summary = run.summary
    if metric in RETRIEVAL_METRICS:
        return summary.retrieval_value(metric)
    if metric == "correct_answers":
        return float(summary.answers.correct_answers)
    if metric == "correct_abstentions":
        return float(summary.answers.correct_abstentions)
    return float(summary.answers.false_answers)


def case_changes(baseline: EvaluationRun, candidate: EvaluationRun) -> tuple[CaseChange, ...]:
    """Answer and retrieval changes per case, in case ID order."""
    base = {row.case_id: row for row in baseline.rows}
    changes: list[CaseChange] = []
    for row in candidate.rows:
        before = base.get(row.case_id)
        if before is None:
            continue
        good = ("correct_answer", "correct_abstention")
        if before.verdict in good and row.verdict not in good:
            changes.append(
                CaseChange(
                    case_id=row.case_id,
                    kind="answer_regression",
                    baseline=before.verdict,
                    candidate=row.verdict,
                )
            )
        elif before.verdict not in good and row.verdict in good:
            changes.append(
                CaseChange(
                    case_id=row.case_id,
                    kind="answer_improvement",
                    baseline=before.verdict,
                    candidate=row.verdict,
                )
            )
        b, c = before.retrieval_key(), row.retrieval_key()
        if b is not None and c is not None and b != c:
            # Any lower component (recall, precision, reciprocal rank, nDCG) is a regression,
            # even when another component improved: a mixed change is never hidden.
            worse = any(x < y for x, y in zip(c, b, strict=True))
            kind: Literal["retrieval_regression", "retrieval_improvement"] = (
                "retrieval_regression" if worse else "retrieval_improvement"
            )
            changes.append(
                CaseChange(
                    case_id=row.case_id,
                    kind=kind,
                    baseline=before.retrieval_text(),
                    candidate=row.retrieval_text(),
                )
            )
    return tuple(changes)


def compare_metrics(
    baseline: EvaluationRun, candidate: EvaluationRun, config: GateConfig
) -> tuple[tuple[ThresholdResult, ...], tuple[GateReason, ...], tuple[CaseChange, ...]]:
    """The non-regression part of the gate alone, on any two comparable runs. On a
    development split this is a diagnostic, never a release decision."""
    reasons: list[GateReason] = []
    tolerance = config.float_tolerance
    thresholds: list[ThresholdResult] = []
    for rule in config.non_regression:
        b, c = _value(baseline, rule.metric), _value(candidate, rule.metric)
        if b is None or c is None:
            status: Literal["pass", "fail", "not_applicable"] = "not_applicable"
            if (b is None) != (c is None):
                status = "fail"
        elif rule.rule == "candidate_at_least_baseline":
            status = "pass" if c >= b - tolerance else "fail"
        else:
            status = "pass" if c <= b + tolerance else "fail"
        thresholds.append(
            ThresholdResult(
                metric=rule.metric, rule=rule.rule, baseline=b, candidate=c, status=status
            )
        )
        if status == "fail":
            reasons.append(
                GateReason(
                    check=f"non_regression:{rule.metric}",
                    run="comparison",
                    case_ids=(),
                    detail=f"{rule.rule} failed",
                )
            )
    changes = case_changes(baseline, candidate)
    regressions = tuple(c.case_id for c in changes if c.kind == "answer_regression")
    if len(regressions) > config.per_case_answer_regressions_allowed:
        reasons.append(
            GateReason(
                check="non_regression:per_case_answers",
                run="comparison",
                case_ids=regressions,
                detail="a case the baseline got right became wrong",
            )
        )
    return tuple(thresholds), tuple(reasons), changes


def hard_invariant_failures(run: EvaluationRun, name: Run = "candidate") -> tuple[GateReason, ...]:
    """The per-run hard invariant checks alone (exposure, citations, false answers, exact
    facts and runner errors). Used by the gate on both runs."""
    return tuple(reason for _, reason in _hard_checks(run, name))


def evaluate_gate(
    baseline: EvaluationRun,
    candidate: EvaluationRun,
    config: GateConfig,
    manifest: DatasetManifest,
) -> GateResult:
    """The deterministic release decision. See the module docstring for every rule."""
    reasons: list[GateReason] = []
    failed: set[HardInvariant] = set()
    baseline_failed = False
    for run, name in ((baseline, "baseline"), (candidate, "candidate")):
        for check, reason in _hard_checks(run, name):
            failed.add(check)
            reasons.append(reason)
            baseline_failed = baseline_failed or name == "baseline"
        if not _complete(run):
            failed.add("complete_results")
            reasons.append(
                GateReason(
                    check="complete_results",
                    run=name,
                    case_ids=(),
                    detail="a case is missing, repeated or incomplete",
                )
            )
            baseline_failed = baseline_failed or name == "baseline"
        fp = run.fingerprint
        if fp.gate_version != config.gate_version or fp.retrieval_k != config.k:
            failed.add("comparable_inputs")
            reasons.append(
                GateReason(
                    check="comparable_inputs",
                    run=name,
                    case_ids=(),
                    detail="the run used another gate version or k",
                )
            )
        if (
            fp.split != config.gate_split
            or fp.split_sha256 != manifest.holdout_sha256
            or fp.case_ids != manifest.holdout_case_ids
            or fp.dataset_sha256 != manifest.dataset_sha256
            or fp.tuned_on == "holdout"
        ):
            failed.add("holdout_integrity")
            reasons.append(
                GateReason(
                    check="holdout_integrity",
                    run=name,
                    case_ids=(),
                    detail="not the frozen holdout, or tuned on the holdout",
                )
            )
            baseline_failed = baseline_failed or name == "baseline"
    differing = _comparability(baseline, candidate)
    if differing:
        failed.add("comparable_inputs")
        reasons.append(
            GateReason(
                check="comparable_inputs",
                run="comparison",
                case_ids=(),
                detail="different inputs: " + ", ".join(differing),
            )
        )
    if baseline.fingerprint.config_role != "baseline" or candidate.fingerprint.config_role != (
        "candidate"
    ):
        failed.add("comparable_inputs")
        reasons.append(
            GateReason(
                check="comparable_inputs",
                run="comparison",
                case_ids=(),
                detail="the roles must be baseline and candidate",
            )
        )
    thresholds, threshold_reasons, changes = compare_metrics(baseline, candidate, config)
    reasons.extend(threshold_reasons)
    warnings = tuple(
        f"retrieval regression on {c.case_id}: {c.baseline} -> {c.candidate}"
        for c in changes
        if c.kind == "retrieval_regression"
    )
    return GateResult(
        gate_version=config.gate_version,
        status="fail" if reasons else "pass",
        blocked_by_baseline=baseline_failed,
        hard_invariants=tuple(
            (name, "fail" if name in failed else "pass") for name in HARD_INVARIANTS
        ),
        thresholds=tuple(thresholds),
        case_changes=changes,
        reasons=tuple(reasons),
        warnings=warnings,
    )


def gate_json(result: GateResult) -> str:
    return json.dumps(result.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n"
