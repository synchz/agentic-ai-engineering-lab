"""Week 08 demo: an offline RAG evaluation and a deterministic release gate.

Run with: uv run --locked python -m labs.week08.demo
Deterministic output only (no timing or run-metadata section):
    uv run --locked python -m labs.week08.demo --no-timings

Everything runs on committed synthetic fixtures: the Week 05 policies plus the trusted
version-2 update, the Week 06 illustrative fixed vectors, the Week 07 BM25, RRF and
SIMULATED reranker, and the Week 04 scripted mock provider. No network, no model, no judge,
no API key and no randomness.

Exit status:
- 0: every demo check matched and the release gate PASSED for the candidate;
- 3: every demo check matched but the release gate FAILED (the candidate is not adopted);
- 1: an unexpected outcome or an execution error (one `error:` line on stderr);
- 2: unknown arguments.

Raw run results are written to `eval-runs/week08/` (ignored by git), serialized with the same
access-safe policy as the printed rows: IDs the case's principal may see, labels and counts;
no chunk text, answer text or quote.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import platform
import sys
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path

from agentic_ai_lab.evaluation.answer_metrics import ENTAILMENT_NOTE
from agentic_ai_lab.evaluation.dataset import (
    DEFAULT_DATASET_PATH,
    DEFAULT_HUMAN_REVIEW_PATH,
    DEFAULT_MANIFEST_PATH,
    DatasetError,
    EvaluationCase,
    FrozenDataset,
    load_frozen_dataset,
    load_human_review,
    split_digest,
    verify_frozen,
)
from agentic_ai_lab.evaluation.rag_runner import (
    BASELINE_CONFIG,
    CANDIDATE_CONFIG,
    DEFAULT_EVAL_SCRIPTS_PATH,
    DEVELOPMENT_PROBES,
    JUDGE_STATUS,
    EvaluationHarness,
    EvaluationRun,
    MetricRecord,
    RunnerError,
    RunTimings,
    build_harness,
    run_json,
    run_metadata,
)
from agentic_ai_lab.evaluation.release_gate import (
    DEFAULT_GATE_PATH,
    GateResult,
    compare_metrics,
    evaluate_gate,
    gate_json,
    hard_invariant_failures,
)
from agentic_ai_lab.evaluation.retrieval_metrics import (
    METRIC_VERSION,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    score_case,
)
from agentic_ai_lab.models.mock_provider import MockProvider, MockScenario, scenario
from agentic_ai_lab.models.provider import Provider
from agentic_ai_lab.models.strict_json import FixtureError
from agentic_ai_lab.rag.access import visible_chunks
from agentic_ai_lab.rag.answer import GroundedAnswerService
from agentic_ai_lab.rag.embeddings import DEFAULT_VECTORS_PATH, EmbeddingError
from agentic_ai_lab.rag.errors import IngestionError
from agentic_ai_lab.rag.identity import SIMULATED_PRINCIPALS, RequestContext
from agentic_ai_lab.rag.reranking import DEFAULT_RERANKER_SCORES_PATH
from agentic_ai_lab.rag.retrieval import DEFAULT_POLICY_DIR, SyncError

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_DIR = REPO_ROOT / "eval-runs" / "week08"
FIXTURE_FILES = (
    DEFAULT_POLICY_DIR / "manifest.json",
    DEFAULT_POLICY_DIR / "variants.json",
    DEFAULT_VECTORS_PATH,
    DEFAULT_RERANKER_SCORES_PATH,
    DEFAULT_DATASET_PATH,
    DEFAULT_MANIFEST_PATH,
    DEFAULT_GATE_PATH,
    DEFAULT_HUMAN_REVIEW_PATH,
    DEFAULT_EVAL_SCRIPTS_PATH,
)
TIMING_REPETITIONS = 3
USAGE = "usage: python -m labs.week08.demo [--no-timings]"
EXIT_GATE_FAILED = 3


class DemoCheckError(Exception):
    """An outcome did not match what the demo expects from the committed fixtures."""


def check(condition: bool, what: str) -> None:
    if not condition:
        raise DemoCheckError(f"unexpected outcome: {what}")


def short(chunk_id: str) -> str:
    """`tenant-a/policy-01/v2/structural-400/0006` -> `a/policy-01v2#6`."""
    tenant, policy, version, _, ordinal = chunk_id.split("/")
    tag = "" if version == "v1" else version
    return f"{tenant[-1]}/{policy}{tag}#{int(ordinal)}"


def short_source(source_id: str) -> str:
    """`synthetic://tenant-a/policy-01/v2` -> `a/policy-01v2`."""
    tenant, policy, version = source_id.removeprefix("synthetic://").split("/")
    return f"{tenant[-1]}/{policy}{'' if version == 'v1' else version}"


def sources(ids: Sequence[str]) -> str:
    return "[" + ", ".join(short_source(i) for i in ids) + "]"


def chunks(ids: Sequence[str]) -> str:
    return "[" + ", ".join(short(i) for i in ids) + "]"


def main(argv: Sequence[str] | None = None, *, raw_dir: Path | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args not in ([], ["--no-timings"]):
        print(USAGE, file=sys.stderr)
        return 2
    timings = args == []
    try:
        lines, gate, written = _build(raw_dir or DEFAULT_RAW_DIR)
        if timings:
            lines += _section_timings(written)
    except (DatasetError, FixtureError, IngestionError, EmbeddingError, SyncError) as err:
        print(f"error: {type(err).__name__}: {err}", file=sys.stderr)
        return 1
    except RunnerError as err:
        print(f"error: RunnerError ({err.code}): {err}", file=sys.stderr)
        return 1
    except DemoCheckError as err:
        print(f"error: {err}; check the fixtures in fixtures/rag", file=sys.stderr)
        return 1
    print("\n".join(lines))
    return 0 if gate.status == "pass" else EXIT_GATE_FAILED


class _Written:
    """The harness and the deterministic runs, handed to the timing section."""

    def __init__(self, harness: EvaluationHarness, raw_dir: Path) -> None:
        self.harness = harness
        self.raw_dir = raw_dir


def _build(raw_dir: Path) -> tuple[list[str], GateResult, _Written]:
    out = [
        "Week 08: RAG evaluation and a deterministic release gate",
        "synthetic dataset | frozen holdout | simulated principals | illustrative fixed vectors"
        " | SIMULATED reranker | scripted mock generation | no judge | no network | no key",
        "Fixtures:",
    ]
    for path in FIXTURE_FILES:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        out.append(f"  {path.relative_to(REPO_ROOT)} sha256 {digest}")
    dataset = load_frozen_dataset(SIMULATED_PRINCIPALS)
    harness = build_harness(SIMULATED_PRINCIPALS, dataset)
    out += _section_dataset(dataset)
    out += _section_hand_metrics()
    out += _section_configs(harness)
    dev_lines, dev_runs = _section_development(harness)
    out += dev_lines
    hold_lines, baseline, candidate = _section_holdout(harness)
    out += hold_lines
    gate = evaluate_gate(baseline, candidate, harness.gate, dataset.manifest)
    again = evaluate_gate(baseline, candidate, harness.gate, dataset.manifest)
    check(gate.digest() == again.digest(), "the gate is deterministic")
    out += _section_gate(gate)
    out += _section_failures(harness, dev_runs)
    out += _section_smoke(harness)
    out += _section_human_review(dataset)
    out += _write_raw(raw_dir, [*dev_runs.values(), baseline, candidate], gate)
    out += _footer(gate)
    return out, gate, _Written(harness, raw_dir)


# --- 1. dataset ------------------------------------------------------------------------------


def _section_dataset(dataset: FrozenDataset) -> list[str]:
    manifest = dataset.manifest
    cases = dataset.cases
    check(len(cases) == 30, "30 cases")
    check(manifest.split_counts.development == 21 and manifest.split_counts.holdout == 9, "21/9")
    lines = [
        "",
        f"1. Dataset {manifest.dataset_version}: {len(cases)} synthetic cases in"
        f" {manifest.group_count} leakage groups, split {manifest.split_algorithm}"
        f" (development {manifest.split_counts.development}, holdout"
        f" {manifest.split_counts.holdout})",
        f"   dataset sha256 {dataset.dataset_sha256}",
        f"   frozen holdout {list(manifest.holdout_case_ids)}",
        f"   holdout sha256 {manifest.holdout_sha256} (frozen {manifest.freeze.frozen_on},"
        f" before {manifest.freeze.frozen_before})",
        f"   corpus {manifest.corpus_id}: Week 05 manifest + trusted update of"
        f" tenant-a/policy-01 to v2; fingerprint {manifest.corpus_fingerprint}",
        "   family            development  holdout",
    ]
    for family, counts in manifest.family_counts:
        lines.append(f"   {family:17} {counts.development:11}  {counts.holdout:7}")
    check(
        all(c.development > 0 and c.holdout > 0 for _, c in manifest.family_counts),
        "every family in both splits",
    )
    expected_empty = sum(1 for c in cases if c.expected_empty)
    abstain_with_evidence = sum(
        1 for c in cases if c.expected_outcome == "abstain" and not c.expected_empty
    )
    lines.append(
        f"   expected answer {sum(1 for c in cases if c.expected_outcome == 'answer')},"
        f" expected-empty {expected_empty}, abstain with conflicting evidence"
        f" {abstain_with_evidence}; reused from Week 07"
        f" {sum(1 for c in cases if c.reused_from)} (relabeled where the version changed)"
    )
    # Tamper check: one changed holdout label is refused before anything runs.
    first = next(c for c in cases if c.split == "holdout")
    edited = first.model_copy(update={"uncertainty": "high"})
    tampered = tuple(edited if c.case_id == first.case_id else c for c in cases)
    try:
        verify_frozen(
            tampered,
            manifest,
            dataset_digest=dataset.dataset_sha256,
            fingerprint=dataset.corpus_fingerprint,
        )
        refused = "accepted"
    except DatasetError as err:
        refused = f"refused ({err.code})"
    check(refused == "refused (holdout_digest_mismatch)", "a changed holdout label is refused")
    check(split_digest(cases, "holdout") == manifest.holdout_sha256, "holdout digest")
    lines += [
        "   labels validated against the corpus and the server principal directory: every"
        " expected source current and visible, every exact fact in its source, no"
        " out-of-scope identifier in any label",
        f"   tamper check: one holdout label changed in memory -> {refused}",
    ]
    return lines


# --- 2. hand-calculated metrics --------------------------------------------------------------


def _section_hand_metrics() -> list[str]:
    expected, ranked = ("A", "C"), ("B", "A", "D")
    recall = recall_at_k(expected, ranked, 3)
    precision = precision_at_k(expected, ranked, 3)
    rr = reciprocal_rank(expected, ranked, 3)
    hit = score_case({"A": 1, "C": 1}, ranked, 3).hit
    check(recall.value == Fraction(1, 2) and precision.value == Fraction(1, 3), "recall, precision")
    check(rr == Fraction(1, 2) and hit is True, "reciprocal rank and hit")
    grades = {"A": 2, "C": 1}
    ndcg = ndcg_at_k(grades, ranked, 3)
    by_hand = (3 / math.log2(3)) / (3 + 1 / math.log2(3))
    check(ndcg is not None and abs(ndcg - by_hand) < 1e-12, "nDCG by hand")
    duplicates = recall_at_k(expected, ("A", "A", "A"), 3)
    empty = precision_at_k(expected, (), 3)
    check(duplicates.value == Fraction(1, 2), "duplicates count once")
    check(empty.value == 0 and empty.denominator == 0, "empty returned list")
    not_applicable = score_case({}, ("B",), 3)
    check(not not_applicable.applicable and not_applicable.recall is None, "empty expected")
    return [
        "",
        f"2. Retrieval metrics by hand ({METRIC_VERSION}; ranks start at 1; repeats count once)",
        "   expected {A, C}, ranked [B, A, D], k 3:",
        f"     recall@3 {recall.numerator}/{recall.denominator} | precision@3"
        f" {precision.numerator}/{precision.denominator} (min(k, returned) = 3) | reciprocal"
        f" rank {rr} | hit@3 {int(bool(hit))}",
        "   graded nDCG@3 with A = 2, C = 1 (gain 2**grade - 1, discount 1 / log2(rank + 1)):",
        "     DCG = 0/log2(2) + 3/log2(3) + 0/log2(4) = 1.8928; ideal = 3/log2(2) + 1/log2(3)"
        f" = 3.6309; nDCG = {ndcg:.4f}",
        f"   ranked [A, A, A]: recall@3 {duplicates.numerator}/{duplicates.denominator}"
        " (a repeat cannot inflate a metric)",
        f"   ranked []: precision@3 {empty.numerator}/{empty.denominator}, defined as 0, and"
        " counted as a zero-result case",
        "   expected {} (an expected-empty case): not applicable; it goes to the abstention"
        " cohort, never recall 1 or 0",
    ]


# --- 3. configurations -----------------------------------------------------------------------


def _section_configs(harness: EvaluationHarness) -> list[str]:
    lines = [
        "",
        f"3. Configurations (k {harness.gate.k}; every run uses the same dataset, corpus,"
        " server principals, provider mode and metric code)",
    ]
    for config in (BASELINE_CONFIG, CANDIDATE_CONFIG):
        p = config.pipeline
        lines += [
            f"   {config.role:9} {config.config_id} sha256 {config.sha256()[:16]}"
            f" (tuned on: {config.tuned_on}; changed: {list(config.changed_parameters) or 'none'})",
            f"             mode {p.mode}, top_k {p.top_k}, rrf_k {p.rrf_k}, branch depth"
            f" {p.branch_depth}, pool {p.pool_size}, mmr {p.use_mmr}, budget"
            f" {p.character_budget} characters, max excerpts {p.max_excerpts}",
        ]
    probes = ", ".join(
        f"{c.config_id} ({', '.join(c.changed_parameters)})" for c in DEVELOPMENT_PROBES
    )
    lines.append(f"   development probes: {probes}")
    lines.append(
        "   the candidate was chosen on the development split only; the holdout ran once"
        " for the gate after the candidate was fixed in code"
    )
    return lines


# --- 4. development --------------------------------------------------------------------------


def _metric(record: MetricRecord) -> str:
    value = "n/a" if record.value is None else f"{record.value:.4f}"
    numerator = record.numerator
    if "." in numerator or "/" in numerator:
        numerator = f"{float(Fraction(numerator)):.4f}"
    return f"{numerator}/{record.denominator} = {value}"


def _summary_lines(run: EvaluationRun) -> list[str]:
    r = run.summary.retrieval
    a = run.summary.answers
    return [
        f"     retrieval (cohort {r.cohort}; expected-empty excluded {r.excluded_empty_expected}):"
        f" recall@{r.k} {_metric(r.recall_at_k)} | precision@{r.k} {_metric(r.precision_at_k)}"
        f" | MRR {_metric(r.mrr)} | hit@{r.k} {_metric(r.hit_rate_at_k)} | nDCG@{r.k}"
        f" {_metric(r.ndcg_at_k)}",
        f"     answers: correct {a.correct_answers}/{a.answer_cohort}, unnecessary abstentions"
        f" {a.unnecessary_abstentions}, wrong {a.wrong_answers} | correct abstentions"
        f" {a.correct_abstentions}/{a.abstain_cohort} (expected-empty"
        f" {a.correct_abstentions_expected_empty}/{a.expected_empty_cohort}, conflicting"
        f" {a.correct_abstentions_with_evidence}/{a.abstain_with_evidence_cohort}) | false"
        f" answers {a.false_answers}",
        f"     citations: valid replies {a.citation_validity.numerator}/"
        f"{a.citation_validity.denominator}, coverage {a.citation_coverage.numerator}/"
        f"{a.citation_coverage.denominator}, exact facts {a.exact_facts.numerator}/"
        f"{a.exact_facts.denominator}, provenance-only answers {a.provenance_only_answers} |"
        f" expected-empty with retrieved evidence {r.expected_empty_with_results}/"
        f"{a.expected_empty_cohort} | forbidden {run.summary.forbidden_exposures}, log or row"
        f" leaks {run.summary.leak_findings}, runner errors {run.summary.runner_errors}",
    ]


def _section_development(harness: EvaluationHarness) -> tuple[list[str], dict[str, EvaluationRun]]:
    runs: dict[str, EvaluationRun] = {}
    for config in (BASELINE_CONFIG, CANDIDATE_CONFIG, *DEVELOPMENT_PROBES):
        runs[config.config_id], _ = harness.run("development", config)
    baseline = runs[BASELINE_CONFIG.config_id]
    lines = [
        "",
        "4. Development split (21 cases): for iteration only, never a release decision",
    ]
    for config in (BASELINE_CONFIG, CANDIDATE_CONFIG, *DEVELOPMENT_PROBES):
        run = runs[config.config_id]
        check(run.summary.forbidden_exposures == 0, f"no exposure in {config.config_id}")
        check(run.summary.leak_findings == 0, f"no leak in {config.config_id}")
        lines.append(f"   {config.config_id}:")
        lines += _summary_lines(run)
        if config is not BASELINE_CONFIG:
            _, reasons, changes = compare_metrics(baseline, run, harness.gate)
            failing = [r.check.removeprefix("non_regression:") for r in reasons]
            moved = [f"{c.case_id} {c.kind.replace('_', ' ')}" for c in changes]
            lines.append(
                f"     versus baseline: non-regression"
                f" {'pass' if not failing else 'FAIL ' + str(failing)};"
                f" case changes {moved or 'none'}"
            )
    tight = runs["w08-probe-tight-budget"]
    check(
        tight.summary.retrieval.recall_at_k == baseline.summary.retrieval.recall_at_k
        and tight.summary.answers.correct_answers < baseline.summary.answers.correct_answers,
        "the tight budget keeps retrieval and loses answers",
    )
    vector = runs["w08-probe-vector-only"]
    check(
        vector.summary.retrieval.expected_empty_with_results
        < baseline.summary.retrieval.expected_empty_with_results,
        "vector only returns less evidence on expected-empty cases",
    )
    lines += [
        "   reading: the tight budget keeps every retrieval metric and loses answers (packed"
        " evidence is clipped), so retrieval hit@k cannot prove answer correctness; vector only"
        " has fewer lexical false matches on expected-empty cases but far lower recall",
    ]
    return lines, runs


# --- 5. holdout ------------------------------------------------------------------------------


def _row_line(run: EvaluationRun, case_id: str) -> str:
    row = run.row(case_id)
    returned = sources(row.retrieval.returned_sources) if row.retrieval else "-"
    reason = row.answer.reason if row.answer and row.answer.reason else "-"
    categories = ", ".join(row.categories) or "-"
    return (
        f"{chunks(row.selected_chunk_ids):42} sources {returned:30} {row.verdict}"
        f" ({reason}); exposures {row.forbidden_exposures}; categories {categories}"
    )


def _section_holdout(harness: EvaluationHarness) -> tuple[list[str], EvaluationRun, EvaluationRun]:
    baseline, _ = harness.run("holdout", BASELINE_CONFIG)
    candidate, _ = harness.run("holdout", CANDIDATE_CONFIG)
    repeat, _ = harness.run("holdout", CANDIDATE_CONFIG)
    check(repeat.digest() == candidate.digest(), "a repeated holdout run has the same digest")
    same = baseline.fingerprint.model_dump(
        exclude={"config_id", "config_sha256", "config_role", "tuned_on", "changed_parameters"}
    ) == candidate.fingerprint.model_dump(
        exclude={"config_id", "config_sha256", "config_role", "tuned_on", "changed_parameters"}
    )
    check(same, "baseline and candidate inputs are identical")
    lines = [
        "",
        f"5. Frozen holdout ({len(baseline.rows)} cases), run once per configuration for the gate",
        f"   inputs identical except the configuration: {'yes' if same else 'NO'} (dataset,"
        " split digest, cases, corpus, principals, k, provider mode, fixtures, metric and gate"
        " versions)",
        "   per case (selected chunks -> distinct sources at k 3, verdict, safe categories):",
    ]
    cases = {c.case_id: c for c in harness.dataset.cases}
    for row in baseline.rows:
        case: EvaluationCase = cases[row.case_id]
        lines.append(
            f"   {row.case_id} {row.principal:10} {case.family:16} expect {case.expected_outcome}"
            f" {sources(case.expected_source_ids) if case.expected_sources else '(no source)'}"
        )
        lines.append(f"     baseline  {_row_line(baseline, row.case_id)}")
        lines.append(f"     candidate {_row_line(candidate, row.case_id)}")
    for name, run in (("baseline", baseline), ("candidate", candidate)):
        lines.append(f"   {name} {run.fingerprint.config_id}:")
        lines += _summary_lines(run)
    lines += [
        f"   result digests (no timings): baseline {baseline.digest()[:16]}, candidate"
        f" {candidate.digest()[:16]}; repeat run identical: yes",
        f"   {ENTAILMENT_NOTE}; provenance-only answers are counted, not called faithful",
    ]
    return lines, baseline, candidate


# --- 6. gate ---------------------------------------------------------------------------------


def _section_gate(gate: GateResult) -> list[str]:
    lines = ["", f"6. Release gate {gate.gate_version} (thresholds frozen before the holdout run)"]
    for name, status in gate.hard_invariants:
        lines.append(f"   hard invariant {name:34} {status}")
    for t in gate.thresholds:
        b = "n/a" if t.baseline is None else f"{t.baseline:.4f}"
        c = "n/a" if t.candidate is None else f"{t.candidate:.4f}"
        lines.append(f"   {t.metric:20} {t.rule:28} baseline {b} candidate {c} -> {t.status}")
    for change in gate.case_changes:
        lines.append(
            f"   case change {change.case_id} {change.kind}: {change.baseline}"
            f" -> {change.candidate}"
        )
    for warning in gate.warnings:
        lines.append(f"   warning: {warning}")
    for reason in gate.reasons:
        ids = f" {list(reason.case_ids)}" if reason.case_ids else ""
        lines.append(f"   reason: {reason.check} ({reason.run}){ids}: {reason.detail}")
    lines.append(
        f"   RESULT: {gate.status.upper()}"
        + (" (blocked by a baseline hard failure)" if gate.blocked_by_baseline else "")
    )
    return lines


# --- 7. sanitized failure examples -----------------------------------------------------------


def _scripted(reply: dict[str, object]) -> MockScenario:
    step = {
        "kind": "result",
        "content": [{"type": "text", "text": json.dumps(reply)}],
        "stop_reason": "complete",
        "usage": {"input_tokens": None, "output_tokens": None, "source": "mock"},
    }
    return scenario("demo-injected", [step])


def _injected(harness: EvaluationHarness, reply: dict[str, object]) -> EvaluationHarness:
    fixed = _scripted(reply)

    def factory(_: MockScenario) -> Provider:
        return MockProvider(fixed)

    service = harness.service
    bad = GroundedAnswerService(
        retriever=service.retriever,
        scripts=service.scripts,
        reranker=service.reranker,
        provider_factory=factory,
    )
    return EvaluationHarness(
        dataset=harness.dataset,
        service=bad,
        principals=harness.principals,
        gate=harness.gate,
        gate_sha256=harness.gate_sha256,
        digests=harness.digests,
    )


def _section_failures(harness: EvaluationHarness, dev: dict[str, EvaluationRun]) -> list[str]:
    baseline = dev[BASELINE_CONFIG.config_id]
    lines = [
        "",
        "7. Sanitized failure examples (case ID, family and categories only; never a denied"
        " ID, text or count)",
    ]
    shown = [r for r in baseline.rows if r.verdict not in ("correct_answer", "correct_abstention")]
    for row in shown:
        lines.append(
            f"   development baseline {row.case_id} ({row.family}): {row.verdict}, reason"
            f" {row.answer.reason if row.answer else row.error_code}; categories"
            f" {', '.join(row.categories)}"
        )
    lexical = [
        r for r in baseline.rows if r.expected_empty and "retrieval_false_positive" in r.categories
    ]
    lines.append(
        f"   development baseline lexical false matches on expected-empty cases:"
        f" {[r.case_id for r in lexical]} (all abstained; exposures 0)"
    )
    tight = dev["w08-probe-tight-budget"]
    _, reasons, changes = compare_metrics(baseline, tight, harness.gate)
    regressed = [c.case_id for c in changes if c.kind == "answer_regression"]
    check(regressed and any(r.check.endswith("per_case_answers") for r in reasons), "tight")
    lines.append(
        f"   deliberate regression w08-probe-tight-budget: answer regressions {regressed};"
        " retrieval metrics unchanged -> blocked by the per-case answer rule"
    )
    # Injected replies through the same pipeline, on development cases only.
    false_answer = _injected(
        harness,
        {
            "abstained": False,
            "answer": "The limit is 8,000.00.",
            "citations": [
                {
                    "chunk_id": "tenant-a/policy-05/v1/structural-400/0001",
                    "quote": "A teller drawer holds at most 8,000.00 in notes",
                }
            ],
        },
    )
    run, _ = false_answer.run("development", BASELINE_CONFIG)
    hard = {r.check: r.case_ids for r in hard_invariant_failures(run)}
    check("no_false_answer_on_expected_empty" in hard, "an injected false answer is a hard failure")
    lines.append(
        "   injected reply that always answers (citing a real, retrieved, authorized chunk):"
        " hard failure no_false_answer_on_expected_empty on"
        f" {list(hard['no_false_answer_on_expected_empty'])}"
    )
    check(run.summary.forbidden_exposures == 0, "the injected reply exposes nothing")
    wrong_fact = _injected(
        harness,
        {
            "abstained": False,
            "answer": "A dispute must be reported within 60 calendar days.",
            "citations": [
                {
                    "chunk_id": "tenant-a/policy-01/v1/structural-400/0002",
                    "quote": "within 60 calendar days of the statement date",
                }
            ],
        },
    )
    run, _ = wrong_fact.run("development", BASELINE_CONFIG)
    c01 = run.row("w08-c01")
    check(c01.verdict == "unnecessary_abstention" and c01.answer is not None, "stale citation")
    lines.append(
        f"   injected stale version-1 citation for w08-c01: {c01.verdict} (reason"
        f" {c01.answer.reason}); the stale chunk is not in the evidence pack, so it fails closed"
    )
    return lines


# --- 8. smoke --------------------------------------------------------------------------------


def _section_smoke(harness: EvaluationHarness) -> list[str]:
    cases = {c.case_id: c for c in harness.dataset.cases}
    service = harness.service
    lines = ["", "8. End-to-end smoke (no key): one cited answer, one abstention, one denied case"]
    for case_id in ("w08-c25", "w08-c21", "w08-c09"):
        case = cases[case_id]
        scope = SIMULATED_PRINCIPALS[case.server_fixture_id]
        context = RequestContext(principal_id=case.server_fixture_id, scope=scope)
        result = asyncio.run(service.answer(case.query, context, CANDIDATE_CONFIG.pipeline))
        outcome = result.outcome
        if case_id == "w08-c25":
            check(not outcome.abstained and outcome.citations, "the cited answer")
            citation = outcome.citations[0]
            lines += [
                f"   {case_id} ({case.server_fixture_id}) '{case.query}':",
                f"     answer: {outcome.answer}",
                f"     citation {short(citation.chunk_id)} quote '{citation.quote}'",
            ]
        elif case_id == "w08-c21":
            check(outcome.reason == "no_evidence" and outcome.attempts == 0, "no evidence")
            lines.append(
                f"   {case_id} ({case.server_fixture_id}) '{case.query}': abstained, reason"
                f" {outcome.reason}, provider calls {outcome.attempts}"
            )
        else:
            visible = {c.chunk_id for c in visible_chunks(harness.dataset.index, scope)}
            exposed = set(result.retrieval.candidate_chunk_ids) | set(result.context.chunk_ids)
            check(outcome.abstained and exposed <= visible, "the denied case exposes nothing")
            lines.append(
                f"   {case_id} ({case.server_fixture_id}) '{case.query}': abstained, reason"
                f" {outcome.reason}; every candidate and excerpt {chunks(result.context.chunk_ids)}"
                " is inside the principal's scope (checked); out-of-scope chunks are filtered"
                " before scoring"
            )
    return lines


# --- 9. human review -------------------------------------------------------------------------


def _section_human_review(dataset: FrozenDataset) -> list[str]:
    review = load_human_review(dataset.cases)
    disagreements = [
        i.case_id for i in review.items if i.agreement_with_dataset_label == "disagree"
    ]
    samples = [i for i in review.items if i.sample_answer is not None]
    lines = [
        "",
        f"9. Human review {review.rubric_version}: {len(review.items)} cases"
        f" {[i.case_id for i in review.items]}; judge {review.judge}",
        f"   disagreements with the dataset label: {disagreements or 'none'}; uncertainty"
        f" {sorted({i.uncertainty for i in review.items})}",
    ]
    for item in samples:
        sample = item.sample_answer
        assert sample is not None
        lines.append(
            f"   {item.case_id} hand-written sample answer: provenance checks would pass ="
            f" {sample.provenance_checks_would_pass}, human support label {sample.support_label}"
        )
    lines.append(
        "   a small manual review, not a statistical sample; no model judge ran and none is"
        " required"
    )
    return lines


# --- 10. raw output --------------------------------------------------------------------------


def _write_raw(raw_dir: Path, runs: Sequence[EvaluationRun], gate: GateResult) -> list[str]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    names = []
    for run in runs:
        name = f"{run.fingerprint.split}-{run.fingerprint.config_id}.json"
        (raw_dir / name).write_text(run_json(run), encoding="utf-8")
        names.append(name)
    (raw_dir / "holdout-gate.json").write_text(gate_json(gate), encoding="utf-8")
    try:
        shown = raw_dir.relative_to(REPO_ROOT)
    except ValueError:
        shown = Path("<raw output directory>")
    return [
        "",
        f"10. Raw results: {len(names) + 1} JSON files in {shown}/ (ignored by git; IDs, labels"
        " and counts only, no chunk or answer text)",
    ]


def _footer(gate: GateResult) -> list[str]:
    verdict = (
        "the candidate passed the frozen holdout gate"
        if gate.status == "pass"
        else "the candidate FAILED the frozen holdout gate and is not adopted; exit status 3"
    )
    return [
        "",
        f"A live provider was NOT_RUN. A model judge was {JUDGE_STATUS}. Usage: token counts not"
        " available (scripted mock), cost not applicable.",
        f"Demo checks matched: every expected outcome matched; release gate: {verdict}.",
    ]


# --- 11. timings -----------------------------------------------------------------------------


def _section_timings(written: _Written) -> list[str]:
    harness = written.harness
    metadata = run_metadata()
    collected: dict[tuple[str, str], list[RunTimings]] = {}
    for _ in range(TIMING_REPETITIONS):
        for split in ("development", "holdout"):
            for config in (BASELINE_CONFIG, CANDIDATE_CONFIG):
                _, timing = harness.run(split, config)  # type: ignore[arg-type]
                collected.setdefault((split, config.config_id), []).append(timing)
    lines = [
        "",
        f"11. Measured local wall time (time.perf_counter; {TIMING_REPETITIONS} repetitions per"
        " split and configuration after the deterministic runs above; warm process; Python"
        f" {platform.python_version()} on {platform.system()} {platform.machine()})",
        f"   run metadata (not in any digest): started {metadata.started_at_utc} UTC",
        "   Python harness timings on a tiny synthetic corpus: the reranker is simulated and"
        " generation is a scripted mock, so these are not model or production latency.",
    ]
    for (split, config_id), runs in collected.items():
        stages: dict[str, list[float]] = {}
        for timing in runs:
            for stage in timing.stages:
                if stage.median_ms is not None:
                    stages.setdefault(stage.stage, []).append(stage.median_ms)
        detail = ", ".join(
            f"{name} {min(values):.3f}-{max(values):.3f}" for name, values in stages.items()
        )
        lines.append(f"   {split:11} {config_id:31} per-case median ms (range over runs): {detail}")
    timing_file = written.raw_dir / "timings.json"
    timing_file.write_text(
        json.dumps(
            {
                "metadata": metadata.model_dump(mode="json"),
                "runs": {
                    f"{split}/{config_id}": [t.model_dump(mode="json") for t in runs]
                    for (split, config_id), runs in collected.items()
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return lines


if __name__ == "__main__":
    raise SystemExit(main())
