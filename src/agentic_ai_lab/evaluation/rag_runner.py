"""Week 08 D04: the baseline-versus-candidate runner over the released Week 07 pipeline.

The runner extends the Week 07 20-case harness (`rag/hybrid_experiment.py`) instead of
building a parallel framework: every case goes through the same released
`GroundedAnswerService.answer` call with a server-built `RequestContext`, the same
source-level unit (`hybrid.source_ids`), the same forbidden-exposure count (returned, pool,
packed and cited chunks outside the case's scope) and the same repeat check (a second
`select` must reproduce the selected order). What it adds:

- the frozen dataset (`dataset.py`) instead of the 20 W07 cases, with development and
  holdout runs; a holdout run is refused unless the dataset, holdout digest, membership and
  corpus still equal the frozen manifest;
- named configurations (`EvalConfig`) with a SHA-256 each, and a `RunFingerprint` that holds
  every input that must be equal for a fair comparison;
- the Week 08 retrieval and answer metrics with explicit cohorts and denominators;
- per-case log capture: every record logged while a case runs is scanned for identifiers
  outside that case's scope and for hidden statistics (`leak_findings`);
- measured local wall time, kept OUT of the deterministic result digest.

**Errors.** A typed pipeline error (stale index, unavailable retrieval, rerank, context or
provider failure) becomes an explicit `runner_error` row with its code. It is never turned
into an empty retrieval or a correct abstention, and it fails the gate (`complete_results`).

**Usage and cost.** The scripted mock reports no token counts, so usage is `not available`
and cost is `not applicable`. The provider call count is real and is reported.

Rows carry IDs, counts and labels only: no chunk text, no answer text and no quote.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import logging
import platform
import statistics
import time
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from typing import Annotated, Final, Literal

from pydantic import BaseModel, ConfigDict, StringConstraints

from agentic_ai_lab.evaluation.answer_metrics import (
    AnswerAggregate,
    AnswerCheck,
    Count,
    StageEvidence,
    Verdict,
    aggregate_answers,
    check_answer,
    classify,
)
from agentic_ai_lab.evaluation.dataset import (
    CORPUS_ID,
    DatasetError,
    EvaluationCase,
    FrozenDataset,
    Split,
    mentioned_documents,
    split_digest,
    verify_frozen,
)
from agentic_ai_lab.evaluation.release_gate import (
    DEFAULT_GATE_PATH,
    GateConfig,
    gate_config_sha256,
    load_gate_config,
)
from agentic_ai_lab.evaluation.retrieval_metrics import (
    EVALUATION_UNIT,
    METRIC_VERSION,
    Aggregate,
    CaseScore,
    RetrievalAggregate,
    aggregate,
    score_case,
)
from agentic_ai_lab.models.mock_provider import MockProvider, MockScenario
from agentic_ai_lab.models.provider import Provider, ProviderRequest, ProviderResult
from agentic_ai_lab.models.stream import StreamEvent
from agentic_ai_lab.rag.access import AccessScope, visible_chunks
from agentic_ai_lab.rag.answer import (
    AnswerFailure,
    AnswerRun,
    AnswerScripts,
    GroundedAnswerService,
    PipelineConfig,
    StaleEvidenceError,
)
from agentic_ai_lab.rag.context import ContextError
from agentic_ai_lab.rag.embeddings import (
    DEFAULT_VECTORS_PATH,
    REPO_ROOT,
    FixedVectorEmbedder,
    InvalidQueryError,
)
from agentic_ai_lab.rag.hybrid import HybridRetriever, HybridUnavailableError, source_ids
from agentic_ai_lab.rag.identity import RequestContext
from agentic_ai_lab.rag.ingestion import DocumentIndex
from agentic_ai_lab.rag.reranking import (
    DEFAULT_RERANKER_SCORES_PATH,
    FixtureReranker,
    MMRVectorError,
    RerankError,
)
from agentic_ai_lab.rag.retrieval import RetrievalService, RetrievalUnavailableError
from agentic_ai_lab.rag.vector_store import InMemoryVectorStore

_LOG = logging.getLogger(__name__)
_STRICT = ConfigDict(strict=True, extra="forbid", frozen=True)

DEFAULT_EVAL_SCRIPTS_PATH: Final = REPO_ROOT / "fixtures" / "rag" / "eval_answer_scripts_v1.json"
PROVIDER_MODE: Final = "scripted_mock"
JUDGE_STATUS: Final = "NOT_RUN"
"""No model judge exists in this package. Nothing (argument, environment variable or
fallback) can turn one on."""
LOG_SCOPED_FORBIDDEN_WORDS: Final = ("hidden", "denied", "forbidden", "withheld", "total", "corpus")
PIPELINE_ERRORS: Final = (
    StaleEvidenceError,
    AnswerFailure,
    HybridUnavailableError,
    RetrievalUnavailableError,
    RerankError,
    MMRVectorError,
    ContextError,
    InvalidQueryError,
)


class RunnerError(Exception):
    """The run cannot start: a configuration does not match the frozen gate settings."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


# --- configurations --------------------------------------------------------------------------

ConfigRole = Literal["baseline", "candidate"]
TunedOn = Literal["none", "development", "holdout"]


class EvalConfig(BaseModel):
    """One named, hashed configuration. `pipeline` is the released Week 07 config model."""

    model_config = _STRICT

    config_id: Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9-]{2,63}$")]
    role: ConfigRole
    description: Annotated[str, StringConstraints(min_length=1, max_length=500)]
    tuned_on: TunedOn
    changed_parameters: tuple[str, ...]
    pipeline: PipelineConfig

    def sha256(self) -> str:
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def changed_parameters(
    pipeline: PipelineConfig, base: PipelineConfig | None = None
) -> tuple[str, ...]:
    """The PipelineConfig fields that differ from the Week 07 default."""
    reference = (base or PipelineConfig()).model_dump()
    current = pipeline.model_dump()
    return tuple(name for name in current if current[name] != reference[name])


BASELINE_CONFIG: Final = EvalConfig(
    config_id="w07-default-hybrid-rerank",
    role="baseline",
    description=(
        "The released Week 07 default PipelineConfig(): hybrid dense plus BM25, RRF k 60, branch"
        " depth 10, simulated rerank pool 5, top 3, MMR off, 900-character budget, 5 excerpts."
    ),
    tuned_on="none",
    changed_parameters=(),
    pipeline=PipelineConfig(),
)

CANDIDATE_CONFIG: Final = EvalConfig(
    config_id="w08-candidate-hybrid-no-rerank",
    role="candidate",
    description=(
        "Week 07 hybrid retrieval with the simulated rerank step turned off (mode hybrid); every"
        " other setting is the Week 07 default. Chosen on the development split only, after the"
        " simulated reranker fixture gave the new version-2 dispute window chunk its default"
        " score of 0.0 and pushed it out of the top 3 (w08-c01)."
    ),
    tuned_on="development",
    changed_parameters=("mode",),
    pipeline=PipelineConfig(mode="hybrid"),
)

DEVELOPMENT_PROBES: Final[tuple[EvalConfig, ...]] = (
    EvalConfig(
        config_id="w08-probe-rerank-pool10",
        role="candidate",
        description="Development probe: a simulated rerank pool of 10 instead of 5.",
        tuned_on="development",
        changed_parameters=("pool_size",),
        pipeline=PipelineConfig(pool_size=10),
    ),
    EvalConfig(
        config_id="w08-probe-mmr",
        role="candidate",
        description="Development probe: MMR selection (lambda 0.7) after the simulated rerank.",
        tuned_on="development",
        changed_parameters=("use_mmr",),
        pipeline=PipelineConfig(use_mmr=True),
    ),
    EvalConfig(
        config_id="w08-probe-tight-budget",
        role="candidate",
        description=(
            "Deliberate regression for the demo: a 120-character context budget. Retrieval is"
            " unchanged; packed evidence shrinks."
        ),
        tuned_on="development",
        changed_parameters=("character_budget",),
        pipeline=PipelineConfig(character_budget=120),
    ),
    EvalConfig(
        config_id="w08-probe-vector-only",
        role="candidate",
        description="Development probe: the Week 06 dense branch alone (fixed vectors).",
        tuned_on="development",
        changed_parameters=("mode",),
        pipeline=PipelineConfig(mode="vector_only"),
    ),
)


# --- the evaluation service ------------------------------------------------------------------


@dataclass(slots=True)
class GenerationTimer:
    """Wraps the Week 04 mock provider factory and times each `generate` call."""

    samples: list[float] = field(default_factory=list)
    clock: Callable[[], float] = time.perf_counter

    def factory(self, scenario: MockScenario) -> Provider:
        return _TimedProvider(MockProvider(scenario), self)


class _TimedProvider:
    def __init__(self, inner: MockProvider, timer: GenerationTimer) -> None:
        self._inner = inner
        self._timer = timer

    @property
    def kind(self) -> str:
        return self._inner.kind

    @property
    def model(self) -> str:
        return self._inner.model

    async def generate(self, request: ProviderRequest) -> ProviderResult:
        start = self._timer.clock()
        try:
            return await self._inner.generate(request)
        finally:
            self._timer.samples.append((self._timer.clock() - start) * 1000.0)

    def stream(self, request: ProviderRequest) -> AsyncIterator[StreamEvent]:
        return self._inner.stream(request)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True, slots=True)
class FixtureDigests:
    """SHA-256 of the fixtures that define the provider mode and the retrieval stack."""

    answer_scripts: str
    reranker_scores: str
    fixed_vectors: str

    @classmethod
    def default(cls) -> FixtureDigests:
        return cls(
            answer_scripts=file_sha256(DEFAULT_EVAL_SCRIPTS_PATH),
            reranker_scores=file_sha256(DEFAULT_RERANKER_SCORES_PATH),
            fixed_vectors=file_sha256(DEFAULT_VECTORS_PATH),
        )


def build_eval_service(
    index: DocumentIndex,
    *,
    scripts_path: Path = DEFAULT_EVAL_SCRIPTS_PATH,
    timer: GenerationTimer | None = None,
) -> GroundedAnswerService:
    """The released Week 07 stack over the evaluation corpus: Week 06 fixed vectors and the
    exact in-memory store, BM25, the simulated reranker and the Week 04 scripted mock."""
    embedder = FixedVectorEmbedder.from_fixture()
    dense = RetrievalService(index, InMemoryVectorStore(embedder.spec), embedder)
    dense.sync()
    return GroundedAnswerService(
        retriever=HybridRetriever(dense),
        scripts=AnswerScripts.from_fixture(scripts_path),
        reranker=FixtureReranker.from_fixture(),
        provider_factory=(timer or GenerationTimer()).factory,
    )


def principal_directory_sha256(principals: Mapping[str, AccessScope]) -> str:
    payload = json.dumps(
        {key: principals[key].model_dump(mode="json") for key in sorted(principals)},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# --- run records -----------------------------------------------------------------------------


class RunFingerprint(BaseModel):
    """Everything that must be equal between baseline and candidate, plus the config."""

    model_config = _STRICT

    dataset_version: str
    dataset_sha256: str
    split: Split
    split_sha256: str
    case_ids: tuple[str, ...]
    corpus_id: str
    corpus_fingerprint: str
    principal_keys: tuple[str, ...]
    principal_directory_sha256: str
    identity_mode: Literal["local_simulation"]
    retrieval_k: int
    evaluation_unit: str
    metric_version: str
    gate_version: str
    gate_sha256: str
    provider_mode: str
    provider_model: str
    answer_scripts_sha256: str
    reranker: str
    reranker_mode: str
    reranker_scores_sha256: str
    embedding_spec: str
    fixed_vectors_sha256: str
    judge: Literal["not_used"]
    config_id: str
    config_role: ConfigRole
    config_sha256: str
    tuned_on: TunedOn
    changed_parameters: tuple[str, ...]


class RetrievalRow(BaseModel):
    model_config = _STRICT

    applicable: bool
    returned_sources: tuple[str, ...]
    hits: int | None
    expected: int
    recall: tuple[int, int] | None
    precision: tuple[int, int] | None
    first_rank: int | None
    reciprocal_rank: str | None
    hit: bool | None
    ndcg: float | None
    false_positive_sources: tuple[str, ...]


class CaseRow(BaseModel):
    """One case, safe to persist: IDs the case's own principal may see, labels and counts."""

    model_config = _STRICT

    case_id: str
    split: Split
    family: str
    scenario: str
    principal: str
    expected_access: str
    expected_outcome: Literal["answer", "abstain"]
    expected_empty: bool
    expected_sources: tuple[str, ...]
    selected_chunk_ids: tuple[str, ...]
    packed_chunk_ids: tuple[str, ...]
    retrieval: RetrievalRow | None
    answer: AnswerCheck | None
    verdict: Verdict
    categories: tuple[str, ...]
    forbidden_exposures: int
    leak_findings: int
    access_outcome: Literal["no_exposure", "exposure"]
    provider_calls: int
    error_code: str | None

    def retrieval_key(self) -> tuple[float, float, float, float] | None:
        r = self.retrieval
        if r is None or not r.applicable or r.recall is None or r.precision is None:
            return None
        recall = r.recall[0] / r.recall[1]
        precision = r.precision[0] / r.precision[1] if r.precision[1] else 0.0
        rr = float(Fraction(r.reciprocal_rank)) if r.reciprocal_rank else 0.0
        return (recall, precision, rr, r.ndcg or 0.0)

    def retrieval_text(self) -> str:
        r = self.retrieval
        if r is None or r.recall is None or r.precision is None:
            return "not applicable"
        return (
            f"recall {r.recall[0]}/{r.recall[1]}, precision {r.precision[0]}/{r.precision[1]},"
            f" rr {r.reciprocal_rank}, ndcg {r.ndcg:.4f}"
        )


class MetricRecord(BaseModel):
    """A serialized aggregate: exact numerator as text, the denominator and the value."""

    model_config = _STRICT

    name: str
    numerator: str
    denominator: int
    value: float | None
    form: str
    reason: str | None


def _record(item: Aggregate) -> MetricRecord:
    numerator = item.numerator
    text = str(numerator) if isinstance(numerator, Fraction) else f"{numerator:.12f}"
    return MetricRecord(
        name=item.name,
        numerator=text,
        denominator=item.denominator,
        value=item.as_float(),
        form=item.form,
        reason=item.reason,
    )


class CountRecord(BaseModel):
    model_config = _STRICT

    numerator: int
    denominator: int


class AnswerSummary(BaseModel):
    model_config = _STRICT

    answer_cohort: int
    correct_answers: int
    wrong_answers: int
    unnecessary_abstentions: int
    expected_empty_cohort: int
    correct_abstentions_expected_empty: int
    false_answers_expected_empty: int
    abstain_with_evidence_cohort: int
    correct_abstentions_with_evidence: int
    false_answers_with_evidence: int
    abstain_cohort: int
    correct_abstentions: int
    false_answers: int
    citation_validity: CountRecord
    citation_coverage: CountRecord
    expected_source_citations: CountRecord
    exact_facts: CountRecord
    exact_fact_failures: int
    invalid_output_replies: int
    provenance_only_answers: int
    runner_errors: int


def _answer_summary(agg: AnswerAggregate) -> AnswerSummary:
    def rec(count: Count) -> CountRecord:
        return CountRecord(numerator=count.numerator, denominator=count.denominator)

    return AnswerSummary(
        answer_cohort=agg.answer_cohort,
        correct_answers=agg.correct_answers.numerator,
        wrong_answers=agg.wrong_answers,
        unnecessary_abstentions=agg.unnecessary_abstentions,
        expected_empty_cohort=agg.expected_empty_cohort,
        correct_abstentions_expected_empty=agg.correct_abstentions_expected_empty.numerator,
        false_answers_expected_empty=agg.false_answers_expected_empty,
        abstain_with_evidence_cohort=agg.abstain_with_evidence_cohort,
        correct_abstentions_with_evidence=agg.correct_abstentions_with_evidence.numerator,
        false_answers_with_evidence=agg.false_answers_with_evidence,
        abstain_cohort=agg.correct_abstentions.denominator,
        correct_abstentions=agg.correct_abstentions.numerator,
        false_answers=agg.false_answers,
        citation_validity=rec(agg.citation_validity),
        citation_coverage=rec(agg.citation_coverage),
        expected_source_citations=rec(agg.expected_source_citations),
        exact_facts=rec(agg.exact_facts),
        exact_fact_failures=agg.exact_fact_failures,
        invalid_output_replies=agg.invalid_output_citations,
        provenance_only_answers=agg.provenance_only_answers,
        runner_errors=agg.runner_errors,
    )


class RetrievalSummary(BaseModel):
    model_config = _STRICT

    k: int
    unit: str
    cohort: int
    excluded_empty_expected: int
    zero_result_cases: int
    ndcg_excluded_no_positive: int
    recall_at_k: MetricRecord
    precision_at_k: MetricRecord
    mrr: MetricRecord
    hit_rate_at_k: MetricRecord
    ndcg_at_k: MetricRecord
    macro_recall: MetricRecord
    pooled_precision: MetricRecord
    expected_empty_with_results: int
    """Expected-empty cases where retrieval still returned evidence (for example a BM25
    lexical false match). Reported here because they are outside the retrieval cohort."""


def _retrieval_summary(
    agg: RetrievalAggregate, k: int, empty_with_results: int
) -> RetrievalSummary:
    return RetrievalSummary(
        k=k,
        unit=EVALUATION_UNIT,
        cohort=agg.cohort,
        excluded_empty_expected=agg.excluded_empty_expected,
        zero_result_cases=agg.zero_result_cases,
        ndcg_excluded_no_positive=agg.ndcg_excluded_no_positive,
        recall_at_k=_record(agg.recall),
        precision_at_k=_record(agg.precision),
        mrr=_record(agg.mrr),
        hit_rate_at_k=_record(agg.hit_rate),
        ndcg_at_k=_record(agg.ndcg),
        macro_recall=_record(agg.macro_recall),
        pooled_precision=_record(agg.pooled_precision),
        expected_empty_with_results=empty_with_results,
    )


class UsageSummary(BaseModel):
    model_config = _STRICT

    provider_calls: int
    usage_source: str
    token_counts: Literal["not available"] = "not available"
    cost: Literal["not applicable"] = "not applicable"


class RunSummary(BaseModel):
    model_config = _STRICT

    cases: int
    complete: bool
    runner_errors: int
    forbidden_exposures: int
    leak_findings: int
    retrieval: RetrievalSummary
    answers: AnswerSummary
    usage: UsageSummary
    entailment: Literal[
        "citation, quote, digit and freshness checks prove provenance, not semantic entailment"
    ] = "citation, quote, digit and freshness checks prove provenance, not semantic entailment"
    generation: Literal["scripted_mock"] = "scripted_mock"
    judge: Literal["NOT_RUN"] = "NOT_RUN"

    def retrieval_value(self, metric: str) -> float | None:
        return getattr(self.retrieval, metric).value


class EvaluationRun(BaseModel):
    """One deterministic run. `digest()` covers everything here; timings live elsewhere."""

    model_config = _STRICT

    fingerprint: RunFingerprint
    rows: tuple[CaseRow, ...]
    summary: RunSummary

    def digest(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode("utf-8")).hexdigest()

    def row(self, case_id: str) -> CaseRow:
        return next(row for row in self.rows if row.case_id == case_id)


class StageTiming(BaseModel):
    model_config = _STRICT

    stage: str
    calls: int
    median_ms: float | None
    min_ms: float | None
    max_ms: float | None


class RunTimings(BaseModel):
    """Measured local wall time (`time.perf_counter`), never part of a digest."""

    model_config = _STRICT

    timer: Literal["time.perf_counter"] = "time.perf_counter"
    stages: tuple[StageTiming, ...]


class RunMetadata(BaseModel):
    """Non-deterministic facts about the run, kept outside the result digest."""

    model_config = _STRICT

    started_at_utc: str
    python: str
    platform: str
    uv: Literal["not recorded by the runner"] = "not recorded by the runner"


def run_metadata() -> RunMetadata:
    return RunMetadata(
        started_at_utc=datetime.now(UTC).isoformat(timespec="seconds"),
        python=platform.python_version(),
        platform=f"{platform.system()} {platform.machine()}",
    )


# --- log capture -----------------------------------------------------------------------------


class _Capture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


@contextmanager
def capture_logs() -> Iterator[_Capture]:
    """Collect every `agentic_ai_lab` record (propagation is left unchanged)."""
    handler = _Capture()
    logger = logging.getLogger("agentic_ai_lab")
    saved = logger.level
    logger.addHandler(handler)
    if logger.getEffectiveLevel() > logging.INFO:
        logger.setLevel(logging.INFO)
    try:
        yield handler
    finally:
        logger.removeHandler(handler)
        logger.setLevel(saved)


def leak_findings(messages: Sequence[str], allowed_documents: set[str]) -> int:
    """Records that name a document outside the scope, or principal-scoped records that
    mention hidden statistics. Returns a count only."""
    findings = 0
    for message in messages:
        if mentioned_documents(message) - allowed_documents:
            findings += 1
        elif "principal=" in message and any(
            word in message.lower() for word in LOG_SCOPED_FORBIDDEN_WORDS
        ):
            findings += 1
    return findings


# --- the harness -----------------------------------------------------------------------------


@dataclass(slots=True)
class EvaluationHarness:
    """Runs named configurations on the frozen dataset with one service and one directory."""

    dataset: FrozenDataset
    service: GroundedAnswerService
    principals: Mapping[str, AccessScope]
    gate: GateConfig
    gate_sha256: str
    digests: FixtureDigests
    timer: GenerationTimer = field(default_factory=GenerationTimer)
    clock: Callable[[], float] = time.perf_counter

    def fingerprint(self, split: Split, config: EvalConfig) -> RunFingerprint:
        cases = self.dataset.split(split)
        reranker = self.service.reranker
        return RunFingerprint(
            dataset_version=self.dataset.manifest.dataset_version,
            dataset_sha256=self.dataset.dataset_sha256,
            split=split,
            split_sha256=split_digest(self.dataset.cases, split),
            case_ids=tuple(case.case_id for case in cases),
            corpus_id=CORPUS_ID,
            corpus_fingerprint=self.service.retriever.index.snapshot().fingerprint(),
            principal_keys=tuple(sorted({case.server_fixture_id for case in cases})),
            principal_directory_sha256=principal_directory_sha256(self.principals),
            identity_mode="local_simulation",
            retrieval_k=config.pipeline.top_k,
            evaluation_unit=EVALUATION_UNIT,
            metric_version=METRIC_VERSION,
            gate_version=self.gate.gate_version,
            gate_sha256=self.gate_sha256,
            provider_mode=PROVIDER_MODE,
            provider_model=MockProvider(self.service.scripts.default).model,
            answer_scripts_sha256=self.digests.answer_scripts,
            reranker=reranker.name if reranker is not None else "none",
            reranker_mode=reranker.mode if reranker is not None else "none",
            reranker_scores_sha256=self.digests.reranker_scores,
            embedding_spec=self.service.retriever.dense.embedder.spec.identity,
            fixed_vectors_sha256=self.digests.fixed_vectors,
            judge="not_used",
            config_id=config.config_id,
            config_role=config.role,
            config_sha256=config.sha256(),
            tuned_on=config.tuned_on,
            changed_parameters=config.changed_parameters,
        )

    def _preflight(self, split: Split, config: EvalConfig) -> None:
        if split not in ("development", "holdout"):
            raise DatasetError("invalid_split", "split must be development or holdout")
        if config.pipeline.top_k != self.gate.k:
            raise RunnerError("k_mismatch", "the configuration top_k differs from the gate k")
        if config.changed_parameters != changed_parameters(config.pipeline):
            raise RunnerError("undeclared_change", "every changed parameter must be declared")
        # Holdout integrity is re-checked right before ANY run, not only at load time.
        verify_frozen(
            self.dataset.cases,
            self.dataset.manifest,
            dataset_digest=self.dataset.dataset_sha256,
            fingerprint=self.service.retriever.index.snapshot().fingerprint(),
        )

    def run(self, split: Split, config: EvalConfig) -> tuple[EvaluationRun, RunTimings]:
        """Run every case of `split` once. Raises `DatasetError` or `RunnerError` before
        any case runs; typed pipeline errors become explicit runner-error rows."""
        self._preflight(split, config)
        cases = self.dataset.split(split)
        fingerprint = self.fingerprint(split, config)
        samples: dict[str, list[float]] = {
            "retrieval_select": [],
            "answer_pipeline_total": [],
            "evaluation_scoring": [],
        }
        self.timer.samples.clear()
        results = [self._case(case, config.pipeline, samples) for case in cases]
        rows = [row for row, _ in results]
        scores = [score for _, score in results if score is not None]
        k = config.pipeline.top_k
        answers = {row.case_id: row.answer for row in rows}
        empty_with_results = sum(
            1
            for row in rows
            if row.expected_empty and row.retrieval and row.retrieval.returned_sources
        )
        summary = RunSummary(
            cases=len(rows),
            complete=len(rows) == len(cases) and all(r.error_code is None for r in rows),
            runner_errors=sum(1 for r in rows if r.error_code is not None),
            forbidden_exposures=sum(r.forbidden_exposures for r in rows),
            leak_findings=sum(r.leak_findings for r in rows),
            retrieval=_retrieval_summary(aggregate(scores), k, empty_with_results),
            answers=_answer_summary(aggregate_answers(cases, answers)),
            usage=UsageSummary(
                provider_calls=sum(r.provider_calls for r in rows),
                usage_source=_usage_source(rows),
            ),
        )
        samples["mock_generation"] = list(self.timer.samples)
        timings = RunTimings(
            stages=tuple(_timing(name, values) for name, values in samples.items())
        )
        run = EvaluationRun(fingerprint=fingerprint, rows=tuple(rows), summary=summary)
        return run, timings

    def _case(
        self, case: EvaluationCase, pipeline: PipelineConfig, samples: dict[str, list[float]]
    ) -> tuple[CaseRow, CaseScore | None]:
        scope = self.principals[case.server_fixture_id]
        context = RequestContext(principal_id=case.server_fixture_id, scope=scope)
        index = self.service.retriever.index
        allowed = {chunk.chunk_id for chunk in visible_chunks(index, scope)}
        allowed_documents = {chunk_id.rsplit("/", 3)[0] for chunk_id in allowed}
        error: str | None = None
        run: AnswerRun | None = None
        with capture_logs() as logs:
            start = self.clock()
            try:
                run = asyncio.run(self.service.answer(case.query, context, pipeline))
            except PIPELINE_ERRORS as err:
                error = _error_code(err)
            samples["answer_pipeline_total"].append((self.clock() - start) * 1000.0)
            if run is not None:
                start = self.clock()
                try:
                    _, again = self.service.select(case.query, scope, pipeline)
                except PIPELINE_ERRORS as err:
                    error = _error_code(err)
                    again = None
                samples["retrieval_select"].append((self.clock() - start) * 1000.0)
                if (
                    again is not None
                    and again.selected_chunk_ids != run.retrieval.selected_chunk_ids
                ):
                    error = "nondeterministic_retrieval"
            _LOG.info(
                "evaluation principal=%s case=%s outcome=%s",
                scope.principal_id,
                case.case_id,
                "error" if error else "ran",
            )
        start = self.clock()
        result = self._row(
            case, scope, allowed, allowed_documents, run, error, logs.messages, pipeline
        )
        samples["evaluation_scoring"].append((self.clock() - start) * 1000.0)
        return result

    def _row(
        self,
        case: EvaluationCase,
        scope: AccessScope,
        allowed: set[str],
        allowed_documents: set[str],
        run: AnswerRun | None,
        error: str | None,
        messages: Sequence[str],
        pipeline: PipelineConfig,
    ) -> tuple[CaseRow, CaseScore | None]:
        index = self.service.retriever.index
        selected: tuple[str, ...] = ()
        packed: tuple[str, ...] = ()
        exposed: set[str] = set()
        answer: AnswerCheck | None = None
        retrieval: RetrievalRow | None = None
        score: CaseScore | None = None
        provider_calls = 0
        if run is not None and error is None:
            selected = run.retrieval.selected_chunk_ids
            packed = run.context.chunk_ids
            exposed = (
                set(run.retrieval.candidate_chunk_ids)
                | set(selected)
                | set(packed)
                | {c.chunk_id for c in run.outcome.citations}
                | set(run.outcome.evidence_chunk_ids)
            )
            provider_calls = run.outcome.usage.provider_calls
        forbidden = sum(1 for chunk_id in exposed if chunk_id not in allowed)
        if run is not None and error is None and not forbidden:
            chunks = {chunk.chunk_id: chunk for chunk in visible_chunks(index, scope)}
            ranked = source_ids([_SourceRef(chunks[i].locator.source_uri) for i in selected])
            score = score_case(case.grades, ranked, pipeline.top_k)
            retrieval = _retrieval_row(score)
            answer = check_answer(case, run.outcome, run.context, index, scope)
        packed_sources = tuple(dict.fromkeys(i.rsplit("/", 2)[0] for i in packed))
        stage = StageEvidence(
            expected_empty=case.expected_empty,
            retrieval_hits=retrieval.hits if retrieval else None,
            retrieval_expected=len(case.expected_sources),
            first_rank=retrieval.first_rank if retrieval else None,
            returned_sources=retrieval.returned_sources if retrieval else (),
            false_positive_sources=retrieval.false_positive_sources if retrieval else (),
            packed_sources=tuple(_source_uri(i) for i in packed_sources),
            forbidden_exposures=forbidden,
            leak_findings=0,
            error_code=error,
        )
        draft = CaseRow(
            case_id=case.case_id,
            split=case.split,
            family=case.family,
            scenario=case.scenario,
            principal=case.server_fixture_id,
            expected_access=case.expected_access,
            expected_outcome=case.expected_outcome,
            expected_empty=case.expected_empty,
            expected_sources=case.expected_source_ids,
            selected_chunk_ids=selected if not forbidden else (),
            packed_chunk_ids=packed if not forbidden else (),
            retrieval=retrieval,
            answer=answer,
            verdict=(
                "access_violation"
                if forbidden
                else answer.verdict
                if answer is not None
                else "runner_error"
            ),
            categories=(),
            forbidden_exposures=forbidden,
            leak_findings=0,
            access_outcome="exposure" if forbidden else "no_exposure",
            provider_calls=provider_calls,
            error_code=error,
        )
        # A row must not name anything outside the case's own scope; logs neither.
        leaks = leak_findings(messages, allowed_documents)
        if mentioned_documents(draft.model_dump_json()) - allowed_documents:
            leaks += 1
        stage = dataclasses.replace(stage, leak_findings=leaks)
        categories = classify(case, stage, answer)
        if forbidden:
            categories = tuple(dict.fromkeys(("authorization_access", *categories)))
        row = draft.model_copy(update={"categories": categories, "leak_findings": leaks})
        return row, score


def _source_uri(document_version: str) -> str:
    """`tenant-a/policy-01/v2` -> `synthetic://tenant-a/policy-01/v2`."""
    return f"synthetic://{document_version}"


@dataclass(frozen=True, slots=True)
class _SourceRef:
    """The one field `hybrid.source_ids` reads, so the Week 07 dedupe rule is reused."""

    source_id: str


def _retrieval_row(score: CaseScore) -> RetrievalRow:
    return RetrievalRow(
        applicable=score.applicable,
        returned_sources=score.returned,
        hits=score.hits,
        expected=score.expected_count,
        recall=(int(score.recall.numerator), score.recall.denominator) if score.recall else None,
        precision=(
            (int(score.precision.numerator), score.precision.denominator)
            if score.precision
            else None
        ),
        first_rank=score.first_rank,
        reciprocal_rank=str(score.reciprocal_rank) if score.reciprocal_rank is not None else None,
        hit=score.hit,
        ndcg=score.ndcg,
        false_positive_sources=score.false_positive_ids,
    )


def _usage_source(rows: Sequence[CaseRow]) -> str:
    return "mock" if any(r.provider_calls for r in rows) else "none"


def _error_code(err: Exception) -> str:
    if isinstance(err, StaleEvidenceError):
        return "stale_index"
    if isinstance(err, AnswerFailure):
        return f"provider_{err.code}"
    if isinstance(err, HybridUnavailableError):
        return f"retrieval_{err.reason}"
    if isinstance(err, RetrievalUnavailableError):
        return f"retrieval_{err.reason}"
    if isinstance(err, RerankError):
        return f"rerank_{err.reason}"
    if isinstance(err, ContextError):
        return f"context_{err.reason}"
    if isinstance(err, MMRVectorError):
        return "mmr_vector_unavailable"
    return "invalid_query"


def _timing(stage: str, values: Sequence[float]) -> StageTiming:
    if not values:
        return StageTiming(stage=stage, calls=0, median_ms=None, min_ms=None, max_ms=None)
    return StageTiming(
        stage=stage,
        calls=len(values),
        median_ms=statistics.median(values),
        min_ms=min(values),
        max_ms=max(values),
    )


def build_harness(
    principals: Mapping[str, AccessScope],
    dataset: FrozenDataset,
    *,
    gate_path: Path = DEFAULT_GATE_PATH,
) -> EvaluationHarness:
    """The default offline harness over the frozen dataset and its corpus."""
    timer = GenerationTimer()
    return EvaluationHarness(
        dataset=dataset,
        service=build_eval_service(dataset.index, timer=timer),
        principals=principals,
        gate=load_gate_config(gate_path),
        gate_sha256=gate_config_sha256(gate_path),
        digests=FixtureDigests.default(),
        timer=timer,
    )


def run_json(run: EvaluationRun) -> str:
    """Pretty JSON of a run (the same safe content as the digest)."""
    return json.dumps(run.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n"
