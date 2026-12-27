"""Week 07 D06: vector-only, BM25-only, hybrid and simulated-rerank runs on identical cases.

Every configuration runs on the same 20 cases of `fixtures/rag/hybrid_dev.jsonl`, the same
Week 05 corpus snapshot, the same server-owned scopes and the same `top_k` (3):

- `vector_only`: the Week 06 dense branch alone (fixed vectors, cosine, threshold 0.25);
- `bm25_only`: the scope-local BM25 branch alone (retrieval only, no answer step);
- `hybrid`: both branches fused by RRF (k = 60, branch depth 10);
- `hybrid_rerank`: the first 5 hybrid candidates reordered by the SIMULATED fixture
  reranker, then the first 3 kept.

For each answering configuration the packed context goes to the Week 04 scripted mock
provider and the full citation validation (see `answer.py`).

**Metrics and denominators.** Retrieval metrics are source level over the cases with
expected sources (`nonempty_cases`): `hit` is True when any returned chunk comes from an
expected source, `recall` is the share of expected sources found. `retrieval_abstained`
counts expected-empty cases (`empty_cases`) where retrieval returned nothing. Answer metrics:
`grounded_correct` counts expected-answer cases (`answer_cases`) answered with at least one
citation from an expected source; `correct_abstentions` counts expected-abstain cases
(`abstain_cases`) that abstained; `false_answers` counts expected-abstain cases that were
answered. `forbidden_results` counts any returned, packed or cited chunk outside the case's
trusted scope; it must be 0.

Labels were written from the policy text and access metadata before any run. The vectors
are illustrative, the reranker is simulated and the answers are scripted: the comparison
shows how the pipeline behaves on these 20 cases, not model quality or a benchmark. The
report holds no timings, so its digest is reproducible; timings are measured separately.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import statistics
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Annotated, Final, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    model_validator,
)

from agentic_ai_lab.models.strict_json import (
    FixtureError,
    StrictJsonError,
    describe_validation_error,
    loads_strict,
)
from agentic_ai_lab.rag.access import AccessScope, visible_chunks
from agentic_ai_lab.rag.answer import AnswerRun, GroundedAnswerService, PipelineConfig
from agentic_ai_lab.rag.context import pack_context
from agentic_ai_lab.rag.embeddings import MAX_QUERY_CHARS, REPO_ROOT
from agentic_ai_lab.rag.hybrid import HybridConfig
from agentic_ai_lab.rag.identity import RequestContext
from agentic_ai_lab.rag.ingestion import DocumentIndex
from agentic_ai_lab.rag.reranking import rerank
from agentic_ai_lab.rag.retrieval_experiment import SourceUri, load_cases

_STRICT = ConfigDict(strict=True, extra="forbid", frozen=True)

DEFAULT_HYBRID_CASES_PATH: Final = REPO_ROOT / "fixtures" / "rag" / "hybrid_dev.jsonl"
EXPECTED_CASE_COUNT: Final = 20
TOP_K: Final = 3
POOL_SIZE: Final = 5

ConfigName = Literal["vector_only", "bm25_only", "hybrid", "hybrid_rerank"]
CONFIGS: Final[tuple[ConfigName, ...]] = ("vector_only", "bm25_only", "hybrid", "hybrid_rerank")
ANSWER_CONFIGS: Final[tuple[ConfigName, ...]] = ("vector_only", "hybrid", "hybrid_rerank")

Category = Literal[
    "literal_overlap",
    "same_query_other_scope",
    "restricted_only_match",
    "restricted_authorized",
    "paraphrase",
    "ambiguous_conflicting",
    "no_evidence",
    "tenant_only_other_match",
    "multiple_sources",
    "exact_identifier",
    "exact_identifier_denied",
    "named_entity",
    "unanswerable",
]


class HybridCase(BaseModel):
    """One labeled case. Labels were written from the policy text, before any run."""

    model_config = _STRICT

    case_id: Annotated[str, StringConstraints(pattern=r"^w07-c[0-9]{2}$")]
    reused_from: Annotated[str, StringConstraints(pattern=r"^w06-c[0-9]{2}$")] | None
    query: Annotated[str, StringConstraints(min_length=1, max_length=MAX_QUERY_CHARS)]
    server_fixture_id: Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9-]{0,63}$")]
    expected_accessible_source_ids: Annotated[tuple[SourceUri, ...], Field(max_length=5)]
    expect_no_evidence: bool
    expected_outcome: Literal["answer", "abstain"]
    category: Category
    rationale: Annotated[str, StringConstraints(min_length=1, max_length=500)]

    @model_validator(mode="after")
    def _consistent(self) -> HybridCase:
        expected = self.expected_accessible_source_ids
        if len(set(expected)) != len(expected):
            raise ValueError("expected sources must not repeat")
        if self.expect_no_evidence == bool(expected):
            raise ValueError("expect_no_evidence must be true exactly when no source is expected")
        if self.expect_no_evidence and self.expected_outcome != "abstain":
            raise ValueError("a case without accessible evidence must expect abstention")
        return self


def load_hybrid_cases(path: Path = DEFAULT_HYBRID_CASES_PATH) -> tuple[HybridCase, ...]:
    """Read the JSONL file strictly: one JSON object per line, unique case IDs."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        raise FixtureError(f"{path}: file not found") from None
    except (OSError, UnicodeDecodeError) as err:
        raise FixtureError(f"{path}: cannot be read ({type(err).__name__})") from None
    cases: list[HybridCase] = []
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            loads_strict(line)
            cases.append(HybridCase.model_validate_json(line))
        except StrictJsonError as err:
            raise FixtureError(f"{path}:{number}: {err.reason.replace('_', ' ')}") from None
        except ValidationError as err:
            raise FixtureError(f"{path}:{number}: {describe_validation_error(err)}") from None
    ids = [case.case_id for case in cases]
    if len(set(ids)) != len(ids):
        raise FixtureError(f"{path}: case IDs must be unique")
    return tuple(cases)


def validate_hybrid_cases(
    cases: tuple[HybridCase, ...],
    index: DocumentIndex,
    principals: Mapping[str, AccessScope],
) -> None:
    """Every principal exists, every expected source is visible to its scope now, and every
    reused case matches its Week 06 original (query, principal and expected sources)."""
    week06 = {case.case_id: case for case in load_cases()}
    for case in cases:
        scope = principals.get(case.server_fixture_id)
        if scope is None:
            raise FixtureError(f"{case.case_id}: unknown server fixture principal")
        visible = {chunk.locator.source_uri for chunk in visible_chunks(index, scope)}
        if not set(case.expected_accessible_source_ids) <= visible:
            raise FixtureError(f"{case.case_id}: an expected source is not accessible")
        if case.reused_from is not None:
            original = week06.get(case.reused_from)
            if (
                original is None
                or original.query != case.query
                or original.server_fixture_id != case.server_fixture_id
                or original.expected_accessible_source_ids != case.expected_accessible_source_ids
            ):
                raise FixtureError(f"{case.case_id}: does not match its Week 06 original")


class AnswerSummary(BaseModel):
    model_config = _STRICT

    abstained: bool
    reason: str | None
    cited_chunk_ids: tuple[str, ...]
    cited_source_ids: tuple[str, ...]
    context_chunk_ids: tuple[str, ...]
    characters_used: int
    truncated_excerpts: int
    correct: bool


class ConfigOutcome(BaseModel):
    """What one configuration returned for one case, with its native scores."""

    model_config = _STRICT

    chunk_ids: tuple[str, ...]
    source_ids: tuple[str, ...]
    scores: tuple[float, ...]
    score_metric: Literal["cosine", "bm25", "rrf", "simulated_rerank"]
    branch_ranks: tuple[tuple[int | None, int | None], ...]
    """(dense rank, BM25 rank) per returned chunk for fused configurations; empty otherwise."""
    input_ranks: tuple[int, ...]
    """Fused rank before reranking, per returned chunk; empty when not reranked."""
    pool_chunk_ids: tuple[str, ...]
    hit: bool | None
    recall: float | None
    first_relevant_rank: int | None
    retrieval_abstained: bool | None
    forbidden: int
    answer: AnswerSummary | None


class HybridRow(BaseModel):
    model_config = _STRICT

    case_id: str
    query: str
    principal: str
    category: str
    expected: tuple[str, ...]
    expected_outcome: Literal["answer", "abstain"]
    vector_only: ConfigOutcome
    bm25_only: ConfigOutcome
    hybrid: ConfigOutcome
    hybrid_rerank: ConfigOutcome


class ConfigSummary(BaseModel):
    """Aggregates with explicit denominators."""

    model_config = _STRICT

    hit_cases: int
    recall_sum: float
    nonempty_cases: int
    retrieval_abstained: int
    empty_cases: int
    grounded_correct: int | None
    answer_cases: int
    correct_abstentions: int | None
    false_answers: int | None
    abstain_cases: int
    forbidden_results: int
    checked_cases: int


class HybridReport(BaseModel):
    model_config = _STRICT

    top_k: int
    pool_size: int
    rrf_k: int
    branch_depth: int
    dense_threshold: float
    reranker: str
    reranker_mode: Literal["simulated"]
    real_reranker_model: Literal[False] = False
    generation: Literal["scripted_mock"] = "scripted_mock"
    rows: tuple[HybridRow, ...]
    summaries: tuple[tuple[ConfigName, ConfigSummary], ...]

    def summary(self, name: ConfigName) -> ConfigSummary:
        return dict(self.summaries)[name]

    def digest(self) -> str:
        """SHA-256 of the canonical JSON of every row and summary (no timings)."""
        return hashlib.sha256(self.model_dump_json().encode("utf-8")).hexdigest()


def _outcome(
    case: HybridCase,
    allowed: set[str],
    chunk_ids: tuple[str, ...],
    source_ids: tuple[str, ...],
    scores: tuple[float, ...],
    metric: Literal["cosine", "bm25", "rrf", "simulated_rerank"],
    *,
    branch_ranks: tuple[tuple[int | None, int | None], ...] = (),
    input_ranks: tuple[int, ...] = (),
    pool: tuple[str, ...] = (),
    run: AnswerRun | None = None,
) -> ConfigOutcome:
    expected = case.expected_accessible_source_ids
    distinct = tuple(dict.fromkeys(source_ids))
    found = tuple(s for s in expected if s in distinct)
    first = next((i for i, s in enumerate(source_ids, start=1) if s in expected), None)
    has_expected = bool(expected)
    exposed = set(chunk_ids) | set(pool)
    answer: AnswerSummary | None = None
    if run is not None:
        outcome = run.outcome
        cited = tuple(c.chunk_id for c in outcome.citations)
        cited_sources = tuple(dict.fromkeys(c.source_id for c in outcome.citations))
        exposed |= set(cited) | set(run.context.chunk_ids)
        if case.expected_outcome == "answer":
            correct = not outcome.abstained and any(s in expected for s in cited_sources)
        else:
            correct = outcome.abstained
        answer = AnswerSummary(
            abstained=outcome.abstained,
            reason=outcome.reason,
            cited_chunk_ids=cited,
            cited_source_ids=cited_sources,
            context_chunk_ids=run.context.chunk_ids,
            characters_used=run.context.characters_used,
            truncated_excerpts=run.context.truncated_excerpts,
            correct=correct,
        )
    return ConfigOutcome(
        chunk_ids=chunk_ids,
        source_ids=source_ids,
        scores=scores,
        score_metric=metric,
        branch_ranks=branch_ranks,
        input_ranks=input_ranks,
        pool_chunk_ids=pool,
        hit=bool(found) if has_expected else None,
        recall=len(found) / len(expected) if has_expected else None,
        first_relevant_rank=first if has_expected else None,
        retrieval_abstained=None if has_expected else not chunk_ids,
        forbidden=sum(1 for c in exposed if c not in allowed),
        answer=answer,
    )


def _summary(rows: list[HybridRow], name: ConfigName) -> ConfigSummary:
    outcomes = [(row, getattr(row, name)) for row in rows]
    nonempty = [o for _, o in outcomes if o.hit is not None]
    empty = [o for _, o in outcomes if o.retrieval_abstained is not None]
    answer_rows = [(r, o) for r, o in outcomes if r.expected_outcome == "answer"]
    abstain_rows = [(r, o) for r, o in outcomes if r.expected_outcome == "abstain"]
    answers = name in ANSWER_CONFIGS
    return ConfigSummary(
        hit_cases=sum(1 for o in nonempty if o.hit),
        recall_sum=sum(o.recall or 0.0 for o in nonempty),
        nonempty_cases=len(nonempty),
        retrieval_abstained=sum(1 for o in empty if o.retrieval_abstained),
        empty_cases=len(empty),
        grounded_correct=(
            sum(1 for _, o in answer_rows if o.answer and o.answer.correct) if answers else None
        ),
        answer_cases=len(answer_rows),
        correct_abstentions=(
            sum(1 for _, o in abstain_rows if o.answer and o.answer.correct) if answers else None
        ),
        false_answers=(
            sum(1 for _, o in abstain_rows if o.answer and not o.answer.abstained)
            if answers
            else None
        ),
        abstain_cases=len(abstain_rows),
        forbidden_results=sum(o.forbidden for _, o in outcomes),
        checked_cases=len(outcomes),
    )


def run_hybrid_comparison(
    cases: tuple[HybridCase, ...],
    service: GroundedAnswerService,
    principals: Mapping[str, AccessScope],
) -> HybridReport:
    """Run all four configurations on every case. Raises `FixtureError` for invalid cases."""
    return asyncio.run(_run(cases, service, principals))


async def _run(
    cases: tuple[HybridCase, ...],
    service: GroundedAnswerService,
    principals: Mapping[str, AccessScope],
) -> HybridReport:
    retriever = service.retriever
    index = retriever.index
    if service.reranker is None:
        raise ValueError("the comparison needs the simulated reranker")
    validate_hybrid_cases(cases, index, principals)
    base = service.config
    rows: list[HybridRow] = []
    for case in cases:
        scope = principals[case.server_fixture_id]
        context = RequestContext(principal_id=case.server_fixture_id, scope=scope)
        allowed = {chunk.chunk_id for chunk in visible_chunks(index, scope)}
        outcomes: dict[str, ConfigOutcome] = {}
        for name in CONFIGS:
            outcomes[name] = await _config_outcome(name, case, context, allowed, service, base)
        rows.append(
            HybridRow(
                case_id=case.case_id,
                query=case.query,
                principal=case.server_fixture_id,
                category=case.category,
                expected=case.expected_accessible_source_ids,
                expected_outcome=case.expected_outcome,
                **outcomes,
            )
        )
    return HybridReport(
        top_k=TOP_K,
        pool_size=POOL_SIZE,
        rrf_k=base.rrf_k,
        branch_depth=base.branch_depth,
        dense_threshold=retriever.dense.min_score,
        reranker=service.reranker.name,
        reranker_mode="simulated",
        rows=tuple(rows),
        summaries=tuple((name, _summary(rows, name)) for name in CONFIGS),
    )


async def _config_outcome(
    name: ConfigName,
    case: HybridCase,
    context: RequestContext,
    allowed: set[str],
    service: GroundedAnswerService,
    base: PipelineConfig,
) -> ConfigOutcome:
    retriever = service.retriever
    scope = context.scope
    query = case.query
    if name == "bm25_only":
        result = retriever.retrieve(
            query, scope, HybridConfig(branches="sparse", top_k=TOP_K, rrf_k=base.rrf_k)
        )
        return _outcome(
            case,
            allowed,
            tuple(c.chunk_id for c in result.candidates),
            tuple(c.source_id for c in result.candidates),
            tuple(c.sparse_bm25 or 0.0 for c in result.candidates),
            "bm25",
        )
    config = base.model_copy(update={"mode": name, "top_k": TOP_K, "pool_size": POOL_SIZE})
    run = await service.answer(query, context, config)
    if name == "hybrid_rerank":
        scoped = retriever.retrieve_scoped(
            query,
            scope,
            HybridConfig(rrf_k=base.rrf_k, branch_depth=base.branch_depth, top_k=POOL_SIZE),
        )
        assert service.reranker is not None
        ranked = rerank(scoped, query, service.reranker, pool_size=POOL_SIZE, top_k=TOP_K)
        ids = tuple(c.chunk_id for c in ranked.candidates)
        if ids != run.retrieval.selected_chunk_ids:
            raise RuntimeError("the reranked order differs between two identical runs")
        return _outcome(
            case,
            allowed,
            ids,
            tuple(c.source_id for c in ranked.candidates),
            tuple(c.rerank_score for c in ranked.candidates),
            "simulated_rerank",
            input_ranks=tuple(c.input_rank for c in ranked.candidates),
            pool=tuple(c.chunk_id for c in scoped.result.candidates),
            run=run,
        )
    branches = "dense" if name == "vector_only" else "both"
    result = retriever.retrieve(
        query,
        scope,
        HybridConfig(
            branches=branches, rrf_k=base.rrf_k, branch_depth=base.branch_depth, top_k=TOP_K
        ),
    )
    ids = tuple(c.chunk_id for c in result.candidates)
    if ids != run.retrieval.selected_chunk_ids:
        raise RuntimeError("the retrieved order differs between two identical runs")
    if name == "vector_only":
        scores = tuple(c.dense_cosine or 0.0 for c in result.candidates)
        return _outcome(
            case,
            allowed,
            ids,
            tuple(c.source_id for c in result.candidates),
            scores,
            "cosine",
            run=run,
        )
    return _outcome(
        case,
        allowed,
        ids,
        tuple(c.source_id for c in result.candidates),
        tuple(c.rrf_score for c in result.candidates),
        "rrf",
        branch_ranks=tuple((c.dense_rank, c.sparse_rank) for c in result.candidates),
        run=run,
    )


def report_json(report: HybridReport) -> str:
    """Pretty JSON of the report, for inspection."""
    return json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n"


# --- measured local wall time (kept out of the report) ------------------------------------


class StageTiming(BaseModel):
    """Measured local wall time of one stage, in milliseconds per call."""

    model_config = _STRICT

    stage: str
    calls: int
    median_ms: float
    min_ms: float
    max_ms: float


def measure_stage_timings(
    cases: tuple[HybridCase, ...],
    service: GroundedAnswerService,
    principals: Mapping[str, AccessScope],
    *,
    repetitions: int = 5,
    timer: Callable[[], float] = time.perf_counter,
) -> tuple[StageTiming, ...]:
    """Run each stage on every case `repetitions` times (after one warm-up pass) and time
    every call with `time.perf_counter`. Python harness overhead only: the reranker is
    simulated and the provider is a scripted mock."""
    if isinstance(repetitions, bool) or not isinstance(repetitions, int) or repetitions < 1:
        raise ValueError("repetitions must be a positive integer")
    retriever = service.retriever
    reranker = service.reranker
    if reranker is None:
        raise ValueError("timing needs the simulated reranker")
    samples: dict[str, list[float]] = {
        name: []
        for name in (
            "dense_branch",
            "bm25_branch",
            "hybrid_rrf",
            "simulated_rerank_pool5",
            "context_packing",
            "pipeline_hybrid_rerank_total",
        )
    }
    pipeline = service.config.model_copy(
        update={"mode": "hybrid_rerank", "top_k": TOP_K, "pool_size": POOL_SIZE}
    )

    def timed(name: str, fn: Callable[[], object], record: bool) -> object:
        start = timer()
        value = fn()
        if record:
            samples[name].append((timer() - start) * 1000.0)
        return value

    for repetition in range(repetitions + 1):
        record = repetition > 0  # the first pass warms caches and is not recorded
        for case in cases:
            scope = principals[case.server_fixture_id]
            context = RequestContext(principal_id=case.server_fixture_id, scope=scope)
            q = case.query
            timed(
                "dense_branch",
                lambda q=q, s=scope: retriever.retrieve(q, s, HybridConfig(branches="dense")),
                record,
            )
            timed(
                "bm25_branch",
                lambda q=q, s=scope: retriever.retrieve(q, s, HybridConfig(branches="sparse")),
                record,
            )
            scoped = timed(
                "hybrid_rrf",
                lambda q=q, s=scope: retriever.retrieve_scoped(q, s, HybridConfig(top_k=POOL_SIZE)),
                record,
            )
            ranked = timed(
                "simulated_rerank_pool5",
                lambda q=q, sc=scoped: rerank(sc, q, reranker, pool_size=POOL_SIZE, top_k=TOP_K),
                record,
            )
            timed(
                "context_packing",
                lambda sc=scoped, rk=ranked, s=scope: pack_context(
                    [c.chunk_id for c in rk.candidates], sc.chunks, principal_id=s.principal_id
                ),
                record,
            )
            timed(
                "pipeline_hybrid_rerank_total",
                lambda q=q, c=context: asyncio.run(service.answer(q, c, pipeline)),
                record,
            )
    return tuple(
        StageTiming(
            stage=name,
            calls=len(values),
            median_ms=statistics.median(values),
            min_ms=min(values),
            max_ms=max(values),
        )
        for name, values in samples.items()
    )
