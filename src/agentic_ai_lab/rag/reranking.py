"""Week 07 D03: a reranker contract, a SIMULATED fixture reranker and MMR selection.

**Bi-encoder versus cross-encoder.** Week 06 dense retrieval is bi-encoder style: the query
and each chunk are turned into vectors separately and compared with a cosine. A
cross-encoder reads the query and one chunk together and outputs one relevance score per
pair; it is usually more precise and much more expensive, so it is applied only to a small
candidate pool. No cross-encoder runs in this lab.

**The simulated reranker.** `FixtureReranker` looks pair scores up in the committed fixture
`fixtures/rag/reranker_scores.json`, keyed by the normalized query and the chunk's content
hash; a pair the fixture does not list gets the fixture's `default_score`. It never reads
the text to compute anything. Its `mode` is `simulated`: its scores are hand-written
control-flow inputs, not model predictions, and its timing measures Python overhead only.

**The pool.** `rerank` takes the first `pool_size` fused candidates, which were already
validated against the trusted scope. Text is resolved only for those candidates and checked
against their content hash. The reranker's complete output is validated (every pool member
exactly once, no unknown or out-of-pool ID, the matching content hash, a finite score inside
the declared range, an integer too large for a float rejected) BEFORE it is sorted or cut.
One bad item rejects the whole output; nothing partial is used. A reranker can only reorder
its pool: a relevant chunk that retrieval did not put into the pool cannot appear.

**MMR (Maximal Marginal Relevance).** A greedy selection that trades relevance against
redundancy. For a candidate at ordinal input rank `r` (1 = best):

    relevance(r)  = 1 / r                                   (in (0, 1])
    redundancy(d) = max over selected s of (1 + cos(d, s)) / 2   (0 when nothing is selected)
    mmr(d)        = lambda * relevance - (1 - lambda) * redundancy

`cos` is the Week 03 cosine of Week 06 document vectors of the same spec; raw reranker,
RRF, BM25 and query cosine scores are not used. The highest `mmr` is selected next; ties go
to the better input rank. `lambda = 1` keeps the input order; `lambda = 0` ignores relevance
after the first pick. A missing or incompatible vector fails closed (`MMRVectorError`);
no vector is ever invented. MMR is a selection heuristic, not proof of factual diversity.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Final, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from agentic_ai_lab.models.similarity import cosine_similarity
from agentic_ai_lab.models.strict_json import load_json_model
from agentic_ai_lab.rag.access import MAX_TOP_K
from agentic_ai_lab.rag.documents import Chunk, ContentHash, text_digest
from agentic_ai_lab.rag.embeddings import (
    MAX_QUERY_CHARS,
    REPO_ROOT,
    Embedder,
    EmbeddingError,
    EmbeddingSpec,
    InvalidVectorError,
    Vector,
    normalize_query,
    validate_vector,
)
from agentic_ai_lab.rag.hybrid import ScopedCandidates, as_finite_float, hit_metadata
from agentic_ai_lab.rag.retrieval import HitMetadata

_LOG = logging.getLogger(__name__)
_STRICT = ConfigDict(strict=True, extra="forbid", frozen=True)

DEFAULT_RERANKER_SCORES_PATH: Final = REPO_ROOT / "fixtures" / "rag" / "reranker_scores.json"
DEFAULT_POOL_SIZE: Final = 5
DEFAULT_MMR_LAMBDA: Final = 0.7
SIMULATED_NOTE: Final = "simulated fixture scores; not a model, not a benchmark"

RerankMode = Literal["simulated", "model"]
TextResolver = Callable[[Chunk], str]

RerankFailureReason = Literal[
    "invalid_pool", "text_mismatch", "reranker_failed", "invalid_output", "invalid_mode"
]


class RerankError(Exception):
    """Reranking could not be done safely. `reason` is for logs and tests; the API shows one
    generic unavailable message. Messages never name a chunk or quote a score."""

    code = "rerank_failed"

    def __init__(self, reason: RerankFailureReason) -> None:
        super().__init__(f"reranking failed ({reason})")
        self.reason: RerankFailureReason = reason


class MMRVectorError(Exception):
    """A candidate has no valid vector of the expected spec. MMR is not run."""

    code = "mmr_vector_unavailable"


def _chunk_text(chunk: Chunk) -> str:
    return chunk.text


# --- the reranker contract -----------------------------------------------------------------


class RerankInput(BaseModel):
    """One pool member handed to a reranker: its input rank, IDs and resolved text."""

    model_config = _STRICT

    input_rank: Annotated[int, Field(ge=1, le=MAX_TOP_K)]
    chunk_id: str
    content_hash: ContentHash
    text: str


@dataclass(frozen=True, slots=True)
class RerankScore:
    """What a reranker returns for one pool member."""

    chunk_id: str
    content_hash: str
    score: float


class Reranker(Protocol):
    """Scores every pool member for one query. A `simulated` reranker declares that its
    scores are fixture values. Real model rerankers would use mode `model`; none exists
    here."""

    @property
    def name(self) -> str: ...

    @property
    def mode(self) -> RerankMode: ...

    @property
    def score_range(self) -> tuple[float, float]: ...

    def score(self, query: str, pool: Sequence[RerankInput]) -> Sequence[RerankScore]: ...


class PairScore(BaseModel):
    """One simulated pair score. `example_source` is a reading aid only."""

    model_config = _STRICT

    query: Annotated[str, StringConstraints(min_length=1, max_length=MAX_QUERY_CHARS)]
    content_hash: ContentHash
    score: Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]
    example_source: Annotated[str, StringConstraints(max_length=120)]


class RerankerFixture(BaseModel):
    """`fixtures/rag/reranker_scores.json`, validated as a whole."""

    model_config = _STRICT

    fixture_version: Literal["reranker-scores-v1"]
    provenance: Literal["hand_authored_simulated_scores"]
    mode: Literal["simulated"]
    name: Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9.-]{0,63}$")]
    note: Annotated[str, StringConstraints(min_length=1, max_length=400)]
    default_score: Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]
    pairs: Annotated[tuple[PairScore, ...], Field(max_length=500)]

    @model_validator(mode="after")
    def _consistent(self) -> RerankerFixture:
        keys = [(pair.query, pair.content_hash) for pair in self.pairs]
        if len(set(keys)) != len(keys):
            raise ValueError("each (query, content_hash) pair must appear once")
        for pair in self.pairs:
            if normalize_query(pair.query) != pair.query:
                raise ValueError("fixture queries must be stored in normalized form")
        return self


def load_reranker_fixture(path: Path = DEFAULT_RERANKER_SCORES_PATH) -> RerankerFixture:
    """Read and validate the fixture. Raises `FixtureError` with a one-line reason."""
    return load_json_model(path, RerankerFixture)


class FixtureReranker:
    """A deterministic SIMULATED reranker. It looks scores up; it is not a model."""

    def __init__(self, fixture: RerankerFixture) -> None:
        self._fixture = fixture
        self._scores: Mapping[tuple[str, str], float] = {
            (pair.query, pair.content_hash): pair.score for pair in fixture.pairs
        }

    @classmethod
    def from_fixture(cls, path: Path = DEFAULT_RERANKER_SCORES_PATH) -> FixtureReranker:
        return cls(load_reranker_fixture(path))

    @property
    def name(self) -> str:
        return self._fixture.name

    @property
    def mode(self) -> RerankMode:
        return "simulated"

    @property
    def score_range(self) -> tuple[float, float]:
        return (0.0, 1.0)

    @property
    def fixture(self) -> RerankerFixture:
        return self._fixture

    def score(self, query: str, pool: Sequence[RerankInput]) -> tuple[RerankScore, ...]:
        normalized = normalize_query(query)
        default = self._fixture.default_score
        return tuple(
            RerankScore(
                chunk_id=item.chunk_id,
                content_hash=item.content_hash,
                score=self._scores.get((normalized, item.content_hash), default),
            )
            for item in pool
        )


# --- reranking a validated pool ------------------------------------------------------------


class RerankedCandidate(BaseModel):
    """One reranked pool member: its new rank, its fused (input) rank and its simulated
    score. No text."""

    model_config = _STRICT

    rank: Annotated[int, Field(ge=1, le=MAX_TOP_K)]
    input_rank: Annotated[int, Field(ge=1, le=MAX_TOP_K)]
    chunk_id: str
    source_id: str
    source_locator: str
    rerank_score: float
    metadata: HitMetadata


class RerankResult(BaseModel):
    """A reordered pool. `mode` says whether the scores came from a model; here never."""

    model_config = _STRICT

    mode: RerankMode
    reranker: str
    real_model: bool
    note: str
    pool_size: Annotated[int, Field(ge=0, le=MAX_TOP_K)]
    requested_pool_size: Annotated[int, Field(ge=1, le=MAX_TOP_K)]
    top_k: Annotated[int, Field(ge=1, le=MAX_TOP_K)]
    candidates: tuple[RerankedCandidate, ...]


def _check_size(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= MAX_TOP_K:
        raise ValueError(f"{name} must be an integer between 1 and {MAX_TOP_K}")
    return value


def rerank(
    scoped: ScopedCandidates,
    query: str,
    reranker: Reranker,
    *,
    pool_size: int = DEFAULT_POOL_SIZE,
    top_k: int = 3,
    text_resolver: TextResolver = _chunk_text,
) -> RerankResult:
    """Rerank the first `pool_size` validated candidates and keep `top_k`.

    Raises `RerankError` (nothing partial) and `ValueError` for bad sizes.
    """
    _check_size(pool_size, "pool_size")
    _check_size(top_k, "top_k")
    if top_k > pool_size:
        raise ValueError("top_k must not exceed pool_size")
    mode = getattr(reranker, "mode", None)
    if mode not in ("simulated", "model"):
        _log(scoped, "invalid_mode", 0)
        raise RerankError("invalid_mode")
    pool = scoped.result.candidates[:pool_size]
    inputs: list[RerankInput] = []
    for candidate in pool:
        chunk = scoped.chunks.get(candidate.chunk_id)
        if chunk is None or candidate.metadata != hit_metadata(chunk):
            _log(scoped, "invalid_pool", 0)
            raise RerankError("invalid_pool")
    for candidate in pool:
        chunk = scoped.chunks[candidate.chunk_id]
        text = text_resolver(chunk)
        if not isinstance(text, str) or text_digest(text) != chunk.content_hash:
            _log(scoped, "text_mismatch", 0)
            raise RerankError("text_mismatch")
        inputs.append(
            RerankInput(
                input_rank=candidate.rank,
                chunk_id=chunk.chunk_id,
                content_hash=chunk.content_hash,
                text=text,
            )
        )
    if not inputs:
        _log(scoped, "no_evidence", 0)
        return _result(reranker, mode, 0, pool_size, top_k, ())
    try:
        output = reranker.score(query, tuple(inputs))
    except Exception:
        _log(scoped, "reranker_failed", len(inputs))
        raise RerankError("reranker_failed") from None
    scores = _validated_scores(output, inputs, reranker)
    if scores is None:
        _log(scoped, "invalid_output", len(inputs))
        raise RerankError("invalid_output")
    by_id = {candidate.chunk_id: candidate for candidate in pool}
    ordered = sorted(inputs, key=lambda item: (-scores[item.chunk_id], item.input_rank))
    reranked = tuple(
        RerankedCandidate(
            rank=position,
            input_rank=item.input_rank,
            chunk_id=item.chunk_id,
            source_id=by_id[item.chunk_id].source_id,
            source_locator=by_id[item.chunk_id].source_locator,
            rerank_score=scores[item.chunk_id],
            metadata=by_id[item.chunk_id].metadata,
        )
        for position, item in enumerate(ordered[:top_k], start=1)
    )
    _log(scoped, "ok", len(inputs))
    return _result(reranker, mode, len(inputs), pool_size, top_k, reranked)


def _validated_scores(
    output: object, inputs: Sequence[RerankInput], reranker: Reranker
) -> dict[str, float] | None:
    """The complete output, checked item by item before anything is ordered or cut."""
    if not isinstance(output, (tuple, list)) or len(output) != len(inputs):
        return None
    try:
        low, high = reranker.score_range
    except Exception:
        return None
    low_f, high_f = as_finite_float(low), as_finite_float(high)
    if low_f is None or high_f is None or low_f > high_f:
        return None
    expected = {item.chunk_id: item.content_hash for item in inputs}
    scores: dict[str, float] = {}
    for item in output:
        if not isinstance(item, RerankScore):
            return None
        score = as_finite_float(item.score)
        if (
            item.chunk_id not in expected
            or item.chunk_id in scores
            or item.content_hash != expected[item.chunk_id]
            or score is None
            or not low_f <= score <= high_f
        ):
            return None
        scores[item.chunk_id] = score
    if set(scores) != set(expected):
        return None
    return scores


def _result(
    reranker: Reranker,
    mode: RerankMode,
    pool_size: int,
    requested: int,
    top_k: int,
    candidates: tuple[RerankedCandidate, ...],
) -> RerankResult:
    return RerankResult(
        mode=mode,
        reranker=str(getattr(reranker, "name", "unnamed")),
        real_model=mode == "model",
        note=SIMULATED_NOTE if mode == "simulated" else "model scores",
        pool_size=pool_size,
        requested_pool_size=requested,
        top_k=top_k,
        candidates=candidates,
    )


def _log(scoped: ScopedCandidates, outcome: str, pool: int) -> None:
    _LOG.info("rerank principal=%s outcome=%s pool=%d", scoped.principal_id, outcome, pool)


# --- MMR -----------------------------------------------------------------------------------


def check_lambda(value: object) -> float:
    """A finite number in [0, 1]. Raises `ValueError` (also for 10**400 and bools)."""
    number = as_finite_float(value)
    if number is None or not 0.0 <= number <= 1.0:
        raise ValueError("mmr lambda must be a finite number between 0 and 1")
    return number


class MMRStep(BaseModel):
    """One greedy pick, for explanation."""

    model_config = _STRICT

    chunk_id: str
    input_rank: int
    relevance: float
    redundancy: float
    mmr_score: float


class MMRSelection(BaseModel):
    model_config = _STRICT

    mmr_lambda: float
    relevance_transform: Literal["reciprocal_rank"] = "reciprocal_rank"
    redundancy_transform: Literal["max_pairwise_cosine_mapped_to_0_1"] = (
        "max_pairwise_cosine_mapped_to_0_1"
    )
    candidate_pool: tuple[str, ...]
    selected: tuple[str, ...]
    steps: tuple[MMRStep, ...]


def mmr_select(
    ordered_chunk_ids: Sequence[str],
    vectors: Mapping[str, Vector],
    *,
    dimension: int,
    lambda_: float = DEFAULT_MMR_LAMBDA,
    k: int = 3,
) -> MMRSelection:
    """Greedy MMR over an ordered, duplicate-free candidate list (best first).

    `dimension` is the spec dimension every vector must have. Raises `ValueError` for a bad
    lambda, k or a repeated ID, and `MMRVectorError` when any candidate lacks a valid vector
    of that dimension.
    """
    weight = check_lambda(lambda_)
    _check_size(k, "k")
    pool = tuple(ordered_chunk_ids)
    if len(set(pool)) != len(pool):
        raise ValueError("mmr candidates must not repeat")
    checked: dict[str, Vector] = {}
    for chunk_id in pool:
        raw = vectors.get(chunk_id)
        if raw is None:
            raise MMRVectorError("a candidate has no vector; MMR is not run")
        try:
            checked[chunk_id] = validate_vector(raw, dimension, "mmr vector")
        except InvalidVectorError:
            raise MMRVectorError("a candidate vector is invalid; MMR is not run") from None
    rank_of = {chunk_id: position for position, chunk_id in enumerate(pool, start=1)}
    selected: list[str] = []
    steps: list[MMRStep] = []
    remaining = list(pool)
    while remaining and len(selected) < k:
        best: tuple[float, int, str, float, float] | None = None
        for chunk_id in remaining:
            relevance = 1.0 / rank_of[chunk_id]
            redundancy = max(
                ((1.0 + cosine_similarity(checked[chunk_id], checked[s])) / 2.0 for s in selected),
                default=0.0,
            )
            score = weight * relevance - (1.0 - weight) * redundancy
            key = (-score, rank_of[chunk_id], chunk_id, relevance, redundancy)
            if best is None or key[:3] < best[:3]:
                best = key
        assert best is not None
        neg_score, rank, chunk_id, relevance, redundancy = best
        selected.append(chunk_id)
        remaining.remove(chunk_id)
        steps.append(
            MMRStep(
                chunk_id=chunk_id,
                input_rank=rank,
                relevance=relevance,
                redundancy=redundancy,
                mmr_score=-neg_score,
            )
        )
    return MMRSelection(
        mmr_lambda=weight, candidate_pool=pool, selected=tuple(selected), steps=tuple(steps)
    )


def document_vectors(
    chunks: Sequence[Chunk], embedder: Embedder, expected_spec: EmbeddingSpec
) -> dict[str, Vector]:
    """Week 06 document vectors for authorized chunks, of exactly `expected_spec`.

    Raises `MMRVectorError` when the embedder spec differs or a chunk has no fixture vector.
    """
    if embedder.spec != expected_spec:
        raise MMRVectorError("the embedder spec differs from the store spec")
    vectors: dict[str, Vector] = {}
    for chunk in chunks:
        try:
            embedding = embedder.embed_document(chunk.text)
        except EmbeddingError:
            raise MMRVectorError("a candidate has no fixture vector; MMR is not run") from None
        if embedding.spec_identity != expected_spec.identity or embedding.kind != "document":
            raise MMRVectorError("a candidate vector belongs to another spec")
        vectors[chunk.chunk_id] = embedding.vector
    return vectors
