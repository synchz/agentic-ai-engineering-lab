"""Week 07 D02: hybrid retrieval, dense plus BM25, fused by reciprocal rank fusion (RRF).

Both branches run for ONE trusted `AccessScope` over ONE Week 05 index snapshot:

- the dense branch is the released Week 06 `RetrievalService` (fixed vectors, cosine,
  inclusive threshold 0.25), which derives its allowlist from `visible_chunks(index, scope)`
  and filters inside the store before scoring;
- the sparse branch receives the same `visible_chunks(index, scope)` allowlist and builds a
  scope-local BM25 index from it (see `lexical.py`).

The index fingerprint is read before and after both branches; if it changed, the result is
unavailable (`stale_index`) instead of mixing two snapshots.

**Validation before any cut.** Every dense hit is checked again (allowlisted, unique, a
valid cosine at or above the threshold, metadata equal to the authoritative chunk, the
expected spec). Every sparse candidate is checked (allowlisted, unique, the authoritative
chunk object, a finite positive score, an integer too large for a float rejected) BEFORE it
is sorted and cut to the branch depth. One bad candidate makes the whole request
unavailable; nothing partial is returned and no text is resolved.

**RRF.** For each branch list, repeated chunk IDs are removed first (the first occurrence
keeps its place), then ranks 1, 2, 3, ... are assigned. A chunk's fused score is the sum over
lists of `1 / (k + rank)`; a list that does not contain the chunk adds zero. Sums are exact
fractions, so ties are exact. Output order: descending fused score, then ascending chunk ID.
Native cosine and BM25 scores are kept next to the ranks for explanation and are never
added, averaged or compared with each other.

**Chunk level versus source level.** Fusion, reranking and context packing work on chunks,
because a citation needs one exact chunk. `source_ids` collapses candidates to distinct
source documents in rank order; it is used only for source-level metrics such as hit@k.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Annotated, Final, Literal

from pydantic import BaseModel, ConfigDict, Field

from agentic_ai_lab.rag.access import MAX_TOP_K, AccessScope, visible_chunks
from agentic_ai_lab.rag.documents import Chunk
from agentic_ai_lab.rag.embeddings import InvalidQueryError
from agentic_ai_lab.rag.ingestion import DocumentIndex
from agentic_ai_lab.rag.lexical import (
    TOKENIZER_VERSION,
    BM25Retriever,
    SparseRetriever,
    query_tokens,
    rank_sparse,
)
from agentic_ai_lab.rag.retrieval import (
    HitMetadata,
    RetrievalResult,
    RetrievalService,
    RetrievalUnavailableError,
)
from agentic_ai_lab.rag.vector_store import is_valid_similarity

_LOG = logging.getLogger(__name__)
_STRICT = ConfigDict(strict=True, extra="forbid", frozen=True)

DEFAULT_RRF_K: Final = 60
MAX_RRF_K: Final = 1000
DEFAULT_BRANCH_DEPTH: Final = MAX_TOP_K

HybridUnavailableReason = Literal[
    "stale_index",
    "dense_unavailable",
    "dense_inconsistent",
    "sparse_failed",
    "sparse_inconsistent",
]


class HybridUnavailableError(Exception):
    """Hybrid retrieval cannot answer safely. `reason` is for logs and tests only; the API
    shows one generic message. Messages never name a chunk."""

    code = "retrieval_unavailable"

    def __init__(self, reason: HybridUnavailableReason) -> None:
        super().__init__(f"hybrid retrieval is unavailable ({reason})")
        self.reason: HybridUnavailableReason = reason


def as_finite_float(value: object) -> float | None:
    """`value` as a finite float, or None for a bool, a non-number, NaN, an infinity or an
    integer too large for a float (such as `10**400`, which makes `float()` overflow)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def check_rrf_k(k: object) -> int:
    """An integer in [1, 1000]. Raises `ValueError` (bools are rejected)."""
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= MAX_RRF_K:
        raise ValueError(f"rrf k must be an integer between 1 and {MAX_RRF_K}")
    return k


def _check_depth(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= MAX_TOP_K:
        raise ValueError(f"{name} must be an integer between 1 and {MAX_TOP_K}")
    return value


@dataclass(frozen=True, slots=True)
class FusedScore:
    """One fused chunk: the exact RRF sum and the rank it had in each list that held it."""

    chunk_id: str
    exact: Fraction
    ranks: Mapping[str, int]

    @property
    def score(self) -> float:
        return float(self.exact)


def dedupe_ranked(chunk_ids: Sequence[str]) -> tuple[str, ...]:
    """Remove repeated IDs; the first occurrence keeps its position."""
    return tuple(dict.fromkeys(chunk_ids))


def reciprocal_rank_fusion(
    ranked_lists: Mapping[str, Sequence[str]], k: int = DEFAULT_RRF_K
) -> tuple[FusedScore, ...]:
    """Fuse ranked chunk-ID lists by rank only. See the module docstring for the rules."""
    check_rrf_k(k)
    totals: dict[str, Fraction] = {}
    ranks: dict[str, dict[str, int]] = {}
    for name in sorted(ranked_lists):
        for rank, chunk_id in enumerate(dedupe_ranked(ranked_lists[name]), start=1):
            totals[chunk_id] = totals.get(chunk_id, Fraction(0)) + Fraction(1, k + rank)
            ranks.setdefault(chunk_id, {})[name] = rank
    ordered = sorted(totals, key=lambda chunk_id: (-totals[chunk_id], chunk_id))
    return tuple(FusedScore(cid, totals[cid], dict(ranks[cid])) for cid in ordered)


Branches = Literal["both", "dense", "sparse"]


class HybridConfig(BaseModel):
    """Fusion settings. `branch_depth` is how many results each branch contributes;
    `top_k` is how many fused candidates are returned. `branches="dense"` gives the
    vector-only configuration and `"sparse"` the BM25-only one through the same validated
    path: RRF over a single list keeps that list's order. A branch that is not selected is
    not run at all."""

    model_config = _STRICT

    branches: Branches = "both"
    rrf_k: Annotated[int, Field(ge=1, le=MAX_RRF_K)] = DEFAULT_RRF_K
    branch_depth: Annotated[int, Field(ge=1, le=MAX_TOP_K)] = DEFAULT_BRANCH_DEPTH
    top_k: Annotated[int, Field(ge=1, le=MAX_TOP_K)] = 3


class BranchHit(BaseModel):
    """One result of one branch with its native score. No text."""

    model_config = _STRICT

    rank: Annotated[int, Field(ge=1, le=MAX_TOP_K)]
    chunk_id: str
    source_id: str
    score: float
    metric: Literal["cosine", "bm25"]


class HybridCandidate(BaseModel):
    """One fused candidate: IDs, the RRF score, each branch's rank and native score, and the
    authoritative metadata. No text."""

    model_config = _STRICT

    rank: Annotated[int, Field(ge=1, le=MAX_TOP_K)]
    chunk_id: str
    source_id: str
    source_locator: str
    rrf_score: float
    """Sum of 1 / (k + rank) over the branch lists. A rank-based number, not a probability."""
    dense_rank: int | None
    dense_cosine: float | None
    sparse_rank: int | None
    sparse_bm25: float | None
    metadata: HitMetadata


class HybridResult(BaseModel):
    """The outcome of one scoped hybrid search. `no_evidence` always has no candidates."""

    model_config = _STRICT

    status: Literal["ok", "no_evidence"]
    branches: Branches
    candidates: tuple[HybridCandidate, ...]
    dense: tuple[BranchHit, ...]
    sparse: tuple[BranchHit, ...]
    fusion: Literal["reciprocal_rank_fusion"] = "reciprocal_rank_fusion"
    score_note: Literal[
        "rrf uses ranks only; cosine and bm25 scores are separate units and never added"
    ] = "rrf uses ranks only; cosine and bm25 scores are separate units and never added"
    rrf_k: int
    branch_depth: int
    top_k: int
    embedding_spec: str
    dense_mode: str
    dense_min_score: float
    tokenizer: Literal["bm25-nfc-casefold-joined-alnum-v1"] = TOKENIZER_VERSION
    bm25_k1: float
    bm25_b: float

    @property
    def source_ids(self) -> tuple[str, ...]:
        return source_ids(self.candidates)


def source_ids(candidates: Sequence[HybridCandidate]) -> tuple[str, ...]:
    """Distinct source IDs in candidate order (source level, for metrics only)."""
    return tuple(dict.fromkeys(candidate.source_id for candidate in candidates))


def hit_metadata(chunk: Chunk) -> HitMetadata:
    """The safe metadata of an authoritative chunk, as Week 06 builds it."""
    locator = chunk.locator
    return HitMetadata(
        tenant_id=chunk.tenant_id,
        document_id=chunk.document_id,
        version=chunk.version,
        access_label=chunk.metadata.access_label,
        strategy=chunk.strategy,
        section_index=locator.section_index,
        page=locator.page,
        char_start=locator.char_start,
        char_end=locator.char_end,
        content_hash=chunk.content_hash,
    )


@dataclass(frozen=True, slots=True)
class ScopedCandidates:
    """A validated hybrid result plus, for trusted downstream code only, the authoritative
    chunks of its candidates and the snapshot fingerprint they came from. Never serialized."""

    result: HybridResult
    chunks: Mapping[str, Chunk]
    fingerprint: str
    principal_id: str


class HybridRetriever:
    """Dense (Week 06) plus sparse (BM25) retrieval under one trusted scope, fused by RRF."""

    def __init__(
        self,
        dense: RetrievalService,
        sparse: SparseRetriever | None = None,
        config: HybridConfig | None = None,
    ) -> None:
        if not isinstance(dense, RetrievalService):
            raise TypeError("dense must be a Week 06 RetrievalService")
        self._dense = dense
        self._sparse: SparseRetriever = sparse or BM25Retriever()
        self._config = config or HybridConfig()

    @property
    def dense(self) -> RetrievalService:
        return self._dense

    @property
    def sparse(self) -> SparseRetriever:
        return self._sparse

    @property
    def config(self) -> HybridConfig:
        return self._config

    @property
    def index(self) -> DocumentIndex:
        return self._dense.index

    def retrieve(
        self, query: str, scope: AccessScope, config: HybridConfig | None = None
    ) -> HybridResult:
        """Validated fused candidates for a trusted scope, or `no_evidence`.

        Raises `InvalidQueryError` for a blank or oversized query and
        `HybridUnavailableError` when a branch failed or broke its contract.
        """
        return self.retrieve_scoped(query, scope, config).result

    def retrieve_scoped(
        self, query: str, scope: AccessScope, config: HybridConfig | None = None
    ) -> ScopedCandidates:
        cfg = config or self._config
        if not isinstance(scope, AccessScope):
            raise TypeError("scope must be a trusted AccessScope")
        query_tokens(query)  # InvalidQueryError before any branch runs
        index = self._dense.index
        fingerprint = index.snapshot().fingerprint()
        allowed = {chunk.chunk_id: chunk for chunk in visible_chunks(index, scope)}
        dense_hits: tuple[BranchHit, ...] = ()
        sparse_hits: tuple[BranchHit, ...] = ()
        if cfg.branches in ("both", "dense"):
            dense_hits = self._dense_branch(query, scope, cfg, allowed)
        if cfg.branches in ("both", "sparse"):
            sparse_hits = self._sparse_branch(query, scope, cfg, allowed)
        if index.snapshot().fingerprint() != fingerprint:
            self._log(scope, "stale_index", 0)
            raise HybridUnavailableError("stale_index")
        fused = reciprocal_rank_fusion(
            {
                "dense": [hit.chunk_id for hit in dense_hits],
                "sparse": [hit.chunk_id for hit in sparse_hits],
            },
            cfg.rrf_k,
        )[: cfg.top_k]
        dense_by_id = {hit.chunk_id: hit for hit in dense_hits}
        sparse_by_id = {hit.chunk_id: hit for hit in sparse_hits}
        candidates = []
        for position, item in enumerate(fused, start=1):
            chunk = allowed[item.chunk_id]
            dense_hit = dense_by_id.get(item.chunk_id)
            sparse_hit = sparse_by_id.get(item.chunk_id)
            candidates.append(
                HybridCandidate(
                    rank=position,
                    chunk_id=chunk.chunk_id,
                    source_id=chunk.locator.source_uri,
                    source_locator=chunk.locator.uri,
                    rrf_score=item.score,
                    dense_rank=dense_hit.rank if dense_hit else None,
                    dense_cosine=dense_hit.score if dense_hit else None,
                    sparse_rank=sparse_hit.rank if sparse_hit else None,
                    sparse_bm25=sparse_hit.score if sparse_hit else None,
                    metadata=hit_metadata(chunk),
                )
            )
        spec = self._dense.embedder.spec
        result = HybridResult(
            status="ok" if candidates else "no_evidence",
            branches=cfg.branches,
            candidates=tuple(candidates),
            dense=dense_hits,
            sparse=sparse_hits,
            rrf_k=cfg.rrf_k,
            branch_depth=cfg.branch_depth,
            top_k=cfg.top_k,
            embedding_spec=spec.identity,
            dense_mode=self._dense.embedder.mode,
            dense_min_score=self._dense.min_score,
            bm25_k1=self._sparse.params.k1,
            bm25_b=self._sparse.params.b,
        )
        self._log(scope, result.status, len(candidates))
        chunks = {candidate.chunk_id: allowed[candidate.chunk_id] for candidate in candidates}
        return ScopedCandidates(result, chunks, fingerprint, scope.principal_id)

    # --- branches ------------------------------------------------------------------------

    def _dense_branch(
        self, query: str, scope: AccessScope, cfg: HybridConfig, allowed: Mapping[str, Chunk]
    ) -> tuple[BranchHit, ...]:
        try:
            result = self._dense.retrieve(query, scope, cfg.branch_depth)
        except InvalidQueryError:
            raise
        except RetrievalUnavailableError:
            self._log(scope, "dense_unavailable", 0)
            raise HybridUnavailableError("dense_unavailable") from None
        if not self._dense_consistent(result, allowed):
            self._log(scope, "dense_inconsistent", 0)
            raise HybridUnavailableError("dense_inconsistent")
        return tuple(
            BranchHit(
                rank=hit.rank,
                chunk_id=hit.chunk_id,
                source_id=hit.source_id,
                score=hit.score,
                metric="cosine",
            )
            for hit in result.hits
        )

    def _dense_consistent(self, result: object, allowed: Mapping[str, Chunk]) -> bool:
        """Every dense hit is re-checked before it can be fused."""
        dense = self._dense
        if not isinstance(result, RetrievalResult):
            return False
        if (
            result.embedding_spec != dense.embedder.spec.identity
            or result.embedding_spec != dense.store.spec.identity
            or (result.status == "no_evidence") != (not result.hits)
        ):
            return False
        seen: set[str] = set()
        previous: tuple[float, str] | None = None
        for position, hit in enumerate(result.hits, start=1):
            chunk = allowed.get(hit.chunk_id)
            if (
                chunk is None
                or hit.chunk_id in seen
                or hit.rank != position
                or not is_valid_similarity(hit.score)
                or hit.score < dense.min_score
                or hit.source_id != chunk.locator.source_uri
                or hit.source_locator != chunk.locator.uri
                or hit.metadata != hit_metadata(chunk)
            ):
                return False
            key = (-hit.score, hit.chunk_id)
            if previous is not None and key < previous:
                return False
            previous = key
            seen.add(hit.chunk_id)
        return True

    def _sparse_branch(
        self, query: str, scope: AccessScope, cfg: HybridConfig, allowed: Mapping[str, Chunk]
    ) -> tuple[BranchHit, ...]:
        try:
            scored = self._sparse.score_eligible(query, dict(allowed))
        except InvalidQueryError:
            raise
        except Exception:
            self._log_sparse(scope, "sparse_failed", 0)
            raise HybridUnavailableError("sparse_failed") from None
        checked = self._sparse_checked(scored, allowed)
        if checked is None:
            # Neither the ID nor the score is logged: the candidate may be out of scope.
            self._log_sparse(scope, "sparse_inconsistent", 0)
            raise HybridUnavailableError("sparse_inconsistent")
        hits = rank_sparse(checked, cfg.branch_depth)
        self._log_sparse(scope, "ok" if hits else "no_evidence", len(hits))
        return tuple(
            BranchHit(
                rank=hit.rank,
                chunk_id=hit.chunk_id,
                source_id=hit.source_id,
                score=hit.score,
                metric="bm25",
            )
            for hit in hits
        )

    @staticmethod
    def _sparse_checked(
        scored: object, allowed: Mapping[str, Chunk]
    ) -> list[tuple[float, Chunk]] | None:
        """Every candidate of the complete sparse result, before sorting or any cut."""
        if not isinstance(scored, (tuple, list)):
            return None
        seen: set[str] = set()
        checked: list[tuple[float, Chunk]] = []
        for item in scored:
            if not isinstance(item, tuple) or len(item) != 2:
                return None
            raw, chunk = item
            score = as_finite_float(raw)
            if score is None or score <= 0.0 or not isinstance(chunk, Chunk):
                return None
            authoritative = allowed.get(chunk.chunk_id)
            if authoritative is None or authoritative != chunk or chunk.chunk_id in seen:
                return None
            seen.add(chunk.chunk_id)
            checked.append((score, authoritative))
        return checked

    @staticmethod
    def _log(scope: AccessScope, outcome: str, candidates: int) -> None:
        _LOG.info(
            "hybrid principal=%s outcome=%s candidates=%d",
            scope.principal_id,
            outcome,
            candidates,
        )

    @staticmethod
    def _log_sparse(scope: AccessScope, outcome: str, hits: int) -> None:
        _LOG.info("bm25 principal=%s outcome=%s hits=%d", scope.principal_id, outcome, hits)
