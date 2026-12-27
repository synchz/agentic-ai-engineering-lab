"""Week 06 D03/D04: scoped dense retrieval over the Week 05 index.

The Week 05 `DocumentIndex` is the authority for identity, versions, status and access
labels. The vector store is a derived projection of it. Two paths are kept apart:

- **Trusted indexing** (`sync_vector_store`, `RetrievalService.sync` and `verify`) reads
  every record of the index, embeds the active current chunks and writes the projection.
  It clears the store's ready marker first and writes a new one only after the whole
  projection was written and read back. A failure leaves the store not ready.
- **Principal-scoped retrieval** (`RetrievalService.retrieve`) never enumerates the index.
  It asks `visible_chunks(index, scope)` for the chunk IDs the trusted scope may see right
  now, and passes that allowlist plus the scope to the store, which filters before it
  scores. The store hands the complete scoped result (every in-scope eligible candidate,
  also those below the threshold) to the service's check before it applies the threshold;
  that check compares every candidate with the allowlist, the authoritative projection
  metadata and the exact Week 03 cosine. The candidates the store then returns are checked
  again the same way before any hit is built. A candidate that fails any check makes the
  whole request unavailable: nothing partial is returned.

A result carries chunk and source IDs, a cosine score and safe metadata. It never carries
chunk text, vectors, titles or anything about chunks outside the scope. A score says how
close two vectors point in the fixed space; it is not a probability and not a fact.

`lexical_search` wraps the Week 05 `keyword_context` (distinct-term overlap, an integer) for
the 15-case comparison. Lexical and cosine scores are on different scales and are never
compared as numbers.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Final, Literal

from pydantic import BaseModel, ConfigDict, Field

from agentic_ai_lab.models.similarity import cosine_similarity
from agentic_ai_lab.rag.access import (
    MAX_TOP_K,
    UNTRUSTED,
    AccessScope,
    keyword_context,
    visible_chunks,
)
from agentic_ai_lab.rag.documents import (
    AccessLabel,
    Chunk,
    DocumentId,
    TenantId,
    load_manifest,
)
from agentic_ai_lab.rag.embeddings import (
    DEFAULT_VECTORS_PATH,
    REPO_ROOT,
    Embedder,
    EmbeddingError,
    FixedVectorEmbedder,
    IncompatibleEmbeddingError,
    InvalidQueryError,
    InvalidVectorError,
    check_compatible,
    validate_vector,
)
from agentic_ai_lab.rag.ingestion import DocumentIndex
from agentic_ai_lab.rag.vector_store import (
    SCORE_TOLERANCE,
    BackendResultError,
    InMemoryVectorStore,
    RecordMetadata,
    SearchKind,
    StoreMarker,
    VectorCandidate,
    VectorRecord,
    VectorStore,
    VectorStoreError,
    check_min_score,
    is_valid_similarity,
)

_LOG = logging.getLogger(__name__)
_STRICT = ConfigDict(strict=True, extra="forbid", frozen=True)

DEFAULT_POLICY_DIR: Final = REPO_ROOT / "fixtures" / "synthetic" / "policies"
DEFAULT_TOP_K: Final = 3
DEFAULT_MIN_SCORE: Final = 0.25
"""Inclusive cosine threshold. A fixed teaching value, not calibrated on any data."""

UnavailableReason = Literal[
    "not_synced", "stale_index", "spec_mismatch", "backend_inconsistent", "backend_error"
]


class RetrievalError(Exception):
    """Base class. `code` is stable; messages never name chunks outside the scope."""

    code: str = "retrieval_error"


class RetrievalUnavailableError(RetrievalError):
    """Retrieval cannot answer safely right now. `reason` is for logs and tests; the API
    shows one generic message for every reason."""

    code = "retrieval_unavailable"

    def __init__(self, reason: UnavailableReason) -> None:
        super().__init__(f"retrieval is unavailable ({reason})")
        self.reason = reason


class SyncError(RetrievalError):
    """A synchronization did not complete. The store is left without a ready marker."""

    code = "sync_failed"

    def __init__(self, reason: str) -> None:
        super().__init__(f"vector store sync failed: {reason}")
        self.reason = reason


# --- results -------------------------------------------------------------------------------


class HitMetadata(BaseModel):
    """Safe metadata of one permitted chunk, copied from the authoritative chunk."""

    model_config = _STRICT

    tenant_id: TenantId
    document_id: DocumentId
    version: int
    access_label: AccessLabel
    strategy: str
    section_index: int
    page: int | None
    char_start: int
    char_end: int
    content_hash: str


class SearchHit(BaseModel):
    """One ranked result: IDs, a cosine score and metadata. No text and no vector."""

    model_config = _STRICT

    rank: Annotated[int, Field(ge=1, le=MAX_TOP_K)]
    chunk_id: str
    source_id: str
    """The version-bound source URI, for example `synthetic://tenant-a/policy-01/v1`."""
    source_locator: str
    """The section or page locator, for example `synthetic://tenant-a/policy-01/v1#section-3`."""
    score: float
    """Cosine similarity in [-1, 1]. Higher means a closer direction, nothing more."""
    metadata: HitMetadata


class RetrievalResult(BaseModel):
    """The outcome of one scoped retrieval. `no_evidence` always has an empty hit list."""

    model_config = _STRICT

    status: Literal["ok", "no_evidence"]
    hits: tuple[SearchHit, ...]
    metric: Literal["cosine"] = "cosine"
    score_note: Literal["cosine similarity in a fixed space; not a probability or a fact"] = (
        "cosine similarity in a fixed space; not a probability or a fact"
    )
    embedding_model: str
    embedding_revision: str
    embedding_spec: str
    mode: str
    backend: str
    search: SearchKind
    top_k: int
    min_score: float


class LexicalHit(BaseModel):
    """One Week 05 keyword baseline result: IDs and a distinct-term overlap count."""

    model_config = _STRICT

    chunk_id: str
    source_id: str
    source_locator: str
    score: Annotated[int, Field(ge=1)]


class ResolvedContext(BaseModel):
    """Text of one permitted hit, resolved only after every candidate check passed.

    For a later generation step (Week 07); there is no public endpoint for it in Week 06.
    """

    model_config = _STRICT

    chunk_id: str
    source_locator: str
    score: float
    text: str
    trust: Literal["untrusted_document_text"] = UNTRUSTED


class SyncReport(BaseModel):
    """What a complete synchronization did. Counts and fingerprints only."""

    model_config = _STRICT

    status: Literal["ready"] = "ready"
    embedding_spec: str
    source_fingerprint: str
    record_count: int
    written: int
    """Rows that were new or whose metadata or vector changed."""
    deleted: int
    """Rows removed because their chunk is deleted, blocked or of an old version."""


# --- trusted indexing --------------------------------------------------------------------


def expected_projection(index: DocumentIndex, embedder: Embedder) -> dict[str, VectorRecord]:
    """The vector records the store must hold: one per chunk of the current version of
    every active document. Trusted indexing code only; raises `EmbeddingError`."""
    spec = embedder.spec
    projection: dict[str, VectorRecord] = {}
    for record in index.records():
        if record.status != "active":
            continue
        current = record.document.version
        for chunk in record.chunks:
            if chunk.version != current:
                continue
            embedding = embedder.embed_document(chunk.text)
            projection[chunk.chunk_id] = VectorRecord.from_chunk(chunk, embedding, spec)
    return projection


def projection_problems(store: VectorStore, expected: Mapping[str, VectorRecord]) -> list[str]:
    """Differences between the store and the expected projection (empty when equal).

    Each stored row must be a `VectorRecord` with a valid vector (finite, non-zero, of the
    spec's dimension) before it is compared with the fixture vector. An invalid stored
    vector is reported as a problem, never compared approximately. A store that cannot
    read its rows raises `VectorStoreError`.
    """
    stored = store.records()
    dimension = store.spec.dimension
    problems: list[str] = []
    if set(stored) != set(expected):
        problems.append("stored chunk IDs differ from the authoritative index")
    for chunk_id in sorted(set(stored) & set(expected)):
        have, want = stored[chunk_id], expected[chunk_id]
        if not isinstance(have, VectorRecord) or have.metadata != want.metadata:
            problems.append("stored metadata differs from the authoritative index")
            break
        try:
            vector = validate_vector(have.vector, dimension, "stored vector")
        except InvalidVectorError:
            problems.append("a stored vector is invalid")
            break
        if any(abs(a - b) > SCORE_TOLERANCE for a, b in zip(vector, want.vector, strict=True)):
            problems.append("a stored vector differs from the fixture")
            break
    return problems


def sync_vector_store(
    index: DocumentIndex, store: VectorStore, embedder: Embedder
) -> tuple[SyncReport, dict[str, VectorRecord]]:
    """Make the store an exact projection of the index, then mark it ready.

    Order: check the spec, clear the marker, check index invariants, embed everything (so a
    bad or missing vector fails before any write), delete rows that should not exist, upsert
    every expected row, read the store back and compare, confirm the index did not change,
    and only then write the ready marker. Raises `SyncError`; the marker stays cleared.
    """
    try:
        check_compatible(store.spec, embedder.spec)
    except IncompatibleEmbeddingError as err:
        raise SyncError(str(err)) from None
    try:
        store.set_marker(None)
        if index.check_invariants():
            raise SyncError("the authoritative index failed its invariant check")
        fingerprint = index.snapshot().fingerprint()
        expected = expected_projection(index, embedder)
        stale = store.ids() - expected.keys()
        deleted = store.delete(stale)
        written = store.upsert(list(expected.values()))
        problems = projection_problems(store, expected)
        if problems:
            raise SyncError(problems[0])
        if index.snapshot().fingerprint() != fingerprint:
            raise SyncError("the authoritative index changed during the sync")
        store.set_marker(
            StoreMarker(
                embedding_spec=embedder.spec.identity,
                source_fingerprint=fingerprint,
                record_count=len(expected),
            )
        )
    except SyncError:
        raise
    except (EmbeddingError, VectorStoreError) as err:
        raise SyncError(f"{type(err).__name__}: {err}") from None
    _LOG.info("vector sync ready records=%d written=%d deleted=%d", len(expected), written, deleted)
    report = SyncReport(
        embedding_spec=embedder.spec.identity,
        source_fingerprint=fingerprint,
        record_count=len(expected),
        written=written,
        deleted=deleted,
    )
    return report, expected


# --- the service -------------------------------------------------------------------------


TextResolver = Callable[[Chunk], str]


def _chunk_text(chunk: Chunk) -> str:
    return chunk.text


@dataclass(frozen=True, slots=True)
class _Ready:
    fingerprint: str
    projection: Mapping[str, VectorRecord]


class RetrievalService:
    """Dense retrieval for one trusted scope per call, over one index, store and embedder.

    `min_score` is checked on construction with the store rule (a finite number in
    [-1, 1]); an invalid threshold raises `ValueError` before any query runs.

    `sync()` (or `verify()` for a reopened persistent store) must succeed before
    `retrieve` answers. Every query first checks that the index snapshot fingerprint still
    equals the synchronized one; if trusted code changed the index (update, delete, block,
    relabel) without a new sync, retrieval is unavailable instead of stale.

    A lock serializes sync and retrieval inside one process. There is no cross-process
    guarantee.
    """

    def __init__(
        self,
        index: DocumentIndex,
        store: VectorStore,
        embedder: Embedder,
        *,
        min_score: float = DEFAULT_MIN_SCORE,
        text_resolver: TextResolver = _chunk_text,
    ) -> None:
        check_compatible(store.spec, embedder.spec)
        self._index = index
        self._store = store
        self._embedder = embedder
        self._min_score = check_min_score(min_score)  # the same rule as every store
        self._text_resolver = text_resolver
        self._ready: _Ready | None = None
        self._lock = threading.RLock()

    @property
    def index(self) -> DocumentIndex:
        """The authoritative index. Only trusted indexing code may change it."""
        return self._index

    @property
    def store(self) -> VectorStore:
        return self._store

    @property
    def embedder(self) -> Embedder:
        return self._embedder

    @property
    def min_score(self) -> float:
        return self._min_score

    @property
    def is_ready(self) -> bool:
        with self._lock:
            try:
                self._check_fresh()
            except RetrievalUnavailableError:
                return False
            return True

    def sync(self) -> SyncReport:
        """Trusted: rebuild the projection from the index. Raises `SyncError`."""
        with self._lock:
            self._ready = None
            report, projection = sync_vector_store(self._index, self._store, self._embedder)
            self._ready = _Ready(report.source_fingerprint, projection)
            return report

    def verify(self) -> None:
        """Trusted: accept an existing (for example reopened) store only if its marker and
        every row match the current index. Saved metadata alone is not trusted."""
        with self._lock:
            self._ready = None
            marker = self._store.marker()
            fingerprint = self._index.snapshot().fingerprint()
            if marker is None:
                raise RetrievalUnavailableError("not_synced")
            if marker.embedding_spec != self._embedder.spec.identity:
                raise RetrievalUnavailableError("spec_mismatch")
            if marker.source_fingerprint != fingerprint:
                raise RetrievalUnavailableError("stale_index")
            try:
                expected = expected_projection(self._index, self._embedder)
                problems = projection_problems(self._store, expected)
            except (EmbeddingError, VectorStoreError):
                raise RetrievalUnavailableError("backend_inconsistent") from None
            if problems or marker.record_count != len(expected):
                raise RetrievalUnavailableError("backend_inconsistent")
            self._ready = _Ready(fingerprint, expected)

    def retrieve(
        self, query: str, scope: AccessScope, top_k: int = DEFAULT_TOP_K
    ) -> RetrievalResult:
        """Ranked, metadata-only hits for a trusted scope, or `no_evidence`.

        Raises `InvalidQueryError` for a blank or oversized query, `ValueError` for a bad
        top_k, and `RetrievalUnavailableError` when the index is stale or the backend broke
        the contract.
        """
        hits, _ = self._search(query, scope, top_k)
        return self._result(hits, top_k)

    def retrieve_context(
        self, query: str, scope: AccessScope, top_k: int = DEFAULT_TOP_K
    ) -> tuple[RetrievalResult, tuple[ResolvedContext, ...]]:
        """`retrieve`, then the text of each permitted hit through the text resolver.

        The resolver is called only after every candidate passed its checks, and only for
        chunks in the scope's current allowlist. Text is labeled untrusted data.
        """
        hits, chunks = self._search(query, scope, top_k)
        context = tuple(
            ResolvedContext(
                chunk_id=hit.chunk_id,
                source_locator=hit.source_locator,
                score=hit.score,
                text=self._text_resolver(chunks[hit.chunk_id]),
            )
            for hit in hits
        )
        return self._result(hits, top_k), context

    # --- internals -----------------------------------------------------------------------

    def _result(self, hits: tuple[SearchHit, ...], top_k: int) -> RetrievalResult:
        spec = self._embedder.spec
        return RetrievalResult(
            status="ok" if hits else "no_evidence",
            hits=hits,
            embedding_model=spec.model_id,
            embedding_revision=spec.revision,
            embedding_spec=spec.identity,
            mode=self._embedder.mode,
            backend=self._store.backend,
            search=self._store.search_kind,
            top_k=top_k,
            min_score=self._min_score,
        )

    def _check_fresh(self) -> _Ready:
        ready = self._ready
        if ready is None:
            raise RetrievalUnavailableError("not_synced")
        if self._index.snapshot().fingerprint() != ready.fingerprint:
            raise RetrievalUnavailableError("stale_index")
        try:
            marker = self._store.marker()
        except Exception:
            raise RetrievalUnavailableError("backend_error") from None
        if marker is None or marker.source_fingerprint != ready.fingerprint:
            raise RetrievalUnavailableError("stale_index")
        if marker.embedding_spec != self._embedder.spec.identity:
            raise RetrievalUnavailableError("spec_mismatch")
        return ready

    def _search(
        self, query: str, scope: AccessScope, top_k: int
    ) -> tuple[tuple[SearchHit, ...], dict[str, Chunk]]:
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= MAX_TOP_K:
            raise ValueError(f"top_k must be an integer between 1 and {MAX_TOP_K}")
        if not isinstance(scope, AccessScope):
            raise TypeError("scope must be a trusted AccessScope")
        with self._lock:
            ready = self._check_fresh()
            query_embedding = self._embedder.embed_query(query)  # InvalidQueryError
            if query_embedding.spec_identity != self._store.spec.identity:
                raise RetrievalUnavailableError("spec_mismatch")
            allowed = {chunk.chunk_id: chunk for chunk in visible_chunks(self._index, scope)}
            if not allowed:
                self._log(scope, "no_evidence", 0)
                return (), {}
            vector = query_embedding.vector
            complete_checks: list[int] = []

            def validate_complete(batch: tuple[VectorCandidate, ...]) -> None:
                # Runs inside the store on the complete scoped result, before the threshold:
                # a below-threshold candidate gets the same authoritative checks.
                complete_checks.append(len(batch))
                self._checked(batch, allowed, ready, scope, vector)

            try:
                candidates = self._store.query(
                    vector,
                    scope=scope,
                    eligible_chunk_ids=frozenset(allowed),
                    top_k=top_k,
                    min_score=self._min_score,
                    validate=validate_complete,
                )
            except BackendResultError:
                self._log(scope, "backend_inconsistent", 0)
                raise RetrievalUnavailableError("backend_inconsistent") from None
            except VectorStoreError:
                self._log(scope, "backend_error", 0)
                raise RetrievalUnavailableError("backend_error") from None
            if len(complete_checks) != 1:
                # A store that skipped the complete-result check is not trusted.
                self._log(scope, "backend_inconsistent", 0)
                raise RetrievalUnavailableError("backend_inconsistent")
            # The returned candidates are checked again: the store must not add or alter any.
            scored = self._checked(candidates, allowed, ready, scope, vector)
            if self._index.snapshot().fingerprint() != ready.fingerprint:
                raise RetrievalUnavailableError("stale_index")
        kept = sorted(
            ((score, chunk_id) for score, chunk_id in scored if score >= self._min_score),
            key=lambda item: (-item[0], item[1]),
        )[:top_k]
        hits = tuple(
            _hit(position, allowed[chunk_id], score)
            for position, (score, chunk_id) in enumerate(kept, start=1)
        )
        self._log(scope, "ok" if hits else "no_evidence", len(hits))
        return hits, {hit.chunk_id: allowed[hit.chunk_id] for hit in hits}

    def _checked(
        self,
        candidates: tuple[VectorCandidate, ...],
        allowed: Mapping[str, Chunk],
        ready: _Ready,
        scope: AccessScope,
        query_vector: tuple[float, ...],
    ) -> list[tuple[float, str]]:
        """Every candidate must be allowed, unique, match the projection and its score.
        One failure rejects the whole batch before any text or hit exists.

        The service does not rely on the backend having built a valid `VectorCandidate`: the
        type and the score are checked again here. A score must be a finite real number
        inside [-1, 1] (within `SCORE_TOLERANCE`) before it is compared with the exact
        cosine, because NaN passes a tolerance comparison that is written as `> tolerance`.
        """
        if not isinstance(candidates, (tuple, list)):
            self._log(scope, "backend_inconsistent", 0)
            raise RetrievalUnavailableError("backend_inconsistent")
        seen: set[str] = set()
        scored: list[tuple[float, str]] = []
        for candidate in candidates:
            if (
                not isinstance(candidate, VectorCandidate)
                or not isinstance(candidate.metadata, RecordMetadata)
                or not is_valid_similarity(candidate.similarity)
            ):
                self._log(scope, "backend_inconsistent", 0)
                raise RetrievalUnavailableError("backend_inconsistent")
            chunk_id = candidate.chunk_id
            expected = ready.projection.get(chunk_id)
            meta = candidate.metadata
            if (
                chunk_id not in allowed
                or chunk_id in seen
                or expected is None
                or meta != expected.metadata
                or meta.tenant_id not in scope.tenant_ids
                or meta.access_label not in scope.access_labels
            ):
                # Neither the ID nor the metadata is logged: it may be out of scope.
                self._log(scope, "backend_inconsistent", 0)
                raise RetrievalUnavailableError("backend_inconsistent")
            seen.add(chunk_id)
            exact = cosine_similarity(query_vector, expected.vector)
            if not abs(exact - candidate.similarity) <= SCORE_TOLERANCE:
                self._log(scope, "backend_inconsistent", 0)
                raise RetrievalUnavailableError("backend_inconsistent")
            scored.append((exact, chunk_id))
        return scored

    @staticmethod
    def _log(scope: AccessScope, outcome: str, hits: int) -> None:
        _LOG.info("retrieve principal=%s outcome=%s hits=%d", scope.principal_id, outcome, hits)


def _hit(rank: int, chunk: Chunk, score: float) -> SearchHit:
    locator = chunk.locator
    return SearchHit(
        rank=rank,
        chunk_id=chunk.chunk_id,
        source_id=locator.source_uri,
        source_locator=locator.uri,
        score=score,
        metadata=HitMetadata(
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
        ),
    )


def lexical_search(
    index: DocumentIndex, scope: AccessScope, query: str, top_k: int = DEFAULT_TOP_K
) -> tuple[LexicalHit, ...]:
    """The Week 05 keyword baseline for the same scope, without its text.

    Scores are counts of distinct shared terms (an integer >= 1); any positive overlap
    qualifies. This is not BM25 and not comparable with a cosine.
    """
    if not isinstance(query, str) or not query.strip():
        raise InvalidQueryError("query must not be blank")
    allowed = {chunk.chunk_id: chunk for chunk in visible_chunks(index, scope)}
    return tuple(
        LexicalHit(
            chunk_id=item.chunk_id,
            source_id=allowed[item.chunk_id].locator.source_uri,
            source_locator=item.source,
            score=item.score,
        )
        for item in keyword_context(index, scope, query, top_k)
    )


# --- fixture wiring ----------------------------------------------------------------------


def load_policy_index(policy_dir: Path = DEFAULT_POLICY_DIR) -> DocumentIndex:
    """Trusted: reconcile the committed Week 05 manifest into a structural-400 index.

    Raises `IngestionError` for an invalid manifest and `SyncError` when any document fails
    or the index invariants do not hold, so a partial corpus is never served.
    """
    manifest = load_manifest(policy_dir / "manifest.json")
    index = DocumentIndex()
    report = index.reconcile(manifest, policy_dir)
    if report.failures:
        raise SyncError(f"{len(report.failures)} manifest documents failed ingestion")
    if index.check_invariants():
        raise SyncError("the authoritative index failed its invariant check")
    return index


def build_fixture_service(
    policy_dir: Path = DEFAULT_POLICY_DIR,
    vectors_path: Path = DEFAULT_VECTORS_PATH,
    store: VectorStore | None = None,
) -> RetrievalService:
    """The default offline service: Week 05 fixtures, fixed vectors, exact in-memory store,
    synchronized once. Raises `FixtureError`, `IngestionError` or `SyncError`."""
    index = load_policy_index(policy_dir)
    embedder = FixedVectorEmbedder.from_fixture(vectors_path)
    service = RetrievalService(index, store or InMemoryVectorStore(embedder.spec), embedder)
    service.sync()
    return service
