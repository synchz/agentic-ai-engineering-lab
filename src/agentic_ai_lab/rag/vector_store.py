"""Week 06 D02: metadata-only vector stores with scoped queries.

A vector store is a derived index. It holds one `VectorRecord` per chunk: the vector, the
chunk ID and scalar metadata copied from the authoritative Week 05 chunk (tenant, document,
version, access label, hashes, source locator, offsets and the embedding spec identity). It
never holds chunk text, titles or headings, and it is never the source of document identity
or permissions: the Week 05 `DocumentIndex` is.

Two backends share the `VectorStore` contract:

- `InMemoryVectorStore`: exact nearest-neighbor search (it scores every eligible record with
  the Week 03 cosine). The default for tests and the demo; nothing is written to disk.
- `ChromaVectorStore`: a local persistent Chroma collection (optional extra
  `uv sync --locked --extra chroma`). Chroma uses an HNSW graph, an approximate
  nearest-neighbor index. `chromadb` is imported only when a Chroma store is opened.

`query` always takes a trusted `AccessScope` and the set of chunk IDs the service has
already derived from the authoritative index. Both are applied inside the backend before any
candidate is materialized: the in-memory store filters before scoring, and Chroma receives an
ID allowlist plus a tenant and access label `where` filter. There is no unscoped query
method. An empty eligible set returns no candidates without searching at all.

A store also keeps a `StoreMarker`: which embedding spec and which Week 05 snapshot
fingerprint its rows were synchronized from. Only a complete, verified sync writes a ready
marker (see `rag.retrieval.sync_vector_store`).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any, Final, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from agentic_ai_lab.models.similarity import cosine_similarity
from agentic_ai_lab.rag.access import MAX_TOP_K, AccessScope
from agentic_ai_lab.rag.documents import (
    AccessLabel,
    Chunk,
    ContentHash,
    DocumentId,
    StrategyId,
    TenantId,
    Version,
)
from agentic_ai_lab.rag.embeddings import (
    Embedding,
    EmbeddingSpec,
    InvalidVectorError,
    Vector,
    validate_vector,
)

_STRICT = ConfigDict(strict=True, extra="forbid", frozen=True)

MARKER_VERSION: Final = "vector-store-marker-v1"
DEFAULT_COLLECTION: Final = "week06-policy-chunks"
SCORE_TOLERANCE: Final = 1e-5
"""Largest accepted difference between a backend similarity and the exact Week 03 cosine of
the same vectors. Chroma stores float32 numbers, so its scores differ in the last digits."""

SearchKind = Literal["exact", "approximate"]


def _as_float(value: object) -> float | None:
    """`value` as a float when it is a real number (bools excluded), else None.

    An integer too large for a float (for example `10**400`) raises `OverflowError` in
    `float()` and in `math.isfinite()`; it is reported as None here, so every caller turns
    it into its own typed validation error instead of an unexpected exception.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        return float(value)
    except OverflowError:
        return None


def is_valid_similarity(value: object) -> bool:
    """True for a real, finite number inside [-1, 1] widened by `SCORE_TOLERANCE`.

    NaN fails every comparison, so a plain tolerance comparison alone would let it through;
    finiteness is therefore checked explicitly. Bools are rejected even though Python treats
    them as integers, and an integer too large for a float is rejected instead of raising
    `OverflowError`.
    """
    number = _as_float(value)
    if number is None:
        return False
    return math.isfinite(number) and -1.0 - SCORE_TOLERANCE <= number <= 1.0 + SCORE_TOLERANCE


def check_min_score(min_score: object) -> float:
    """The threshold rule shared by every store and the retrieval service: a finite number
    in [-1, 1]. Raises `ValueError`, also for an integer too large for a float."""
    if isinstance(min_score, bool) or not isinstance(min_score, (int, float)):
        raise ValueError("min_score must be a number")
    number = _as_float(min_score)
    if number is None or not math.isfinite(number) or not -1.0 <= number <= 1.0:
        raise ValueError("min_score must be a finite number between -1 and 1")
    return number


class VectorStoreError(Exception):
    """Base class. `code` is stable; messages never contain chunk text or forbidden IDs."""

    code: str = "vector_store_error"


class RecordValidationError(VectorStoreError):
    """A batch has a duplicate ID, a wrong spec identity or an invalid vector. Nothing from
    the batch was written."""

    code = "invalid_record"


class CollectionSpecMismatchError(VectorStoreError):
    """A persistent collection was created for another embedding spec or metric. The store
    refuses to open it; it never resets or mixes rows silently."""

    code = "collection_spec_mismatch"


class BackendResultError(VectorStoreError):
    """The backend returned something outside the contract (bad metadata, an invalid score,
    a duplicate ID). Callers treat this as unavailable, never as a partial result."""

    code = "backend_result_invalid"


class ChromaNotInstalledError(VectorStoreError):
    """The optional `chroma` extra is not installed."""

    code = "chroma_not_installed"

    def __init__(self) -> None:
        super().__init__(
            "the Chroma store needs the optional extra: run `uv sync --locked --extra chroma` "
            "and use `uv run --locked --extra chroma ...`"
        )


class RecordMetadata(BaseModel):
    """Scalar metadata copied from one authoritative chunk. No text, no title, no heading.

    `page` is omitted from Chroma metadata when it is None (Chroma metadata values are
    scalars), and read back as None when the key is absent.
    """

    model_config = _STRICT

    chunk_id: Annotated[str, Field(min_length=1, max_length=200)]
    embedding_spec: Annotated[str, Field(min_length=1, max_length=120)]
    tenant_id: TenantId
    document_id: DocumentId
    version: Version
    access_label: AccessLabel
    strategy: StrategyId
    content_hash: ContentHash
    document_content_hash: ContentHash
    source_id: str
    source_locator: str
    section_index: Annotated[int, Field(ge=1)]
    page: Annotated[int, Field(ge=1)] | None = None
    char_start: Annotated[int, Field(ge=0)]
    char_end: Annotated[int, Field(ge=1)]

    @classmethod
    def from_chunk(cls, chunk: Chunk, spec: EmbeddingSpec) -> RecordMetadata:
        locator = chunk.locator
        return cls(
            chunk_id=chunk.chunk_id,
            embedding_spec=spec.identity,
            tenant_id=chunk.tenant_id,
            document_id=chunk.document_id,
            version=chunk.version,
            access_label=chunk.metadata.access_label,
            strategy=chunk.strategy,
            content_hash=chunk.content_hash,
            document_content_hash=chunk.document_content_hash,
            source_id=locator.source_uri,
            source_locator=locator.uri,
            section_index=locator.section_index,
            page=locator.page,
            char_start=locator.char_start,
            char_end=locator.char_end,
        )

    def scalars(self) -> dict[str, str | int]:
        """Flat scalar metadata for a backend: None values are left out."""
        return {key: value for key, value in self.model_dump().items() if value is not None}


class VectorRecord(BaseModel):
    """One stored vector and its metadata. The vector is validated on construction."""

    model_config = _STRICT

    metadata: RecordMetadata
    vector: tuple[float, ...]

    @property
    def chunk_id(self) -> str:
        return self.metadata.chunk_id

    @classmethod
    def from_chunk(cls, chunk: Chunk, embedding: Embedding, spec: EmbeddingSpec) -> VectorRecord:
        if embedding.kind != "document" or embedding.spec_identity != spec.identity:
            raise RecordValidationError("the embedding does not belong to this spec")
        return cls(metadata=RecordMetadata.from_chunk(chunk, spec), vector=embedding.vector)


class VectorCandidate(BaseModel):
    """A record the backend found for a scoped query: metadata and similarity, no text and
    no vector. `similarity` is a cosine (higher is closer), not a probability."""

    model_config = _STRICT

    metadata: RecordMetadata
    similarity: float

    @field_validator("similarity")
    @classmethod
    def _finite_cosine(cls, value: float) -> float:
        if not is_valid_similarity(value):
            raise ValueError("similarity must be a finite cosine in [-1, 1]")
        return value

    @property
    def chunk_id(self) -> str:
        return self.metadata.chunk_id


class StoreMarker(BaseModel):
    """What the stored rows were synchronized from. Written only after a complete sync."""

    model_config = _STRICT

    marker_version: Literal["vector-store-marker-v1"] = MARKER_VERSION
    embedding_spec: str
    source_fingerprint: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    record_count: Annotated[int, Field(ge=0)]


CandidateCheck = Callable[[tuple[VectorCandidate, ...]], None]
"""A caller-supplied check of a complete scoped result. It raises to reject the whole
result; the store then returns nothing."""


class VectorStore(Protocol):
    """The shared contract of the exact and the Chroma store."""

    @property
    def spec(self) -> EmbeddingSpec: ...

    @property
    def backend(self) -> str: ...

    @property
    def search_kind(self) -> SearchKind: ...

    def upsert(self, records: Sequence[VectorRecord]) -> int: ...

    def delete(self, chunk_ids: Iterable[str]) -> int: ...

    def ids(self) -> frozenset[str]: ...

    def records(self) -> dict[str, VectorRecord]: ...

    def marker(self) -> StoreMarker | None: ...

    def set_marker(self, marker: StoreMarker | None) -> None: ...

    def query(
        self,
        query_vector: Vector,
        *,
        scope: AccessScope,
        eligible_chunk_ids: frozenset[str],
        top_k: int,
        min_score: float,
        validate: CandidateCheck | None = None,
    ) -> tuple[VectorCandidate, ...]:
        """Candidates among `eligible_chunk_ids` inside `scope` with similarity >= min_score,
        ordered by descending similarity then chunk ID. The exact store returns at most
        `top_k`; an approximate store may return every qualifying eligible candidate
        (never one outside the allowlist or scope) so that the service can settle float32
        near ties with the exact cosine before it applies `top_k`.

        When `validate` is given, the store calls it exactly once per search with the
        complete scoped result (every in-scope eligible candidate it found, before
        `min_score` and `top_k` are applied). If it raises, the exception propagates and no
        candidate is returned. The retrieval service uses it for the authoritative metadata
        and exact cosine checks, so a candidate below the threshold cannot escape them."""
        ...


def check_query_arguments(
    spec: EmbeddingSpec, query_vector: Vector, top_k: int, min_score: float
) -> Vector:
    """Shared argument checks: a valid vector of the store's dimension, top_k 1 to 10 and a
    finite threshold in [-1, 1]."""
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(f"top_k must be an integer between 1 and {MAX_TOP_K}")
    check_min_score(min_score)
    return validate_vector(query_vector, spec.dimension, "query vector")


def validate_batch(spec: EmbeddingSpec, records: Sequence[VectorRecord]) -> None:
    """Check a whole batch before anything is written."""
    seen: set[str] = set()
    for record in records:
        if not isinstance(record, VectorRecord):
            raise RecordValidationError("records must be VectorRecord objects")
        if record.chunk_id in seen:
            raise RecordValidationError("a batch must not repeat a chunk ID")
        seen.add(record.chunk_id)
        if record.metadata.embedding_spec != spec.identity:
            raise RecordValidationError("a record belongs to another embedding spec")
        try:
            validate_vector(record.vector, spec.dimension, "record vector")
        except InvalidVectorError as err:
            raise RecordValidationError(str(err)) from None


def rank(candidates: Iterable[VectorCandidate], top_k: int) -> tuple[VectorCandidate, ...]:
    """Descending similarity, then ascending chunk ID, then the first `top_k`."""
    ordered = sorted(candidates, key=lambda c: (-c.similarity, c.chunk_id))
    return tuple(ordered[:top_k])


class InMemoryVectorStore:
    """Exact kNN in a Python dict. Not durable: a new instance starts empty."""

    def __init__(self, spec: EmbeddingSpec) -> None:
        self._spec = spec
        self._records: dict[str, VectorRecord] = {}
        self._marker: StoreMarker | None = None
        self.searches = 0
        """How many backend searches ran (an empty eligible set does not search)."""
        self.scored = 0
        """How many records were scored in total; only eligible, in-scope records count."""

    @property
    def spec(self) -> EmbeddingSpec:
        return self._spec

    @property
    def backend(self) -> str:
        return "in-memory-exact"

    @property
    def search_kind(self) -> SearchKind:
        return "exact"

    def upsert(self, records: Sequence[VectorRecord]) -> int:
        """Insert or replace by chunk ID. Returns how many rows were new or changed."""
        validate_batch(self._spec, records)
        changed = 0
        for record in records:
            if self._records.get(record.chunk_id) != record:
                changed += 1
            self._records[record.chunk_id] = record
        return changed

    def delete(self, chunk_ids: Iterable[str]) -> int:
        """Remove rows by ID. Unknown IDs are ignored (idempotent). Returns rows removed."""
        removed = 0
        for chunk_id in set(chunk_ids):
            if self._records.pop(chunk_id, None) is not None:
                removed += 1
        return removed

    def ids(self) -> frozenset[str]:
        return frozenset(self._records)

    def records(self) -> dict[str, VectorRecord]:
        """Every stored record, for trusted synchronization and verification only."""
        return dict(self._records)

    def marker(self) -> StoreMarker | None:
        return self._marker

    def set_marker(self, marker: StoreMarker | None) -> None:
        self._marker = marker

    def query(
        self,
        query_vector: Vector,
        *,
        scope: AccessScope,
        eligible_chunk_ids: frozenset[str],
        top_k: int,
        min_score: float,
        validate: CandidateCheck | None = None,
    ) -> tuple[VectorCandidate, ...]:
        vector = check_query_arguments(self._spec, query_vector, top_k, min_score)
        threshold = check_min_score(min_score)
        if not eligible_chunk_ids:
            return ()
        self.searches += 1
        candidates: list[VectorCandidate] = []
        # Filter first: a record outside the allowlist or the scope is never scored.
        for chunk_id in sorted(eligible_chunk_ids):
            record = self._records.get(chunk_id)
            if record is None:
                continue
            meta = record.metadata
            if (
                meta.tenant_id not in scope.tenant_ids
                or meta.access_label not in scope.access_labels
            ):
                continue
            if meta.embedding_spec != self._spec.identity:
                continue
            self.scored += 1
            score = cosine_similarity(vector, record.vector)
            candidates.append(VectorCandidate(metadata=meta, similarity=score))
        # The complete scoped result is checked before the threshold and top_k are applied.
        if validate is not None:
            validate(tuple(candidates))
        return rank((c for c in candidates if c.similarity >= threshold), top_k)


# --- Chroma ------------------------------------------------------------------------------

_SPEC_KEY: Final = "lab_embedding_spec"
_SPEC_FINGERPRINT_KEY: Final = "lab_embedding_spec_sha256"
_MARKER_KEY: Final = "lab_marker_status"
_SOURCE_KEY: Final = "lab_source_fingerprint"
_COUNT_KEY: Final = "lab_record_count"
_SCHEMA_KEY: Final = "lab_store_schema"
_SCHEMA: Final = "week06-metadata-only-v1"
_PAGE_SIZE: Final = 500


def require_chroma() -> None:
    """Raise `ChromaNotInstalledError` unless the optional extra is importable."""
    _import_chromadb()


def _import_chromadb() -> Any:
    try:
        import chromadb
        from chromadb.config import Settings
    except ImportError:
        raise ChromaNotInstalledError() from None
    return chromadb, Settings


class ChromaVectorStore:
    """A local persistent Chroma collection with supplied vectors and metadata only.

    - `PersistentClient` on a local path only; `anonymized_telemetry=False`,
      `allow_reset=False`.
    - The collection is created with `embedding_function=None` and the HNSW space `cosine`,
      so Chroma never downloads or runs an embedding model; vectors are always supplied.
    - Documents (text) are never written and never requested (`include` names only
      `metadatas` and `distances`).
    - Chroma reports cosine distance `1 - cosine`; `similarity = 1 - distance` is checked to
      be finite and inside [-1, 1] within `SCORE_TOLERANCE`.
    - A query result is validated as a whole before the threshold is applied: its shape
      (one inner list each for ids, metadatas and distances, of equal length, no documents
      or vectors), and for every row a unique ID inside the eligible set, metadata of that
      ID, this store's embedding spec and the requested tenants and access labels, and a
      valid distance. Any violation raises `BackendResultError` and nothing is returned.
    - The caller's `validate` check then receives every row of that complete result, still
      before the threshold, so the retrieval service compares each row (also one below the
      threshold) with the authoritative projection and the exact cosine.

    Open with `ChromaVectorStore.open(path, spec)` and `close()` when done. Reopening an
    existing collection checks the stored spec and metric; a mismatch raises
    `CollectionSpecMismatchError` and nothing is reset.
    """

    def __init__(self, client: Any, collection: Any, spec: EmbeddingSpec, path: Path) -> None:
        self._client = client
        self._collection = collection
        self._spec = spec
        self._path = path
        self.searches = 0
        self.last_query: dict[str, Any] | None = None
        """The arguments of the last Chroma `query` call (for tests and the demo)."""

    @classmethod
    def open(
        cls, path: Path, spec: EmbeddingSpec, collection_name: str = DEFAULT_COLLECTION
    ) -> ChromaVectorStore:
        chromadb, settings_cls = _import_chromadb()
        settings = settings_cls(anonymized_telemetry=False, allow_reset=False, is_persistent=True)
        client = chromadb.PersistentClient(path=str(path), settings=settings)
        try:
            names = {getattr(c, "name", c) for c in client.list_collections()}
            if collection_name in names:
                collection = client.get_collection(collection_name, embedding_function=None)
                _check_collection(collection, spec)
            else:
                collection = client.create_collection(
                    collection_name,
                    embedding_function=None,
                    configuration={"hnsw": {"space": "cosine"}},
                    metadata=_collection_metadata(spec, None),
                )
                _check_collection(collection, spec)
        except BaseException:
            client.close()
            raise
        return cls(client, collection, spec, path)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> ChromaVectorStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @property
    def spec(self) -> EmbeddingSpec:
        return self._spec

    @property
    def backend(self) -> str:
        return "chroma-persistent-hnsw"

    @property
    def search_kind(self) -> SearchKind:
        return "approximate"

    @property
    def path(self) -> Path:
        return self._path

    def upsert(self, records: Sequence[VectorRecord]) -> int:
        validate_batch(self._spec, records)
        if not records:
            return 0
        existing = self.records()
        changed = sum(1 for r in records if not _same_record(existing.get(r.chunk_id), r))
        self._collection.upsert(
            ids=[r.chunk_id for r in records],
            embeddings=[list(r.vector) for r in records],
            metadatas=[r.metadata.scalars() for r in records],
        )
        return changed

    def delete(self, chunk_ids: Iterable[str]) -> int:
        wanted = sorted(set(chunk_ids))
        if not wanted:
            return 0
        present = sorted(self.ids().intersection(wanted))
        if present:
            self._collection.delete(ids=present)
        return len(present)

    def ids(self) -> frozenset[str]:
        return frozenset(self._get_all(include=[])["ids"])

    def records(self) -> dict[str, VectorRecord]:
        """Every stored row with its vector, for trusted synchronization and verification.

        Every row is checked before anything is returned: a string ID that matches its
        metadata, no repeated ID, metadata of this store's embedding spec and a valid vector
        of the spec's dimension. Any malformed row raises `BackendResultError`; no partial
        mapping is returned.
        """
        result = self._get_all(include=["embeddings", "metadatas"])
        ids, vectors, metadatas = result["ids"], result["embeddings"], result["metadatas"]
        if not len(ids) == len(vectors) == len(metadatas):
            raise BackendResultError("the backend returned rows of inconsistent length")
        records: dict[str, VectorRecord] = {}
        for chunk_id, vector, raw in zip(ids, vectors, metadatas, strict=True):
            if not isinstance(chunk_id, str) or chunk_id in records:
                raise BackendResultError("a stored row has an invalid or repeated ID")
            metadata = _parse_metadata(raw)
            if metadata.chunk_id != chunk_id or metadata.embedding_spec != self._spec.identity:
                raise BackendResultError("a stored row has inconsistent metadata")
            try:
                checked = validate_vector(_as_list(vector), self._spec.dimension, "stored vector")
            except InvalidVectorError:
                raise BackendResultError("a stored row has an invalid vector") from None
            records[chunk_id] = VectorRecord(metadata=metadata, vector=checked)
        return records

    def stored_document_count(self) -> int:
        """How many rows hold document text. Always 0 here; an audit check for tests."""
        documents = self._get_all(include=["documents"])["documents"]
        return sum(1 for document in documents if document is not None)

    def marker(self) -> StoreMarker | None:
        metadata = self._collection.metadata or {}
        if metadata.get(_MARKER_KEY) != "ready":
            return None
        try:
            return StoreMarker(
                embedding_spec=metadata[_SPEC_KEY],
                source_fingerprint=metadata[_SOURCE_KEY],
                record_count=metadata[_COUNT_KEY],
            )
        except (KeyError, ValidationError):
            return None

    def set_marker(self, marker: StoreMarker | None) -> None:
        self._collection.modify(metadata=_collection_metadata(self._spec, marker))

    def query(
        self,
        query_vector: Vector,
        *,
        scope: AccessScope,
        eligible_chunk_ids: frozenset[str],
        top_k: int,
        min_score: float,
        validate: CandidateCheck | None = None,
    ) -> tuple[VectorCandidate, ...]:
        vector = check_query_arguments(self._spec, query_vector, top_k, min_score)
        threshold = check_min_score(min_score)
        if not eligible_chunk_ids:
            return ()
        allowed = sorted(eligible_chunk_ids)
        where = {
            "$and": [
                {"tenant_id": {"$in": list(scope.tenant_ids)}},
                {"access_label": {"$in": list(scope.access_labels)}},
                {"embedding_spec": {"$eq": self._spec.identity}},
            ]
        }
        # The whole eligible set is requested so that, on this tiny corpus, the service can
        # apply the threshold and the canonical order itself. HNSW is still approximate.
        arguments: dict[str, Any] = {
            "query_embeddings": [list(vector)],
            "ids": allowed,
            "where": where,
            "n_results": len(allowed),
            "include": ["metadatas", "distances"],
        }
        self.last_query = arguments
        self.searches += 1
        try:
            result = self._collection.query(**arguments)
        except Exception as err:
            raise BackendResultError(f"the Chroma query failed ({type(err).__name__})") from None
        rows = _query_rows(result)
        if len(rows) > len(allowed):
            raise BackendResultError("the backend returned more rows than were requested")
        # The complete batch is validated before the threshold is applied: one row outside
        # the contract rejects the whole result, even a row that would be filtered out.
        candidates: list[VectorCandidate] = []
        seen: set[str] = set()
        for chunk_id, raw, distance in rows:
            if not isinstance(chunk_id, str) or chunk_id in seen:
                raise BackendResultError("the backend returned an invalid or duplicate ID")
            seen.add(chunk_id)
            if chunk_id not in eligible_chunk_ids:
                raise BackendResultError("the backend returned a candidate outside the allowlist")
            metadata = _parse_metadata(raw)
            if (
                metadata.chunk_id != chunk_id
                or metadata.embedding_spec != self._spec.identity
                or metadata.tenant_id not in scope.tenant_ids
                or metadata.access_label not in scope.access_labels
            ):
                raise BackendResultError("a candidate is inconsistent with the requested scope")
            similarity = _similarity_from_distance(distance)
            candidates.append(VectorCandidate(metadata=metadata, similarity=similarity))
        # The caller's check (in retrieval: authoritative metadata and the exact cosine)
        # also sees the complete scoped result, including rows below the threshold.
        if validate is not None:
            validate(tuple(candidates))
        # Keep candidates within float32 tolerance of the threshold; the service makes the
        # final inclusive decision with the exact cosine. Every qualifying candidate is
        # returned, ordered: float32 scores cannot settle near ties, so the service applies
        # the exact cosine, the canonical order and top_k.
        kept = [c for c in candidates if c.similarity >= threshold - SCORE_TOLERANCE]
        return rank(kept, len(kept))

    def _get_all(self, include: list[str]) -> dict[str, list[Any]]:
        merged: dict[str, list[Any]] = {
            "ids": [],
            "embeddings": [],
            "metadatas": [],
            "documents": [],
        }
        offset = 0
        while True:
            try:
                page = self._collection.get(include=include, limit=_PAGE_SIZE, offset=offset)
            except Exception as err:
                raise BackendResultError(f"the Chroma read failed ({type(err).__name__})") from None
            if not isinstance(page, Mapping):
                raise BackendResultError("the backend returned a malformed page")
            page_ids = _as_list(page.get("ids"))
            if page_ids is None:
                raise BackendResultError("the backend returned a page without IDs")
            merged["ids"] += page_ids
            for key in include:
                values = _as_list(page.get(key))
                if values is None or len(values) != len(page_ids):
                    raise BackendResultError("the backend returned a malformed page")
                merged[key] += values
            if len(page_ids) < _PAGE_SIZE:
                return merged
            offset += _PAGE_SIZE


def _collection_metadata(spec: EmbeddingSpec, marker: StoreMarker | None) -> dict[str, str | int]:
    metadata: dict[str, str | int] = {
        _SCHEMA_KEY: _SCHEMA,
        _SPEC_KEY: spec.identity,
        _SPEC_FINGERPRINT_KEY: spec.fingerprint(),
        _MARKER_KEY: "ready" if marker is not None else "not_ready",
        _SOURCE_KEY: marker.source_fingerprint if marker is not None else "",
        _COUNT_KEY: marker.record_count if marker is not None else 0,
    }
    if marker is not None and marker.embedding_spec != spec.identity:
        raise RecordValidationError("the marker belongs to another embedding spec")
    return metadata


def _check_collection(collection: Any, spec: EmbeddingSpec) -> None:
    metadata: Mapping[str, Any] = collection.metadata or {}
    if (
        metadata.get(_SCHEMA_KEY) != _SCHEMA
        or metadata.get(_SPEC_KEY) != spec.identity
        or metadata.get(_SPEC_FINGERPRINT_KEY) != spec.fingerprint()
    ):
        raise CollectionSpecMismatchError(
            "the collection was created for another embedding spec; use a fresh path or "
            "rebuild it explicitly"
        )
    configuration = getattr(collection, "configuration", None) or {}
    hnsw = configuration.get("hnsw") or {}
    if hnsw.get("space") != "cosine":
        raise CollectionSpecMismatchError("the collection does not use the cosine space")
    if configuration.get("embedding_function") is not None:
        raise CollectionSpecMismatchError("the collection has an embedding function attached")


def _as_list(value: Any) -> list[Any] | None:
    """A list copy of a list, tuple or NumPy array; None for anything else (including None
    and strings), so callers can reject it."""
    if isinstance(value, (list, tuple)):
        return list(value)
    if type(value).__module__ == "numpy" and hasattr(value, "tolist"):
        converted = value.tolist()
        return converted if isinstance(converted, list) else None
    return None


def _query_rows(result: Any) -> list[tuple[Any, Any, Any]]:
    """The (id, metadata, distance) rows of a one-query Chroma result, or
    `BackendResultError` when the structure is not exactly what was requested: a mapping
    with one inner list each for ids, metadatas and distances, all of the same length, and
    no documents or embeddings."""
    if not isinstance(result, Mapping):
        raise BackendResultError("the backend returned a malformed result")
    if result.get("documents") is not None:
        raise BackendResultError("the backend returned document text")
    if result.get("embeddings") is not None:
        raise BackendResultError("the backend returned stored vectors")
    columns: list[list[Any]] = []
    for key in ("ids", "metadatas", "distances"):
        outer = _as_list(result.get(key))
        if outer is None or len(outer) != 1:
            raise BackendResultError("the backend returned a malformed result")
        inner = _as_list(outer[0])
        if inner is None:
            raise BackendResultError("the backend returned a malformed result")
        columns.append(inner)
    ids, metadatas, distances = columns
    if not len(ids) == len(metadatas) == len(distances):
        raise BackendResultError("the backend returned a malformed result")
    return list(zip(ids, metadatas, distances, strict=True))


def _parse_metadata(raw: Any) -> RecordMetadata:
    if not isinstance(raw, Mapping):
        raise BackendResultError("a candidate has no metadata")
    try:
        return RecordMetadata.model_validate(dict(raw))
    except ValidationError:
        raise BackendResultError("a candidate has invalid metadata") from None


def _similarity_from_distance(distance: Any) -> float:
    if isinstance(distance, bool) or not isinstance(distance, (int, float)):
        raise BackendResultError("the backend returned a non-numeric distance")
    number = _as_float(distance)
    if number is None:  # an integer too large for a float
        raise BackendResultError("the backend returned an invalid distance")
    similarity = 1.0 - number
    if not is_valid_similarity(similarity):
        raise BackendResultError("the backend returned an invalid distance")
    return max(-1.0, min(1.0, similarity))


def _same_record(stored: VectorRecord | None, new: VectorRecord) -> bool:
    if stored is None or stored.metadata != new.metadata:
        return False
    return all(
        abs(a - b) <= SCORE_TOLERANCE for a, b in zip(stored.vector, new.vector, strict=True)
    )
