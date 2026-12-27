"""D02: the shared vector store contract, lifecycle sync and real Chroma persistence.

Contract tests run for both backends. The `chroma` cases need the optional extra
(`uv sync --locked --extra chroma`); without it they are skipped with that reason, and the
exact in-memory cases still run. Chroma-only tests below use a temporary directory and a
fresh client for every reopen.
"""

from __future__ import annotations

import copy
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from week06_support import (
    DISPUTE_QUERY,
    ESCALATION_QUERY,
    PAYMENTS_A,
    POLICY_DIR,
    TELLER_A,
    TELLER_B,
    TELLER_C,
    entry,
    replaced,
    respecified,
    twin_corpus,
    variant,
)

from agentic_ai_lab.rag.documents import sha256_digest
from agentic_ai_lab.rag.embeddings import FixedVectorEmbedder, InvalidVectorError
from agentic_ai_lab.rag.ingestion import DocumentIndex
from agentic_ai_lab.rag.retrieval import (
    RetrievalService,
    RetrievalUnavailableError,
    SyncError,
    load_policy_index,
)
from agentic_ai_lab.rag.vector_store import (
    ChromaNotInstalledError,
    InMemoryVectorStore,
    RecordValidationError,
    VectorRecord,
    VectorStore,
    VectorStoreError,
)

try:
    import chromadb  # noqa: F401

    HAS_CHROMA = True
except ImportError:
    HAS_CHROMA = False

# With `embedding_function=None`, Chroma 1.5.9 records the collection's embedding function
# config as type "legacy" and warns each time it loads it, while resolving it to no
# embedding function at all (checked in `ChromaVectorStore.open`). Only that one message is
# ignored.
pytestmark = pytest.mark.filterwarnings(
    "ignore:legacy embedding function config:DeprecationWarning"
)
SKIP_CHROMA = "optional chroma extra not installed: uv sync --locked --extra chroma"
needs_chroma = pytest.mark.skipif(not HAS_CHROMA, reason=SKIP_CHROMA)
BACKENDS = ["memory", pytest.param("chroma", marks=needs_chroma)]
StoreFactory = Callable[..., VectorStore]


@pytest.fixture
def open_store(
    tmp_path: Path, fixed: FixedVectorEmbedder
) -> Iterator[Callable[[str], VectorStore]]:
    opened: list[Any] = []

    def factory(kind: str, path: Path | None = None, spec: Any = None) -> VectorStore:
        if kind == "memory":
            return InMemoryVectorStore(spec or fixed.spec)
        from agentic_ai_lab.rag.vector_store import ChromaVectorStore

        store = ChromaVectorStore.open(path or tmp_path / "chroma", spec or fixed.spec)
        opened.append(store)
        return store

    yield factory
    for store in opened:
        store.close()


def _service(index: DocumentIndex, store: VectorStore, fixed: FixedVectorEmbedder) -> Any:
    return RetrievalService(index, store, fixed)


def _current_ids(index: DocumentIndex) -> set[str]:
    return {
        chunk.chunk_id
        for record in index.records()
        if record.status == "active"
        for chunk in record.chunks
    }


# --- shared contract (both backends) -------------------------------------------------------


@pytest.mark.parametrize("kind", BACKENDS)
def test_sync_projects_current_chunks_without_text(
    kind: str, open_store: StoreFactory, index: DocumentIndex, fixed: FixedVectorEmbedder
) -> None:
    store = open_store(kind)
    service = _service(index, store, fixed)
    report = service.sync()
    assert report.record_count == 50 and report.written == 50 and report.deleted == 0
    assert store.ids() == _current_ids(index)
    marker = store.marker()
    assert marker is not None
    assert marker.source_fingerprint == index.snapshot().fingerprint()
    assert marker.embedding_spec == fixed.spec.identity
    for record in store.records().values():
        fields = set(record.metadata.model_dump())
        assert not fields & {"text", "title", "section_heading", "owner"}
        assert record.metadata.embedding_spec == fixed.spec.identity


@pytest.mark.parametrize("kind", BACKENDS)
def test_repeat_upsert_does_not_duplicate(
    kind: str, open_store: StoreFactory, index: DocumentIndex, fixed: FixedVectorEmbedder
) -> None:
    store = open_store(kind)
    service = _service(index, store, fixed)
    service.sync()
    records = list(store.records().values())
    assert store.upsert(records) == 0
    again = service.sync()
    assert (again.written, again.deleted) == (0, 0)
    assert len(store.ids()) == 50


@pytest.mark.parametrize("kind", BACKENDS)
def test_metadata_change_updates_rows_with_the_same_ids(
    kind: str, open_store: StoreFactory, index: DocumentIndex, fixed: FixedVectorEmbedder
) -> None:
    store = open_store(kind)
    service = _service(index, store, fixed)
    service.sync()
    before = store.ids()
    outcome = index.ingest_file(
        replaced(entry("tenant-a/policy-01"), access_label="restricted"), POLICY_DIR
    )
    assert outcome.action == "metadata_updated"
    report = service.sync()
    assert report.written == 6 and report.deleted == 0
    assert store.ids() == before
    labels = {
        r.metadata.access_label
        for chunk_id, r in store.records().items()
        if chunk_id.startswith("tenant-a/policy-01/")
    }
    assert labels == {"restricted"}


@pytest.mark.parametrize("kind", BACKENDS)
def test_new_version_replaces_old_rows(
    kind: str, open_store: StoreFactory, index: DocumentIndex, fixed: FixedVectorEmbedder
) -> None:
    store = open_store(kind)
    service = _service(index, store, fixed)
    service.sync()
    index.ingest_file(variant("tenant-a-policy-01-v2.md"), POLICY_DIR)
    report = service.sync()
    assert (report.written, report.deleted) == (7, 6)
    ids = store.ids()
    assert not {c for c in ids if c.startswith("tenant-a/policy-01/v1/")}
    assert len({c for c in ids if c.startswith("tenant-a/policy-01/v2/")}) == 7
    assert store.ids() == _current_ids(index)


@pytest.mark.parametrize("kind", BACKENDS)
def test_blocked_and_deleted_documents_leave_the_store(
    kind: str, open_store: StoreFactory, index: DocumentIndex, fixed: FixedVectorEmbedder
) -> None:
    store = open_store(kind)
    service = _service(index, store, fixed)
    service.sync()
    index.block("tenant-a", "policy-02")
    assert service.sync().deleted == 6
    sticky = index.ingest_file(entry("tenant-a/policy-02"), POLICY_DIR)
    assert sticky.action == "unchanged"
    assert service.sync().deleted == 0
    assert not {c for c in store.ids() if c.startswith("tenant-a/policy-02/")}
    index.delete("tenant-b", "policy-03")
    assert service.sync().deleted == 5
    assert store.ids() == _current_ids(index)
    assert store.delete(["tenant-x/unknown/v1/structural-400/0000"]) == 0  # idempotent


@pytest.mark.parametrize("kind", BACKENDS)
def test_stale_rows_are_detected_and_removed(
    kind: str, open_store: StoreFactory, index: DocumentIndex, fixed: FixedVectorEmbedder
) -> None:
    store = open_store(kind)
    service = _service(index, store, fixed)
    service.sync()
    template = next(iter(store.records().values()))
    ghost_meta = template.metadata.model_copy(
        update={"chunk_id": "tenant-a/policy-09/v1/structural-400/0000", "document_id": "policy-09"}
    )
    store.upsert([VectorRecord(metadata=ghost_meta, vector=template.vector)])
    fresh = _service(index, store, fixed)
    with pytest.raises(RetrievalUnavailableError) as caught:
        fresh.verify()
    assert caught.value.reason == "backend_inconsistent"
    assert fresh.sync().deleted == 1
    assert ghost_meta.chunk_id not in store.ids()


@pytest.mark.parametrize("kind", BACKENDS)
def test_query_is_scoped_and_allowlisted_before_results(
    kind: str, open_store: StoreFactory, index: DocumentIndex, fixed: FixedVectorEmbedder
) -> None:
    store = open_store(kind)
    _service(index, store, fixed).sync()
    vector = fixed.embed_query(DISPUTE_QUERY).vector
    everything = frozenset(store.ids())
    as_a = store.query(
        vector, scope=TELLER_A, eligible_chunk_ids=everything, top_k=10, min_score=0.25
    )
    assert as_a and all(c.metadata.tenant_id == "tenant-a" for c in as_a)
    assert all(c.metadata.access_label == "internal" for c in as_a)
    only = frozenset({"tenant-a/policy-01/v1/structural-400/0004"})
    narrowed = store.query(
        vector, scope=TELLER_A, eligible_chunk_ids=only, top_k=10, min_score=0.25
    )
    assert [c.chunk_id for c in narrowed] == sorted(only)
    wrong_tenant = store.query(
        vector,
        scope=TELLER_B,
        eligible_chunk_ids=frozenset(c.chunk_id for c in as_a),
        top_k=10,
        min_score=0.25,
    )
    assert wrong_tenant == ()
    searches = store.searches  # type: ignore[attr-defined]
    empty = store.query(
        vector, scope=TELLER_A, eligible_chunk_ids=frozenset(), top_k=3, min_score=0.25
    )
    assert empty == () and store.searches == searches  # type: ignore[attr-defined]


@pytest.mark.parametrize("kind", BACKENDS)
def test_scores_are_cosines_in_the_expected_direction(
    kind: str, open_store: StoreFactory, index: DocumentIndex, fixed: FixedVectorEmbedder
) -> None:
    store = open_store(kind)
    _service(index, store, fixed).sync()
    target = store.records()["tenant-a/policy-04/v1/structural-400/0001"]
    found = store.query(
        target.vector,
        scope=PAYMENTS_A,
        eligible_chunk_ids=frozenset(store.ids()),
        top_k=1,
        min_score=0.25,
    )
    assert found[0].chunk_id == target.chunk_id
    assert found[0].similarity == pytest.approx(1.0, abs=1e-5)
    reserved = fixed.embed_query("no such topic at all").vector
    none = store.query(
        reserved,
        scope=PAYMENTS_A,
        eligible_chunk_ids=frozenset(store.ids()),
        top_k=3,
        min_score=0.25,
    )
    assert none == ()


@pytest.mark.parametrize("kind", BACKENDS)
def test_invalid_batches_write_nothing(
    kind: str, open_store: StoreFactory, index: DocumentIndex, fixed: FixedVectorEmbedder
) -> None:
    store = open_store(kind)
    _service(index, store, fixed).sync()
    records = list(store.records().values())
    good = records[0]
    other_spec = respecified(fixed.fixture, revision="v2").spec
    wrong_spec = VectorRecord(
        metadata=good.metadata.model_copy(update={"embedding_spec": other_spec.identity}),
        vector=good.vector,
    )
    zero = VectorRecord(metadata=good.metadata, vector=(0.0,) * fixed.spec.dimension)
    short = VectorRecord(metadata=good.metadata, vector=(1.0, 0.0))
    for batch in ([good, good], [records[1], wrong_spec], [records[1], zero], [short]):
        before = store.records()
        with pytest.raises(RecordValidationError):
            store.upsert(batch)
        assert store.records() == before


@pytest.mark.parametrize("kind", BACKENDS)
def test_query_arguments_are_validated(
    kind: str, open_store: StoreFactory, fixed: FixedVectorEmbedder
) -> None:
    store = open_store(kind)
    vector = fixed.embed_query(DISPUTE_QUERY).vector
    ids = frozenset({"tenant-a/policy-01/v1/structural-400/0002"})
    for top_k in (0, 11, True, 2.5):
        with pytest.raises(ValueError, match="top_k"):
            store.query(
                vector,
                scope=TELLER_A,
                eligible_chunk_ids=ids,
                top_k=top_k,  # type: ignore[arg-type]
                min_score=0.25,
            )
    for min_score in (float("nan"), 1.5, True):
        with pytest.raises(ValueError, match="min_score"):
            store.query(
                vector, scope=TELLER_A, eligible_chunk_ids=ids, top_k=3, min_score=min_score
            )  # type: ignore[arg-type]
    with pytest.raises(InvalidVectorError):
        store.query((1.0, 0.0), scope=TELLER_A, eligible_chunk_ids=ids, top_k=3, min_score=0.25)


@pytest.mark.parametrize("kind", BACKENDS)
def test_failed_sync_leaves_the_store_not_ready(
    kind: str,
    open_store: StoreFactory,
    index: DocumentIndex,
    fixed: FixedVectorEmbedder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = open_store(kind)
    service = _service(index, store, fixed)
    service.sync()
    index.ingest_file(variant("tenant-a-policy-01-v2.md"), POLICY_DIR)

    def interrupted(records: Any) -> int:
        raise VectorStoreError("simulated interrupted write")

    monkeypatch.setattr(store, "upsert", interrupted)
    with pytest.raises(SyncError):
        service.sync()
    assert store.marker() is None
    with pytest.raises(RetrievalUnavailableError) as caught:
        service.retrieve(DISPUTE_QUERY, TELLER_A)
    assert caught.value.reason == "not_synced"
    monkeypatch.undo()
    service.sync()
    assert service.retrieve(ESCALATION_QUERY, TELLER_A).hits[0].metadata.version == 2


@pytest.mark.parametrize("kind", BACKENDS)
def test_missing_document_vector_fails_sync_before_any_write(
    kind: str, tmp_path: Path, open_store: StoreFactory, fixed: FixedVectorEmbedder
) -> None:
    folder = twin_corpus(tmp_path / "corpus")
    index = load_policy_index(folder)
    store = open_store(kind, tmp_path / "unknown-chroma")
    service = _service(index, store, fixed)
    service.sync()
    before = store.records()
    data = b"# New Policy\n\nSynthetic text that has no fixture vector.\n"
    (folder / "new.md").write_bytes(data)
    index.ingest_file(
        replaced(
            entry("tenant-a/policy-01"),
            document_id="policy-77",
            title="New Policy",
            path="new.md",
            source_uri="synthetic://tenant-a/policy-77/v1",
            content_hash=sha256_digest(data),
        ),
        folder,
    )
    with pytest.raises(SyncError, match="UnknownDocumentError"):
        service.sync()
    assert store.records() == before  # nothing written, no vector invented
    assert store.marker() is None
    assert not service.is_ready


def test_chroma_store_needs_the_extra(
    tmp_path: Path, fixed: FixedVectorEmbedder, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agentic_ai_lab.rag.vector_store import ChromaVectorStore

    monkeypatch.setitem(sys.modules, "chromadb", None)
    with pytest.raises(ChromaNotInstalledError, match="--extra chroma"):
        ChromaVectorStore.open(tmp_path / "chroma", fixed.spec)


# --- Chroma only: actual local persistence -----------------------------------------------


@needs_chroma
def test_chroma_persists_across_a_fresh_client(
    tmp_path: Path, open_store: StoreFactory, index: DocumentIndex, fixed: FixedVectorEmbedder
) -> None:
    path = tmp_path / "persist"
    first = open_store("chroma", path)
    service = _service(index, first, fixed)
    service.sync()
    expected = service.retrieve(DISPUTE_QUERY, TELLER_A)
    first.close()  # type: ignore[attr-defined]
    reopened = open_store("chroma", path)
    assert reopened is not first
    assert reopened.ids() == _current_ids(index)
    marker = reopened.marker()
    assert marker is not None and marker.source_fingerprint == index.snapshot().fingerprint()
    again = _service(index, reopened, fixed)
    with pytest.raises(RetrievalUnavailableError):
        again.retrieve(DISPUTE_QUERY, TELLER_A)  # a reopened store is verified first
    again.verify()
    result = again.retrieve(DISPUTE_QUERY, TELLER_A)
    assert result.hits == expected.hits
    assert result.hits[0].chunk_id == "tenant-a/policy-01/v1/structural-400/0002"
    assert (result.backend, result.search) == ("chroma-persistent-hnsw", "approximate")


@needs_chroma
def test_chroma_query_applies_predicates_and_returns_no_text(
    open_store: StoreFactory, index: DocumentIndex, fixed: FixedVectorEmbedder
) -> None:
    store = open_store("chroma")
    service = _service(index, store, fixed)
    service.sync()
    service.retrieve(DISPUTE_QUERY, TELLER_A)
    call = store.last_query  # type: ignore[attr-defined]
    allowed = sorted(c for c in _current_ids(index) if c.startswith("tenant-a/"))
    allowed = [c for c in allowed if not c.startswith("tenant-a/policy-04/")]
    assert call["ids"] == allowed
    assert call["include"] == ["metadatas", "distances"]
    assert call["where"]["$and"][:2] == [
        {"tenant_id": {"$in": ["tenant-a"]}},
        {"access_label": {"$in": ["internal"]}},
    ]
    assert store.stored_document_count() == 0  # type: ignore[attr-defined]


@needs_chroma
def test_chroma_identical_text_across_tenants_stays_isolated(
    tmp_path: Path, open_store: StoreFactory, fixed: FixedVectorEmbedder
) -> None:
    index = load_policy_index(twin_corpus(tmp_path / "twin"))
    store = open_store("chroma", tmp_path / "twin-chroma")
    service = _service(index, store, fixed)
    service.sync()
    as_a = service.retrieve(DISPUTE_QUERY, TELLER_A)
    as_c = service.retrieve(DISPUTE_QUERY, TELLER_C)
    assert {h.metadata.tenant_id for h in as_a.hits} == {"tenant-a"}
    assert {h.metadata.tenant_id for h in as_c.hits} == {"tenant-c"}
    assert [h.score for h in as_a.hits] == [h.score for h in as_c.hits]


@needs_chroma
def test_chroma_delete_survives_reopen(
    tmp_path: Path, open_store: StoreFactory, index: DocumentIndex, fixed: FixedVectorEmbedder
) -> None:
    path = tmp_path / "delete"
    store = open_store("chroma", path)
    service = _service(index, store, fixed)
    service.sync()
    index.delete("tenant-a", "policy-01")
    with pytest.raises(RetrievalUnavailableError):
        service.retrieve(DISPUTE_QUERY, TELLER_A)
    assert service.sync().deleted == 6
    store.close()  # type: ignore[attr-defined]
    reopened = open_store("chroma", path)
    assert not {c for c in reopened.ids() if c.startswith("tenant-a/policy-01/")}
    again = _service(index, reopened, fixed)
    again.verify()
    assert again.retrieve(DISPUTE_QUERY, TELLER_A).status == "no_evidence"


@needs_chroma
def test_chroma_refuses_a_mismatched_or_stale_collection(
    tmp_path: Path, open_store: StoreFactory, index: DocumentIndex, fixed: FixedVectorEmbedder
) -> None:
    from agentic_ai_lab.rag.vector_store import CollectionSpecMismatchError

    path = tmp_path / "spec"
    store = open_store("chroma", path)
    _service(index, store, fixed).sync()
    store.close()  # type: ignore[attr-defined]
    v2 = respecified(fixed.fixture, revision="v2").spec
    with pytest.raises(CollectionSpecMismatchError):
        open_store("chroma", path, v2)
    reopened = open_store("chroma", path)
    assert len(reopened.ids()) == 50  # nothing was reset
    index.block("tenant-b", "policy-02")
    with pytest.raises(RetrievalUnavailableError) as caught:
        _service(index, reopened, fixed).verify()
    assert caught.value.reason == "stale_index"


@needs_chroma
@pytest.mark.parametrize(
    "result",
    [
        {"ids": [["a"]], "metadatas": [[{}]], "distances": [[0.0]], "documents": None},
        {"ids": [["x"]], "metadatas": [[None]], "distances": [[0.0]], "documents": None},
        {"ids": [[]], "metadatas": [[]], "distances": [[]], "documents": [["leaked text"]]},
        {"ids": [["x", "y"]], "metadatas": [[{}]], "distances": [[0.0]], "documents": None},
    ],
)
def test_chroma_malformed_results_are_rejected(
    result: dict[str, Any],
    open_store: StoreFactory,
    index: DocumentIndex,
    fixed: FixedVectorEmbedder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agentic_ai_lab.rag.vector_store import BackendResultError

    store = open_store("chroma")
    _service(index, store, fixed).sync()
    monkeypatch.setattr(store._collection, "query", lambda **kwargs: result)  # type: ignore[attr-defined]
    with pytest.raises(BackendResultError):
        store.query(
            fixed.embed_query(DISPUTE_QUERY).vector,
            scope=TELLER_A,
            eligible_chunk_ids=frozenset(store.ids()),
            top_k=3,
            min_score=0.25,
        )


@needs_chroma
@pytest.mark.parametrize("distance", [float("nan"), 2.5, -0.5, "0.1", True])
def test_chroma_invalid_distances_are_rejected(
    distance: Any,
    open_store: StoreFactory,
    index: DocumentIndex,
    fixed: FixedVectorEmbedder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agentic_ai_lab.rag.vector_store import BackendResultError

    store = open_store("chroma")
    _service(index, store, fixed).sync()
    record = store.records()["tenant-a/policy-01/v1/structural-400/0002"]
    fake = {
        "ids": [[record.chunk_id]],
        "metadatas": [[record.metadata.scalars()]],
        "distances": [[distance]],
        "documents": None,
    }
    monkeypatch.setattr(store._collection, "query", lambda **kwargs: fake)  # type: ignore[attr-defined]
    with pytest.raises(BackendResultError):
        store.query(
            fixed.embed_query(DISPUTE_QUERY).vector,
            scope=TELLER_A,
            eligible_chunk_ids=frozenset(store.ids()),
            top_k=3,
            min_score=0.25,
        )


# --- B02/B03: complete validation of Chroma query results (service and API boundary) -------

STAFF = "Which tasks need two staff members?"
GENERIC_UNAVAILABLE = "the retrieval index is not available"


def _set(result: dict[str, Any], key: str, value: Any) -> dict[str, Any]:
    result[key] = value
    return result


def _meta(result: dict[str, Any], row: int, **changes: Any) -> dict[str, Any]:
    result["metadatas"][0][row] = {**result["metadatas"][0][row], **changes}
    return result


def _drop_meta_key(result: dict[str, Any], key: str) -> dict[str, Any]:
    del result["metadatas"][0][0][key]
    return result


def _append_row(result: dict[str, Any], chunk_id: Any, meta: Any, distance: Any) -> dict[str, Any]:
    result["ids"][0].append(chunk_id)
    result["metadatas"][0].append(meta)
    result["distances"][0].append(distance)
    return result


def _last_row(result: dict[str, Any], distance: Any, **changes: Any) -> dict[str, Any]:
    """Change the lowest-ranked row, which the threshold would otherwise filter out."""
    result["distances"][0][-1] = distance
    if changes:
        _meta(result, len(result["ids"][0]) - 1, **changes)
    return result


RESTRICTED = "tenant-a/policy-04/v1/structural-400/0003"
Mutation = Callable[[dict[str, Any], dict[str, Any]], Any]
MALFORMED_RESULTS: list[Any] = [
    # The result structure itself.
    pytest.param(lambda r, rows: None, id="result-none"),
    pytest.param(lambda r, rows: [r], id="result-list"),
    pytest.param(lambda r, rows: _set(r, "ids", None), id="ids-none"),
    pytest.param(lambda r, rows: _set(r, "metadatas", None), id="metadatas-none"),
    pytest.param(lambda r, rows: _set(r, "distances", None), id="distances-none"),
    pytest.param(lambda r, rows: {k: v for k, v in r.items() if k != "distances"}, id="no-key"),
    pytest.param(lambda r, rows: _set(r, "ids", []), id="ids-no-query"),
    pytest.param(lambda r, rows: _set(r, "ids", r["ids"] * 2), id="ids-two-queries"),
    pytest.param(lambda r, rows: _set(r, "ids", ["abc"]), id="ids-inner-string"),
    pytest.param(lambda r, rows: _set(r, "ids", "abc"), id="ids-string"),
    pytest.param(lambda r, rows: _set(r, "metadatas", [None]), id="metadatas-inner-none"),
    pytest.param(
        lambda r, rows: _set(r, "metadatas", [r["metadatas"][0][:-1]]), id="metadatas-short"
    ),
    pytest.param(
        lambda r, rows: _set(r, "distances", [[*r["distances"][0], 0.1]]), id="distances-long"
    ),
    pytest.param(
        lambda r, rows: _set(r, "documents", [["text"] * len(r["ids"][0])]), id="documents"
    ),
    pytest.param(
        lambda r, rows: _set(r, "embeddings", [[[0.1] * 11] * len(r["ids"][0])]), id="vectors"
    ),
    # Bad metadata on one row.
    pytest.param(lambda r, rows: _set_row_meta(r, 0, None), id="meta-none"),
    pytest.param(lambda r, rows: _set_row_meta(r, 0, {}), id="meta-empty"),
    pytest.param(lambda r, rows: _set_row_meta(r, 0, "meta"), id="meta-string"),
    pytest.param(lambda r, rows: _drop_meta_key(r, "tenant_id"), id="meta-missing-key"),
    pytest.param(lambda r, rows: _meta(r, 0, text="chunk text"), id="meta-extra-key"),
    pytest.param(lambda r, rows: _meta(r, 0, version="1"), id="meta-wrong-type"),
    # Rows inconsistent with the request.
    pytest.param(lambda r, rows: _set_id(r, 0, 7), id="id-not-a-string"),
    pytest.param(
        lambda r, rows: _append_row(r, r["ids"][0][0], r["metadatas"][0][0], r["distances"][0][0]),
        id="duplicate-id",
    ),
    pytest.param(
        lambda r, rows: _append_row(r, RESTRICTED, rows[RESTRICTED], 0.0), id="outside-allowlist"
    ),
    pytest.param(lambda r, rows: _meta(r, 0, chunk_id=r["ids"][0][1]), id="id-metadata-mismatch"),
    pytest.param(lambda r, rows: _meta(r, 0, tenant_id="tenant-b"), id="other-tenant"),
    pytest.param(lambda r, rows: _meta(r, 0, access_label="restricted"), id="restricted-label"),
    pytest.param(lambda r, rows: _meta(r, 0, embedding_spec="other-model@r9"), id="other-spec"),
    # A bad row that the threshold would drop is still rejected: the batch is validated
    # completely before the threshold is applied.
    pytest.param(lambda r, rows: _last_row(r, 1.9, tenant_id="tenant-b"), id="low-row-tenant"),
    pytest.param(lambda r, rows: _last_row(r, 1.9, embedding_spec="x@1"), id="low-row-spec"),
    pytest.param(lambda r, rows: _last_row(r, "1.9"), id="low-row-distance-string"),
    # B02 for Chroma: non-finite and out-of-range scores (similarity = 1 - distance).
    pytest.param(lambda r, rows: _set_distance(r, float("nan")), id="distance-nan"),
    pytest.param(lambda r, rows: _set_distance(r, float("inf")), id="distance-+inf"),
    pytest.param(lambda r, rows: _set_distance(r, float("-inf")), id="distance--inf"),
    pytest.param(lambda r, rows: _set_distance(r, 2.5), id="similarity-below-minus-1"),
    pytest.param(lambda r, rows: _set_distance(r, -0.5), id="similarity-above-1"),
    pytest.param(lambda r, rows: _set_distance(r, None), id="distance-none"),
]


def _set_row_meta(result: dict[str, Any], row: int, value: Any) -> dict[str, Any]:
    result["metadatas"][0][row] = value
    return result


def _set_id(result: dict[str, Any], row: int, value: Any) -> dict[str, Any]:
    result["ids"][0][row] = value
    return result


def _set_distance(result: dict[str, Any], value: Any) -> dict[str, Any]:
    result["distances"][0][0] = value
    return result


@needs_chroma
@pytest.mark.parametrize("mutate", MALFORMED_RESULTS)
def test_chroma_inconsistent_results_make_retrieval_unavailable_without_text(
    mutate: Mutation,
    open_store: StoreFactory,
    index: DocumentIndex,
    fixed: FixedVectorEmbedder,
    make_client: Callable[..., Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agentic_ai_lab.rag.vector_store import BackendResultError

    store = open_store("chroma")
    resolved: list[str] = []
    service = RetrievalService(
        index, store, fixed, text_resolver=lambda chunk: resolved.append(chunk.chunk_id) or ""
    )
    service.sync()
    assert service.retrieve(STAFF, TELLER_A).status == "ok"
    assert store.last_query is not None
    real = store._collection.query(**store.last_query)  # type: ignore[attr-defined]
    assert len(real["ids"][0]) >= 2
    rows = {r.chunk_id: r.metadata.scalars() for r in store.records().values()}
    broken = mutate(copy.deepcopy(dict(real)), rows)
    monkeypatch.setattr(store._collection, "query", lambda **kwargs: broken)  # type: ignore[attr-defined]

    with pytest.raises(BackendResultError):
        store.query(
            fixed.embed_query(STAFF).vector,
            scope=TELLER_A,
            eligible_chunk_ids=frozenset(store.last_query["ids"]),
            top_k=3,
            min_score=0.25,
        )
    with pytest.raises(RetrievalUnavailableError) as caught:
        service.retrieve_context(STAFF, TELLER_A)
    assert caught.value.reason == "backend_inconsistent"
    assert resolved == []

    response = make_client(retrieval_service=service).post("/retrieve", json={"query": STAFF})
    assert response.status_code == 503
    body = response.json()
    assert body == {
        "ok": False,
        "error": {"code": "retrieval_unavailable", "message": GENERIC_UNAVAILABLE, "details": []},
    }
    assert resolved == []


# --- B03-R2/T03-R2: authoritative checks cover candidates below the threshold ------------

LOW_ROW = "tenant-a/policy-01/v1/structural-400/0005"
"""Cosine about 0.236 for `STAFF`: in the complete scoped result, below the 0.25 threshold."""
TOP_ROW = "tenant-a/policy-03/v1/structural-400/0003"
"""Cosine about 0.707 for `STAFF`: the best permitted hit."""
OTHER_HASH = "sha256:" + "0" * 64


def _row(result: dict[str, Any], chunk_id: str) -> int:
    return list(result["ids"][0]).index(chunk_id)


def _low_meta(result: dict[str, Any], **changes: Any) -> dict[str, Any]:
    """Change only the metadata of the below-threshold row; its distance stays real."""
    return _meta(result, _row(result, LOW_ROW), **changes)


def _shift_distance(result: dict[str, Any], chunk_id: str, delta: float) -> dict[str, Any]:
    row = _row(result, chunk_id)
    result["distances"][0][row] = result["distances"][0][row] + delta
    return result


def _report_similarity(result: dict[str, Any], chunk_id: str, similarity: float) -> dict[str, Any]:
    result["distances"][0][_row(result, chunk_id)] = 1.0 - similarity
    return result


BELOW_THRESHOLD_INCONSISTENCIES: list[Any] = [
    # (1) Authoritative metadata: a valid, in-scope, same-spec row whose metadata differs
    # from the Week 05 projection. The adapter alone cannot know; only the index can.
    pytest.param(lambda r: _low_meta(r, version=2), id="meta-version"),
    pytest.param(lambda r: _low_meta(r, document_id="policy-02"), id="meta-document"),
    pytest.param(lambda r: _low_meta(r, content_hash=OTHER_HASH), id="meta-content-hash"),
    pytest.param(lambda r: _low_meta(r, document_content_hash=OTHER_HASH), id="meta-document-hash"),
    pytest.param(lambda r: _low_meta(r, char_start=1), id="meta-offsets"),
    pytest.param(lambda r: _low_meta(r, section_index=99), id="meta-section"),
    pytest.param(lambda r: _low_meta(r, source_locator="synthetic://x#y"), id="meta-locator"),
    pytest.param(lambda r: _low_meta(r, strategy="fixed-200"), id="meta-strategy"),
    # (2) Canonical cosine: a reported score that disagrees with the exact Week 03 cosine,
    # while the reported score is below the threshold.
    pytest.param(lambda r: _shift_distance(r, LOW_ROW, 0.1), id="cosine-low-row-lower"),
    pytest.param(lambda r: _shift_distance(r, LOW_ROW, 1.0), id="cosine-low-row-far"),
    pytest.param(lambda r: _report_similarity(r, TOP_ROW, 0.1), id="cosine-hit-hidden-below"),
]


@needs_chroma
@pytest.mark.parametrize("mutate", BELOW_THRESHOLD_INCONSISTENCIES)
def test_chroma_below_threshold_inconsistency_makes_retrieval_unavailable(
    mutate: Callable[[dict[str, Any]], dict[str, Any]],
    open_store: StoreFactory,
    index: DocumentIndex,
    fixed: FixedVectorEmbedder,
    make_client: Callable[..., Any],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The inconsistent row would be dropped by the threshold. It must still be checked
    against the authoritative projection and the exact cosine: generic 503, no partial
    result, no text resolved."""
    import logging

    from agentic_ai_lab.models.similarity import cosine_similarity

    store = open_store("chroma")
    resolved: list[str] = []
    service = RetrievalService(
        index, store, fixed, text_resolver=lambda chunk: resolved.append(chunk.chunk_id) or ""
    )
    service.sync()
    healthy = service.retrieve(STAFF, TELLER_A)
    assert healthy.status == "ok"
    assert LOW_ROW not in {h.chunk_id for h in healthy.hits}
    vector = fixed.embed_query(STAFF).vector
    low_exact = cosine_similarity(vector, store.records()[LOW_ROW].vector)
    assert low_exact < service.min_score - 1e-3  # truly below the threshold
    assert store.last_query is not None
    real = store._collection.query(**store.last_query)  # type: ignore[attr-defined]
    assert {LOW_ROW, TOP_ROW} <= set(real["ids"][0])
    broken = mutate(copy.deepcopy(dict(real)))
    monkeypatch.setattr(store._collection, "query", lambda **kwargs: broken)  # type: ignore[attr-defined]

    # The adapter's own contract checks (structure, IDs, scope, spec, score range) pass:
    # only the authoritative checks can detect this row.
    assert store.query(
        vector,
        scope=TELLER_A,
        eligible_chunk_ids=frozenset(store.last_query["ids"]),
        top_k=3,
        min_score=0.25,
    )

    caplog.set_level(logging.DEBUG)
    with pytest.raises(RetrievalUnavailableError) as caught:
        service.retrieve_context(STAFF, TELLER_A)
    assert caught.value.reason == "backend_inconsistent"
    assert resolved == []
    assert LOW_ROW not in str(caught.value)
    assert all(LOW_ROW not in record.getMessage() for record in caplog.records)
    with pytest.raises(RetrievalUnavailableError):
        service.retrieve(STAFF, TELLER_A)

    response = make_client(retrieval_service=service).post("/retrieve", json={"query": STAFF})
    assert response.status_code == 503
    assert response.json() == {
        "ok": False,
        "error": {"code": "retrieval_unavailable", "message": GENERIC_UNAVAILABLE, "details": []},
    }
    assert "hits" not in response.text
    assert resolved == []


def _tamper(store: InMemoryVectorStore, chunk_id: str, **changes: Any) -> None:
    """Replace one in-memory row after a sync, as a corrupted backend would."""
    record = store._records[chunk_id]
    metadata = record.metadata.model_copy(update=changes.pop("metadata", {}))
    store._records[chunk_id] = record.model_copy(update={"metadata": metadata, **changes})


IN_MEMORY_BELOW_THRESHOLD: list[Any] = [
    pytest.param({"metadata": {"version": 2}}, id="meta-version"),
    pytest.param({"metadata": {"content_hash": OTHER_HASH}}, id="meta-content-hash"),
    # A different direction gives a cosine of about 0.1 (still below the threshold) that
    # does not match the exact cosine of the projection vector.
    pytest.param({"vector": None}, id="cosine-mismatch"),
]


@pytest.mark.parametrize("changes", IN_MEMORY_BELOW_THRESHOLD)
def test_in_memory_below_threshold_inconsistency_fails_closed(
    changes: dict[str, Any],
    index: DocumentIndex,
    fixed: FixedVectorEmbedder,
    make_client: Callable[..., Any],
) -> None:
    """The exact store follows the same rule: the complete scoped result is checked before
    its threshold, so a corrupted below-threshold row is not silently filtered out."""
    from agentic_ai_lab.models.similarity import cosine_similarity

    store = InMemoryVectorStore(fixed.spec)
    resolved: list[str] = []
    service = RetrievalService(
        index, store, fixed, text_resolver=lambda chunk: resolved.append(chunk.chunk_id) or ""
    )
    service.sync()
    vector = fixed.embed_query(STAFF).vector
    original = store.records()[LOW_ROW].vector
    assert cosine_similarity(vector, original) < service.min_score
    if "vector" in changes:
        changes = {"vector": tuple(reversed(original))}
        changed = cosine_similarity(vector, changes["vector"])
        assert changed < service.min_score
        assert abs(changed - cosine_similarity(vector, original)) > 1e-3
    _tamper(store, LOW_ROW, **changes)

    with pytest.raises(RetrievalUnavailableError) as caught:
        service.retrieve_context(STAFF, TELLER_A)
    assert caught.value.reason == "backend_inconsistent"
    response = make_client(retrieval_service=service).post("/retrieve", json={"query": STAFF})
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "retrieval_unavailable"
    assert "hits" not in response.text
    assert resolved == []


@pytest.mark.parametrize("kind", BACKENDS)
def test_query_hands_the_complete_scoped_result_to_validate_before_the_threshold(
    kind: str, open_store: StoreFactory, index: DocumentIndex, fixed: FixedVectorEmbedder
) -> None:
    store = open_store(kind)
    _service(index, store, fixed).sync()
    eligible = frozenset(c for c in store.ids() if c.startswith("tenant-a/"))
    in_scope = {c for c in eligible if not c.startswith("tenant-a/policy-04/")}
    seen: list[tuple[Any, ...]] = []
    found = store.query(
        fixed.embed_query(STAFF).vector,
        scope=TELLER_A,
        eligible_chunk_ids=eligible,
        top_k=3,
        min_score=0.25,
        validate=seen.append,
    )
    assert len(seen) == 1
    batch = seen[0]
    assert {c.chunk_id for c in batch} == in_scope  # every scoped row, none outside it
    assert any(c.similarity < 0.25 for c in batch)  # below-threshold rows are included
    assert all(c.similarity >= 0.25 - 1e-5 for c in found)

    def reject(candidates: tuple[Any, ...]) -> None:
        raise RuntimeError("rejected")

    with pytest.raises(RuntimeError, match="rejected"):
        store.query(
            fixed.embed_query(STAFF).vector,
            scope=TELLER_A,
            eligible_chunk_ids=eligible,
            top_k=3,
            min_score=0.25,
            validate=reject,
        )


def test_a_store_that_skips_the_complete_result_check_fails_closed(
    index: DocumentIndex, fixed: FixedVectorEmbedder
) -> None:
    class SkippingStore(InMemoryVectorStore):
        def query(self, query_vector: Any, **kwargs: Any) -> Any:
            kwargs.pop("validate", None)
            return super().query(query_vector, **kwargs)

    service = RetrievalService(index, SkippingStore(fixed.spec), fixed)
    service.sync()
    with pytest.raises(RetrievalUnavailableError) as caught:
        service.retrieve(STAFF, TELLER_A)
    assert caught.value.reason == "backend_inconsistent"


# --- N06: integers too large for a float become typed validation errors -----------------

HUGE = [pytest.param(10**400, id="plus-10e400"), pytest.param(-(10**400), id="minus-10e400")]


@pytest.mark.parametrize("value", HUGE)
def test_huge_integer_similarity_and_threshold_are_typed_errors(
    value: int, index: DocumentIndex, fixed: FixedVectorEmbedder
) -> None:
    from pydantic import ValidationError

    from agentic_ai_lab.rag.vector_store import (
        VectorCandidate,
        check_min_score,
        is_valid_similarity,
    )

    assert is_valid_similarity(value) is False
    with pytest.raises(ValueError, match="min_score"):
        check_min_score(value)
    with pytest.raises(ValueError, match="min_score"):
        RetrievalService(index, InMemoryVectorStore(fixed.spec), fixed, min_score=value)
    store = InMemoryVectorStore(fixed.spec)
    _service(index, store, fixed).sync()
    with pytest.raises(ValueError, match="min_score"):
        store.query(
            fixed.embed_query(STAFF).vector,
            scope=TELLER_A,
            eligible_chunk_ids=frozenset({LOW_ROW}),
            top_k=3,
            min_score=value,
        )
    with pytest.raises(ValidationError):
        VectorCandidate(metadata=store.records()[LOW_ROW].metadata, similarity=value)


@pytest.mark.parametrize("value", HUGE)
def test_huge_integer_distance_is_a_typed_backend_error(value: int) -> None:
    from agentic_ai_lab.rag.vector_store import BackendResultError, _similarity_from_distance

    with pytest.raises(BackendResultError, match="invalid distance"):
        _similarity_from_distance(value)


@pytest.mark.parametrize("score", HUGE)
def test_huge_integer_candidate_score_fails_closed_at_the_service(
    score: int, index: DocumentIndex, fixed: FixedVectorEmbedder
) -> None:
    class HugeScoreStore(InMemoryVectorStore):
        def query(self, query_vector: Any, **kwargs: Any) -> Any:
            found = super().query(query_vector, **kwargs)
            # `model_copy` does not validate, like a backend that skips the contract.
            return (found[0].model_copy(update={"similarity": score}),)

    service = RetrievalService(index, HugeScoreStore(fixed.spec), fixed)
    service.sync()
    with pytest.raises(RetrievalUnavailableError) as caught:
        service.retrieve(STAFF, TELLER_A)
    assert caught.value.reason == "backend_inconsistent"


@needs_chroma
@pytest.mark.parametrize("value", HUGE)
def test_chroma_huge_integer_distance_makes_retrieval_unavailable(
    value: int,
    open_store: StoreFactory,
    index: DocumentIndex,
    fixed: FixedVectorEmbedder,
    make_client: Callable[..., Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agentic_ai_lab.rag.vector_store import BackendResultError

    store = open_store("chroma")
    service = RetrievalService(index, store, fixed)
    service.sync()
    service.retrieve(STAFF, TELLER_A)
    assert store.last_query is not None
    real = store._collection.query(**store.last_query)  # type: ignore[attr-defined]
    broken = _last_row(copy.deepcopy(dict(real)), value)
    monkeypatch.setattr(store._collection, "query", lambda **kwargs: broken)  # type: ignore[attr-defined]
    with pytest.raises(BackendResultError):
        store.query(
            fixed.embed_query(STAFF).vector,
            scope=TELLER_A,
            eligible_chunk_ids=frozenset(store.last_query["ids"]),
            top_k=3,
            min_score=0.25,
        )
    response = make_client(retrieval_service=service).post("/retrieve", json={"query": STAFF})
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "retrieval_unavailable"


# --- N01: persistent projection verification rejects malformed stored rows ----------------


def _first(page: dict[str, Any], key: str, value: Any) -> dict[str, Any]:
    page[key][0] = value
    return page


STORED_ROW_DEFECTS: list[Any] = [
    pytest.param(lambda p: _first(p, "embeddings", [float("nan")] * 11), id="vector-nan"),
    pytest.param(lambda p: _first(p, "embeddings", [float("inf")] * 11), id="vector-inf"),
    pytest.param(lambda p: _first(p, "embeddings", [0.0] * 11), id="vector-zero"),
    pytest.param(lambda p: _first(p, "embeddings", [0.5] * 4), id="vector-dimension"),
    pytest.param(lambda p: _first(p, "embeddings", None), id="vector-none"),
    pytest.param(lambda p: _first(p, "embeddings", ["a"] * 11), id="vector-strings"),
    pytest.param(lambda p: _set(p, "embeddings", None), id="embeddings-none"),
    pytest.param(lambda p: _set(p, "embeddings", p["embeddings"][:-1]), id="embeddings-short"),
    pytest.param(lambda p: _first(p, "metadatas", None), id="metadata-none"),
    pytest.param(
        lambda p: _first(p, "metadatas", {**p["metadatas"][0], "embedding_spec": "x@1"}),
        id="metadata-other-spec",
    ),
    pytest.param(lambda p: _first(p, "ids", p["ids"][1]), id="id-mismatch-or-duplicate"),
    pytest.param(lambda p: _first(p, "ids", 7), id="id-not-a-string"),
    pytest.param(lambda p: _set(p, "ids", None), id="ids-none"),
    pytest.param(lambda p: None, id="page-none"),
]


@needs_chroma
@pytest.mark.parametrize("mutate", STORED_ROW_DEFECTS)
def test_chroma_verify_rejects_malformed_stored_rows_with_typed_errors(
    mutate: Callable[[dict[str, Any]], Any],
    open_store: StoreFactory,
    index: DocumentIndex,
    fixed: FixedVectorEmbedder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agentic_ai_lab.rag.vector_store import BackendResultError

    store = open_store("chroma")
    _service(index, store, fixed).sync()
    _service(index, store, fixed).verify()  # the unmodified store verifies
    collection = store._collection  # type: ignore[attr-defined]
    original = collection.get

    def corrupted(**kwargs: Any) -> Any:
        page = original(**kwargs)
        if "embeddings" not in kwargs.get("include", []):
            return page
        data = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in page.items()}
        data = {k: (list(v) if isinstance(v, list) else v) for k, v in data.items()}
        return mutate(copy.deepcopy(data))

    monkeypatch.setattr(collection, "get", corrupted)
    with pytest.raises(BackendResultError):
        store.records()
    with pytest.raises(RetrievalUnavailableError) as caught:
        _service(index, store, fixed).verify()
    assert caught.value.reason == "backend_inconsistent"


@needs_chroma
def test_chroma_read_failure_is_a_typed_error(
    open_store: StoreFactory,
    index: DocumentIndex,
    fixed: FixedVectorEmbedder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agentic_ai_lab.rag.vector_store import BackendResultError

    store = open_store("chroma")
    _service(index, store, fixed).sync()

    def failing(**kwargs: Any) -> Any:
        raise RuntimeError("disk error /private/path")

    monkeypatch.setattr(store._collection, "get", failing)  # type: ignore[attr-defined]
    with pytest.raises(BackendResultError) as caught:
        store.ids()
    assert "/private/path" not in str(caught.value)
    with pytest.raises(RetrievalUnavailableError) as unavailable:
        _service(index, store, fixed).verify()
    assert unavailable.value.reason == "backend_inconsistent"


@pytest.mark.parametrize(
    "vector",
    [
        pytest.param((float("nan"),) * 11, id="nan"),
        pytest.param((float("inf"),) * 11, id="inf"),
        pytest.param((0.0,) * 11, id="zero"),
        pytest.param((0.5,) * 4, id="dimension"),
    ],
)
def test_verify_rejects_an_invalid_stored_vector_in_the_exact_store(
    vector: tuple[float, ...], index: DocumentIndex, fixed: FixedVectorEmbedder
) -> None:
    from agentic_ai_lab.rag.retrieval import expected_projection, projection_problems

    store = InMemoryVectorStore(fixed.spec)
    _service(index, store, fixed).sync()
    chunk_id, record = sorted(store.records().items())[0]
    # Simulate a corrupted row that bypassed upsert validation.
    store._records[chunk_id] = VectorRecord.model_construct(  # type: ignore[attr-defined]
        metadata=record.metadata, vector=vector
    )
    assert projection_problems(store, expected_projection(index, fixed)) == [
        "a stored vector is invalid"
    ]
    with pytest.raises(RetrievalUnavailableError) as caught:
        _service(index, store, fixed).verify()
    assert caught.value.reason == "backend_inconsistent"
