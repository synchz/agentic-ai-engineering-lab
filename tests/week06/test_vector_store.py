"""D02: the shared vector store contract, lifecycle sync and real Chroma persistence.

Contract tests run for both backends. The `chroma` cases need the optional extra
(`uv sync --locked --extra chroma`); without it they are skipped with that reason, and the
exact in-memory cases still run. Chroma-only tests below use a temporary directory and a
fresh client for every reopen.
"""

from __future__ import annotations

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
