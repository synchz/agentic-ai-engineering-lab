"""D03/D04: the retrieval service boundary and POST /retrieve through the real app factory."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from week06_support import (
    API_KEY,
    DISPUTE_QUERY,
    ESCALATION_QUERY,
    PAYMENTS_A,
    POLICY_DIR,
    STAFF_QUERY,
    TELLER_A,
    TELLER_B,
    TELLER_C,
    UNMAPPED_QUERY,
    WIRE_QUERY,
    SpyStore,
    entry,
    replaced,
    respecified,
    twin_corpus,
    variant,
)

from agentic_ai_lab.api import rag_routes
from agentic_ai_lab.models.similarity import cosine_similarity
from agentic_ai_lab.rag.access import AccessScope, visible_chunks
from agentic_ai_lab.rag.embeddings import (
    FixedVectorEmbedder,
    IncompatibleEmbeddingError,
    InvalidQueryError,
)
from agentic_ai_lab.rag.errors import IngestionError
from agentic_ai_lab.rag.identity import (
    SIMULATED_PRINCIPALS,
    RequestContext,
    ScopeDeniedError,
    resolve_request_context,
)
from agentic_ai_lab.rag.ingestion import DocumentIndex
from agentic_ai_lab.rag.retrieval import (
    RetrievalService,
    RetrievalUnavailableError,
    SyncError,
    load_policy_index,
)
from agentic_ai_lab.rag.vector_store import InMemoryVectorStore, VectorCandidate

RESTRICTED_CHUNK = "tenant-a/policy-04/v1/structural-400/0003"


def _spied(index: DocumentIndex, fixed: FixedVectorEmbedder, **options: Any) -> Any:
    store = SpyStore(fixed.spec)
    service = RetrievalService(index, store, fixed, **options)
    service.sync()
    return service, store


# --- service: ranking, thresholds, top_k -----------------------------------------------------


def test_ranked_hits_are_metadata_only_and_reproducible(service: RetrievalService) -> None:
    result = service.retrieve(DISPUTE_QUERY, TELLER_A)
    assert result.status == "ok"
    assert [h.chunk_id for h in result.hits] == [
        "tenant-a/policy-01/v1/structural-400/0002",
        "tenant-a/policy-01/v1/structural-400/0004",
        "tenant-a/policy-01/v1/structural-400/0001",
    ]
    assert [h.rank for h in result.hits] == [1, 2, 3]
    hit = result.hits[0]
    assert hit.source_id == "synthetic://tenant-a/policy-01/v1"
    assert hit.source_locator == "synthetic://tenant-a/policy-01/v1#section-3"
    dumped = json.dumps(result.model_dump(mode="json"))
    assert "text" not in {k for h in result.model_dump()["hits"] for k in h}
    assert "calendar days of the" not in dumped
    assert (result.metric, result.backend, result.search) == ("cosine", "in-memory-exact", "exact")
    assert (result.top_k, result.min_score, result.mode) == (3, 0.25, "illustrative_fixed_vectors")
    assert service.retrieve(DISPUTE_QUERY, TELLER_A) == result


def test_ties_are_broken_by_chunk_id(service: RetrievalService) -> None:
    hits = service.retrieve(DISPUTE_QUERY, TELLER_A, 10).hits
    assert hits[0].score == hits[1].score == pytest.approx(1.0)
    assert hits[0].chunk_id < hits[1].chunk_id
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)
    for left, right in zip(hits, hits[1:], strict=False):
        if left.score == right.score:
            assert left.chunk_id < right.chunk_id


def test_top_k_bounds_and_no_padding(service: RetrievalService) -> None:
    assert len(service.retrieve(DISPUTE_QUERY, TELLER_A, 1).hits) == 1
    ten = service.retrieve(DISPUTE_QUERY, TELLER_A, 10).hits
    assert 3 < len(ten) < 10  # only qualifying hits; never padded below the threshold
    assert all(h.score >= 0.25 for h in ten)
    for bad in (0, 11, True, 2.5):
        with pytest.raises(ValueError, match="top_k"):
            service.retrieve(DISPUTE_QUERY, TELLER_A, bad)  # type: ignore[arg-type]


def test_threshold_is_inclusive_and_never_lowered(
    index: DocumentIndex, fixed: FixedVectorEmbedder
) -> None:
    query = fixed.embed_query(STAFF_QUERY).vector
    page2 = next(c for c in visible_chunks(index, TELLER_A) if c.locator.uri.endswith("#page-2"))
    exact = cosine_similarity(query, fixed.embed_document(page2.text).vector)
    at = RetrievalService(index, InMemoryVectorStore(fixed.spec), fixed, min_score=exact)
    at.sync()
    assert page2.chunk_id in {h.chunk_id for h in at.retrieve(STAFF_QUERY, TELLER_A, 10).hits}
    above = RetrievalService(index, InMemoryVectorStore(fixed.spec), fixed, min_score=exact + 1e-9)
    above.sync()
    assert page2.chunk_id not in {
        h.chunk_id for h in above.retrieve(STAFF_QUERY, TELLER_A, 10).hits
    }


def test_no_evidence_cases(service: RetrievalService, tmp_path: Path) -> None:
    unmapped = service.retrieve(UNMAPPED_QUERY, TELLER_A)
    assert (unmapped.status, unmapped.hits) == ("no_evidence", ())
    restricted_only = service.retrieve(WIRE_QUERY, TELLER_A)
    assert restricted_only.status == "no_evidence"
    ambiguous = service.retrieve("What are the exceptions?", TELLER_A)
    assert ambiguous.status == "no_evidence"  # unmapped in the fixture: no forced answer
    with pytest.raises(InvalidQueryError):
        service.retrieve("   ", TELLER_A)


def test_no_visible_corpus_returns_no_evidence_without_searching(
    index: DocumentIndex, fixed: FixedVectorEmbedder
) -> None:
    service, store = _spied(index, fixed)
    nobody = AccessScope(
        principal_id="nobody", tenant_ids=("tenant-z",), access_labels=("internal",)
    )
    assert service.retrieve(DISPUTE_QUERY, nobody).status == "no_evidence"
    assert store.calls == []


# --- service: the authorization boundary -----------------------------------------------


def test_store_receives_trusted_scope_and_current_allowlist(
    index: DocumentIndex, fixed: FixedVectorEmbedder
) -> None:
    service, store = _spied(index, fixed)
    service.retrieve(STAFF_QUERY, TELLER_A)
    call = store.calls[-1]
    assert call["scope"] is TELLER_A
    assert call["eligible_chunk_ids"] == {c.chunk_id for c in visible_chunks(index, TELLER_A)}
    assert not any(c.startswith("tenant-b/") for c in call["eligible_chunk_ids"])
    assert RESTRICTED_CHUNK not in call["eligible_chunk_ids"]
    assert (call["top_k"], call["min_score"]) == (3, 0.25)


def test_closer_forbidden_candidates_are_never_scored_or_crowding(
    index: DocumentIndex, fixed: FixedVectorEmbedder
) -> None:
    service, store = _spied(index, fixed)
    granted = service.retrieve(STAFF_QUERY, PAYMENTS_A)
    restricted = [h.score for h in granted.hits if h.metadata.access_label == "restricted"]
    scored_before = store.scored
    internal = service.retrieve(STAFF_QUERY, TELLER_A)
    assert store.scored - scored_before == len(visible_chunks(index, TELLER_A))
    assert len(internal.hits) == 3
    assert all(h.metadata.access_label == "internal" for h in internal.hits)
    assert max(restricted) > internal.hits[1].score


def _leak(store: SpyStore, fixed: FixedVectorEmbedder, chunk_id: str, **changes: Any) -> None:
    record = store.records()[chunk_id]
    score = cosine_similarity(fixed.embed_query(STAFF_QUERY).vector, record.vector)
    metadata = record.metadata.model_copy(update=changes) if changes else record.metadata
    store.inject = (VectorCandidate(metadata=metadata, similarity=score),)


@pytest.mark.parametrize(
    ("chunk_id", "changes"),
    [
        (RESTRICTED_CHUNK, {}),  # restricted, outside the allowlist
        ("tenant-b/policy-01/v1/structural-400/0001", {}),  # other tenant
        ("tenant-a/policy-05/v1/structural-400/0000", {"access_label": "restricted"}),
        ("tenant-a/policy-05/v1/structural-400/0000", {"version": 2}),
    ],
)
def test_contract_breaking_backend_results_fail_closed_before_text(
    index: DocumentIndex,
    fixed: FixedVectorEmbedder,
    chunk_id: str,
    changes: dict[str, Any],
    caplog: pytest.LogCaptureFixture,
) -> None:
    resolved: list[str] = []
    store = SpyStore(fixed.spec)
    service = RetrievalService(
        index, store, fixed, text_resolver=lambda chunk: resolved.append(chunk.chunk_id) or ""
    )
    service.sync()
    _leak(store, fixed, chunk_id, **changes)
    caplog.set_level(logging.DEBUG)
    with pytest.raises(RetrievalUnavailableError) as caught:
        service.retrieve_context(STAFF_QUERY, TELLER_A)
    assert caught.value.reason == "backend_inconsistent"
    assert resolved == []
    assert chunk_id not in str(caught.value)
    assert all(chunk_id not in record.getMessage() for record in caplog.records)


def test_duplicate_and_mis_scored_candidates_fail_closed(
    index: DocumentIndex, fixed: FixedVectorEmbedder
) -> None:
    service, store = _spied(index, fixed)
    found = store.query(
        fixed.embed_query(STAFF_QUERY).vector,
        scope=TELLER_A,
        eligible_chunk_ids=frozenset(c.chunk_id for c in visible_chunks(index, TELLER_A)),
        top_k=3,
        min_score=0.25,
    )
    store.replace = (found[0], found[0])
    with pytest.raises(RetrievalUnavailableError):
        service.retrieve(STAFF_QUERY, TELLER_A)
    store.replace = (found[0].model_copy(update={"similarity": 0.99}),)
    with pytest.raises(RetrievalUnavailableError):
        service.retrieve(STAFF_QUERY, TELLER_A)


INVALID_SCORES = [
    pytest.param(float("nan"), id="nan"),
    pytest.param(float("inf"), id="+inf"),
    pytest.param(float("-inf"), id="-inf"),
    pytest.param(1.5, id="above-1"),
    pytest.param(-1.5, id="below-minus-1"),
    pytest.param(1.0 + 2e-5, id="above-1-beyond-tolerance"),
    pytest.param(-1.0 - 2e-5, id="below-minus-1-beyond-tolerance"),
    pytest.param("0.9", id="string"),
    pytest.param(True, id="bool"),
    pytest.param(None, id="none"),
]


@pytest.mark.parametrize("score", INVALID_SCORES)
def test_invalid_candidate_scores_fail_closed_at_the_service_boundary(
    index: DocumentIndex,
    fixed: FixedVectorEmbedder,
    score: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A backend that skips `VectorCandidate` validation (here `model_copy`, which does not
    validate) still cannot get a non-finite or out-of-range score past the service."""
    resolved: list[str] = []
    service, store = _spied(
        index, fixed, text_resolver=lambda chunk: resolved.append(chunk.chunk_id) or ""
    )
    found = store.query(
        fixed.embed_query(STAFF_QUERY).vector,
        scope=TELLER_A,
        eligible_chunk_ids=frozenset(c.chunk_id for c in visible_chunks(index, TELLER_A)),
        top_k=3,
        min_score=0.25,
    )
    # A valid first candidate followed by the bad one: nothing partial may come back.
    store.replace = (found[0], found[1].model_copy(update={"similarity": score}))
    caplog.set_level(logging.DEBUG)
    with pytest.raises(RetrievalUnavailableError) as caught:
        service.retrieve_context(STAFF_QUERY, TELLER_A)
    assert caught.value.reason == "backend_inconsistent"
    assert resolved == []
    assert caplog.records[-1].getMessage() == (
        "retrieve principal=teller-a outcome=backend_inconsistent hits=0"
    )


@pytest.mark.parametrize("score", INVALID_SCORES[:7])
def test_vector_candidate_contract_rejects_invalid_scores(
    index: DocumentIndex, fixed: FixedVectorEmbedder, score: float
) -> None:
    service, store = _spied(index, fixed)
    metadata = next(iter(store.records().values())).metadata
    with pytest.raises(ValueError, match="finite cosine"):
        VectorCandidate(metadata=metadata, similarity=score)
    edge = VectorCandidate(metadata=metadata, similarity=1.0 + 5e-6)  # inside the tolerance
    assert edge.similarity == 1.0 + 5e-6


def test_non_candidate_results_fail_closed(
    index: DocumentIndex, fixed: FixedVectorEmbedder
) -> None:
    service, store = _spied(index, fixed)
    record = next(iter(store.records().values()))
    for bad in ((record,), (VectorCandidate.model_construct(metadata={}, similarity=0.5),)):
        store.replace = bad  # type: ignore[assignment]
        with pytest.raises(RetrievalUnavailableError) as caught:
            service.retrieve(STAFF_QUERY, TELLER_A)
        assert caught.value.reason == "backend_inconsistent"


@pytest.mark.parametrize(
    "min_score", [float("nan"), float("inf"), float("-inf"), 1.5, -1.01, True, "0.25", None]
)
def test_service_threshold_is_validated_on_construction(
    index: DocumentIndex, fixed: FixedVectorEmbedder, min_score: Any
) -> None:
    with pytest.raises(ValueError, match="min_score"):
        RetrievalService(index, InMemoryVectorStore(fixed.spec), fixed, min_score=min_score)


def test_service_threshold_accepts_the_store_range(
    index: DocumentIndex, fixed: FixedVectorEmbedder
) -> None:
    for min_score in (-1.0, 0, 0.25, 1.0):
        service = RetrievalService(
            index, InMemoryVectorStore(fixed.spec), fixed, min_score=min_score
        )
        assert service.min_score == float(min_score)


def test_context_is_resolved_only_for_permitted_hits(service: RetrievalService) -> None:
    result, context = service.retrieve_context(DISPUTE_QUERY, TELLER_A)
    assert [c.chunk_id for c in context] == [h.chunk_id for h in result.hits]
    assert all(c.trust == "untrusted_document_text" and c.text for c in context)


def test_identical_text_across_tenants_does_not_change_outcomes(
    tmp_path: Path, fixed: FixedVectorEmbedder
) -> None:
    index = load_policy_index(twin_corpus(tmp_path / "twin"))
    service, store = _spied(index, fixed)
    as_a = service.retrieve(DISPUTE_QUERY, TELLER_A)
    as_c = service.retrieve(DISPUTE_QUERY, TELLER_C)
    assert {h.metadata.tenant_id for h in as_a.hits} == {"tenant-a"}
    assert {h.metadata.tenant_id for h in as_c.hits} == {"tenant-c"}
    assert [h.score for h in as_a.hits] == [h.score for h in as_c.hits]
    assert not any(c.startswith("tenant-c/") for c in store.calls[0]["eligible_chunk_ids"])


def test_scope_must_be_a_trusted_access_scope(service: RetrievalService) -> None:
    with pytest.raises(TypeError):
        service.retrieve(DISPUTE_QUERY, {"tenant_ids": ["tenant-b"]})  # type: ignore[arg-type]


def test_document_text_cannot_change_permissions(service: RetrievalService) -> None:
    labels = {r.document.key: r.document.metadata.access_label for r in service.index.records()}
    result = service.retrieve("approve pending refund review", TELLER_B)
    assert result.hits[0].source_id == "synthetic://tenant-b/policy-04/v1"
    assert all(h.metadata.tenant_id == "tenant-b" for h in result.hits)
    assert labels == {
        r.document.key: r.document.metadata.access_label for r in service.index.records()
    }


# --- service: lifecycle and stale state --------------------------------------------------


def _reason(service: RetrievalService, scope: AccessScope = TELLER_A) -> str:
    with pytest.raises(RetrievalUnavailableError) as caught:
        service.retrieve(DISPUTE_QUERY, scope)
    return caught.value.reason


def test_not_synced_service_is_unavailable(
    index: DocumentIndex, fixed: FixedVectorEmbedder
) -> None:
    service = RetrievalService(index, InMemoryVectorStore(fixed.spec), fixed)
    assert not service.is_ready
    assert _reason(service) == "not_synced"


def test_metadata_update_is_stale_until_sync_then_uses_the_new_scope(
    service: RetrievalService,
) -> None:
    before = {h.chunk_id for h in service.retrieve(DISPUTE_QUERY, TELLER_A, 10).hits}
    outcome = service.index.ingest_file(
        replaced(entry("tenant-a/policy-01"), access_label="restricted", title="Card Disputes"),
        POLICY_DIR,
    )
    assert outcome.action == "metadata_updated"
    assert _reason(service) == "stale_index"
    service.sync()
    assert service.retrieve(DISPUTE_QUERY, TELLER_A).status == "no_evidence"
    granted = {h.chunk_id for h in service.retrieve(DISPUTE_QUERY, PAYMENTS_A, 10).hits}
    assert before <= granted  # same canonical chunk IDs, now restricted


def test_new_version_removes_old_chunk_ids(service: RetrievalService) -> None:
    service.index.ingest_file(variant("tenant-a-policy-01-v2.md"), POLICY_DIR)
    assert _reason(service) == "stale_index"
    service.sync()
    hits = service.retrieve(DISPUTE_QUERY, TELLER_A, 10).hits
    policy = [h for h in hits if h.metadata.document_id == "policy-01"]
    assert policy and all(h.metadata.version == 2 for h in policy)
    assert all("/v1/" not in h.chunk_id for h in hits if h.metadata.document_id == "policy-01")
    assert (
        service.retrieve(ESCALATION_QUERY, TELLER_A)
        .hits[0]
        .chunk_id.endswith("v2/structural-400/0006")
    )


def test_rejected_replacement_keeps_serving_the_old_version(service: RetrievalService) -> None:
    with pytest.raises(IngestionError) as caught:
        service.index.ingest_file(variant("tenant-a-policy-01-v1-edited.md"), POLICY_DIR)
    assert caught.value.code == "version_conflict"
    assert service.is_ready
    assert service.retrieve(DISPUTE_QUERY, TELLER_A).hits[0].metadata.version == 1


def test_blocked_and_deleted_documents_give_no_evidence(service: RetrievalService) -> None:
    service.index.block("tenant-a", "policy-01")
    assert _reason(service) == "stale_index"
    service.sync()
    assert service.retrieve(DISPUTE_QUERY, TELLER_A).status == "no_evidence"
    service.index.ingest_file(variant("tenant-a-policy-01-v2.md"), POLICY_DIR)  # sticky block
    service.sync()
    assert service.retrieve(DISPUTE_QUERY, TELLER_A).status == "no_evidence"
    service.index.delete("tenant-b", "policy-01")
    assert _reason(service, TELLER_B) == "stale_index"
    service.sync()
    assert service.retrieve(DISPUTE_QUERY, TELLER_B).status == "no_evidence"


def test_store_marker_mismatch_is_stale(service: RetrievalService) -> None:
    marker = service.store.marker()
    assert marker is not None
    service.store.set_marker(marker.model_copy(update={"source_fingerprint": "0" * 64}))
    assert _reason(service) == "stale_index"
    service.store.set_marker(None)
    assert _reason(service) == "stale_index"


def test_wrong_revision_cannot_mix_with_the_store(
    index: DocumentIndex, fixed: FixedVectorEmbedder
) -> None:
    v2 = FixedVectorEmbedder(respecified(fixed.fixture, revision="v2"))
    with pytest.raises(IncompatibleEmbeddingError):
        RetrievalService(index, InMemoryVectorStore(fixed.spec), v2)
    store = InMemoryVectorStore(fixed.spec)
    RetrievalService(index, store, fixed).sync()
    service = RetrievalService(index, InMemoryVectorStore(v2.spec), v2)
    service.sync()
    service._store = store  # type: ignore[attr-defined]  # simulate a swapped v1 store
    assert _reason(service) in {"stale_index", "spec_mismatch"}


def test_sync_rejects_a_broken_index(service: RetrievalService) -> None:
    record = service.index.records()[0]
    broken = record.chunks[0].model_copy(update={"version": 9})
    service.index._records[record.document.key] = type(record)(  # type: ignore[attr-defined]
        record.document, (broken, *record.chunks[1:]), record.status
    )
    with pytest.raises(SyncError, match="invariant"):
        service.sync()
    assert service.store.marker() is None
    assert _reason(service) == "not_synced"


# --- identity ----------------------------------------------------------------------------


def test_request_context_comes_from_the_server_directory_only() -> None:
    context = resolve_request_context("teller-b")
    assert isinstance(context, RequestContext)
    assert context.scope == TELLER_B
    assert context.identity_mode == "local_simulation"
    for principal in (None, "", "auditor-x", "TELLER-A"):
        with pytest.raises(ScopeDeniedError):
            resolve_request_context(principal)
    with pytest.raises(TypeError):
        SIMULATED_PRINCIPALS["intruder"] = TELLER_A  # type: ignore[index]
    mismatched = {"teller-a": TELLER_B}
    with pytest.raises(ScopeDeniedError):
        resolve_request_context("teller-a", mismatched)


# --- API ---------------------------------------------------------------------------------


def _error(response: httpx.Response, status: int, code: str) -> dict[str, Any]:
    assert response.status_code == status, response.text
    body = response.json()
    assert body["ok"] is False and body["error"]["code"] == code
    assert set(body) == {"ok", "error"}
    return body


def test_api_matches_the_direct_service(
    make_client: Callable[..., TestClient], service: RetrievalService
) -> None:
    client = make_client(retrieval_service=service)
    response = client.post("/retrieve", json={"query": DISPUTE_QUERY, "top_k": 2})
    assert response.status_code == 200
    body = response.json()
    assert body == {
        "ok": True,
        "data": service.retrieve(DISPUTE_QUERY, TELLER_A, 2).model_dump(mode="json"),
    }
    empty = client.post("/retrieve", json={"query": UNMAPPED_QUERY}).json()["data"]
    assert empty["status"] == "no_evidence" and empty["hits"] == []
    assert empty["top_k"] == 3


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"query": ""},
        {"query": "   \n\t"},
        {"query": "x" * 501},
        {"query": 42},
        {"query": None},
        {"query": DISPUTE_QUERY, "top_k": 0},
        {"query": DISPUTE_QUERY, "top_k": 11},
        {"query": DISPUTE_QUERY, "top_k": 2.5},
        {"query": DISPUTE_QUERY, "top_k": True},
        {"query": DISPUTE_QUERY, "top_k": "3"},
        {"query": DISPUTE_QUERY, "tenant_id": "tenant-b"},
        {"query": DISPUTE_QUERY, "tenant_ids": ["tenant-a", "tenant-b"]},
        {"query": DISPUTE_QUERY, "principal_id": "payments-a"},
        {"query": DISPUTE_QUERY, "access_labels": ["restricted"]},
        {"query": DISPUTE_QUERY, "min_score": 0.0},
        {"query": DISPUTE_QUERY, "model": "other"},
    ],
)
def test_malformed_requests_are_422(
    make_client: Callable[..., TestClient], service: RetrievalService, body: dict[str, Any]
) -> None:
    client = make_client(retrieval_service=service)
    error = _error(client.post("/retrieve", json=body), 422, "validation_error")
    assert DISPUTE_QUERY not in json.dumps(error)


def test_500_character_query_is_accepted(
    make_client: Callable[..., TestClient], service: RetrievalService
) -> None:
    client = make_client(retrieval_service=service)
    assert client.post("/retrieve", json={"query": "q" * 500}).status_code == 200


def test_headers_and_query_parameters_cannot_change_the_scope(
    make_client: Callable[..., TestClient], service: RetrievalService
) -> None:
    client = make_client(retrieval_service=service)
    plain = client.post("/retrieve", json={"query": WIRE_QUERY}).json()
    spoofed = client.post(
        "/retrieve",
        json={"query": WIRE_QUERY},
        headers={"X-Principal": "payments-a", "X-Tenant-Id": "tenant-b", "X-API-Key": API_KEY},
        params={"principal": "payments-a", "tenant_id": "tenant-a", "access_label": "restricted"},
    ).json()
    assert plain == spoofed
    assert plain["data"]["status"] == "no_evidence"


def test_each_server_has_its_own_trusted_principal(
    make_client: Callable[..., TestClient], service: RetrievalService
) -> None:
    tenant_b = make_client(retrieval_service=service, retrieve_principal="teller-b")
    hits = tenant_b.post("/retrieve", json={"query": DISPUTE_QUERY}).json()["data"]["hits"]
    assert hits and {h["metadata"]["tenant_id"] for h in hits} == {"tenant-b"}
    granted = make_client(retrieval_service=service, retrieve_principal="payments-a")
    hits = granted.post("/retrieve", json={"query": WIRE_QUERY}).json()["data"]["hits"]
    assert hits[0]["metadata"]["access_label"] == "restricted"


@pytest.mark.parametrize("principal", [None, "auditor-x"])
def test_missing_or_unknown_principal_is_denied(
    make_client: Callable[..., TestClient], service: RetrievalService, principal: str | None
) -> None:
    client = make_client(retrieval_service=service, retrieve_principal=principal)
    body = _error(
        client.post("/retrieve", json={"query": DISPUTE_QUERY}), 403, "retrieval_scope_denied"
    )
    assert "tenant" not in body["error"]["message"]


def test_stale_index_is_a_generic_503(
    make_client: Callable[..., TestClient],
    service: RetrievalService,
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = make_client(retrieval_service=service)
    service.index.block("tenant-a", "policy-01")
    caplog.set_level(logging.INFO)
    body = _error(
        client.post("/retrieve", json={"query": DISPUTE_QUERY}), 503, "retrieval_unavailable"
    )
    assert body["error"]["message"] == "the retrieval index is not available"
    assert not any("policy-01" in r.getMessage() for r in caplog.records)
    assert client.get("/health").status_code == 200


def test_backend_violation_is_503_without_details(
    make_client: Callable[..., TestClient], index: DocumentIndex, fixed: FixedVectorEmbedder
) -> None:
    service, store = _spied(index, fixed)
    _leak(store, fixed, RESTRICTED_CHUNK)
    client = make_client(retrieval_service=service)
    response = client.post("/retrieve", json={"query": STAFF_QUERY})
    body = _error(response, 503, "retrieval_unavailable")
    assert RESTRICTED_CHUNK not in response.text and "policy-04" not in json.dumps(body)


def test_retrieve_is_off_by_default(make_client: Callable[..., TestClient]) -> None:
    client = make_client()
    _error(client.post("/retrieve", json={"query": DISPUTE_QUERY}), 404, "not_found")
    assert "/retrieve" not in client.get("/openapi.json").json()["paths"]


def test_enable_retrieve_loads_committed_fixtures(make_client: Callable[..., TestClient]) -> None:
    client = make_client(enable_retrieve=True)
    data = client.post("/retrieve", json={"query": DISPUTE_QUERY}).json()["data"]
    assert data["status"] == "ok" and data["hits"][0]["metadata"]["tenant_id"] == "tenant-a"


def test_broken_fixtures_disable_only_retrieve(
    make_client: Callable[..., TestClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken() -> RetrievalService:
        raise SyncError("simulated broken fixture")

    monkeypatch.setattr(rag_routes, "build_fixture_service", broken)
    client = make_client(enable_retrieve=True)
    _error(client.post("/retrieve", json={"query": DISPUTE_QUERY}), 503, "retrieval_unavailable")
    assert client.get("/health").json() == {"ok": True, "data": {"status": "ok"}}


def test_existing_routes_keep_their_contracts(
    make_client: Callable[..., TestClient], service: RetrievalService
) -> None:
    client = make_client(retrieval_service=service, enable_explain=True)
    unauthenticated = client.post(
        "/transactions/import", json={"import_id": "w06-check", "csv_text": "x"}
    )
    assert unauthenticated.status_code == 401
    assert client.get("/health").json() == {"ok": True, "data": {"status": "ok"}}
    assert client.post("/explain", json={"case_id": "valid"}).status_code == 200
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/health", "/explain", "/retrieve"} <= set(paths)


def test_openapi_documents_retrieve(
    make_client: Callable[..., TestClient], service: RetrievalService
) -> None:
    schema = make_client(retrieval_service=service).get("/openapi.json").json()
    operation = schema["paths"]["/retrieve"]["post"]
    assert {"200", "403", "422", "503"} <= set(operation["responses"])
    request = schema["components"]["schemas"]["RetrieveRequest"]
    assert request["additionalProperties"] is False
    assert set(request["properties"]) == {"query", "top_k"}


def test_module_app_is_unchanged() -> None:
    from agentic_ai_lab.api.main import app

    assert "/retrieve" not in app.openapi()["paths"]
