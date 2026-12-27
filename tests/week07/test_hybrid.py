"""D02: RRF arithmetic, ties, duplicates, branch validation and scope propagation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest
from week07_support import (
    DISPUTE_QUERY,
    MORTGAGE_QUERY,
    PAYMENTS_A,
    STAFF_QUERY,
    TELLER_A,
    TELLER_C,
    WIRE_QUERY,
    cid,
    dense_service,
    twin_corpus,
)

from agentic_ai_lab.rag.access import visible_chunks
from agentic_ai_lab.rag.documents import Chunk
from agentic_ai_lab.rag.embeddings import FixedVectorEmbedder, InvalidQueryError
from agentic_ai_lab.rag.hybrid import (
    HybridConfig,
    HybridRetriever,
    HybridUnavailableError,
    as_finite_float,
    check_rrf_k,
    dedupe_ranked,
    reciprocal_rank_fusion,
    source_ids,
)
from agentic_ai_lab.rag.ingestion import DocumentIndex
from agentic_ai_lab.rag.lexical import BM25Parameters, BM25Retriever
from agentic_ai_lab.rag.retrieval import RetrievalService, load_policy_index
from agentic_ai_lab.rag.vector_store import InMemoryVectorStore, VectorCandidate

# --- RRF by hand ---------------------------------------------------------------------------


def test_rrf_matches_a_hand_calculation() -> None:
    """dense [A, B, C] and sparse [B, C, D] with k = 60:
    A = 1/61, B = 1/62 + 1/61, C = 1/63 + 1/62, D = 1/63 (D is missing from dense: + 0)."""
    fused = reciprocal_rank_fusion({"dense": ["A", "B", "C"], "sparse": ["B", "C", "D"]}, k=60)
    assert [item.chunk_id for item in fused] == ["B", "C", "A", "D"]
    exact = {item.chunk_id: item.exact for item in fused}
    assert exact == {
        "A": Fraction(1, 61),
        "B": Fraction(1, 62) + Fraction(1, 61),
        "C": Fraction(1, 63) + Fraction(1, 62),
        "D": Fraction(1, 63),
    }
    assert fused[0].score == pytest.approx(0.0325224749, abs=1e-10)
    assert dict(fused[0].ranks) == {"dense": 2, "sparse": 1}
    assert dict(fused[3].ranks) == {"sparse": 3}


def test_k_changes_the_winner_and_exact_ties_use_chunk_id() -> None:
    """X is first in one list only: 1/(k+1). Y is third in both lists: 2/(k+3).
    With k = 1 both are exactly 1/2, a tie broken by chunk ID; with k = 60, Y wins."""
    lists = {"dense": ["X", "P", "Y"], "sparse": ["Q", "R", "Y"]}
    tie = reciprocal_rank_fusion(lists, k=1)
    x = next(i for i in tie if i.chunk_id == "X")
    y = next(i for i in tie if i.chunk_id == "Y")
    assert x.exact == y.exact == Fraction(1, 2)
    # Q (first in sparse), X and Y all have exactly 1/2: chunk ID ascending.
    assert [i.chunk_id for i in tie] == ["Q", "X", "Y", "P", "R"]
    wide = reciprocal_rank_fusion(lists, k=60)
    assert wide[0].chunk_id == "Y"


def test_duplicates_inside_one_list_count_once() -> None:
    assert dedupe_ranked(["A", "A", "B", "A"]) == ("A", "B")
    fused = reciprocal_rank_fusion({"dense": ["A", "A", "B"]}, k=60)
    assert {i.chunk_id: i.exact for i in fused} == {"A": Fraction(1, 61), "B": Fraction(1, 62)}


def test_empty_lists_and_input_order_do_not_matter() -> None:
    assert reciprocal_rank_fusion({}, k=60) == ()
    assert reciprocal_rank_fusion({"dense": [], "sparse": []}) == ()
    one = reciprocal_rank_fusion({"dense": [], "sparse": ["X"]})
    assert [(i.chunk_id, i.exact) for i in one] == [("X", Fraction(1, 61))]
    a = reciprocal_rank_fusion({"dense": ["A", "B"], "sparse": ["B", "A"]})
    b = reciprocal_rank_fusion({"sparse": ["B", "A"], "dense": ["A", "B"]})
    assert [(i.chunk_id, i.exact) for i in a] == [(i.chunk_id, i.exact) for i in b]
    assert [i.chunk_id for i in a] == ["A", "B"]  # an exact tie: chunk ID ascending


@pytest.mark.parametrize("k", [0, -1, 1001, True, 1.5, "60"])
def test_k_is_bounded(k: object) -> None:
    with pytest.raises(ValueError):
        check_rrf_k(k)
    with pytest.raises(ValueError):
        reciprocal_rank_fusion({"dense": ["A"]}, k=k)  # type: ignore[arg-type]


def test_finite_float_conversion_rejects_overflow_and_non_numbers() -> None:
    assert as_finite_float(2) == 2.0
    for bad in (10**400, float("nan"), float("inf"), True, "1", None):
        assert as_finite_float(bad) is None


# --- the hybrid retriever on the committed corpus ---------------------------------------------


def test_fused_order_equals_rrf_of_the_branch_lists(hybrid: HybridRetriever) -> None:
    result = hybrid.retrieve(DISPUTE_QUERY, TELLER_A, HybridConfig(top_k=10))
    dense = [h.chunk_id for h in result.dense]
    sparse = [h.chunk_id for h in result.sparse]
    expected = reciprocal_rank_fusion({"dense": dense, "sparse": sparse}, 60)[:10]
    assert [c.chunk_id for c in result.candidates] == [i.chunk_id for i in expected]
    for candidate, item in zip(result.candidates, expected, strict=True):
        assert candidate.rrf_score == item.score
        assert candidate.dense_rank == item.ranks.get("dense")
        assert candidate.sparse_rank == item.ranks.get("sparse")
    first = result.candidates[0]
    assert first.chunk_id == cid("a", "01", 2)
    assert first.dense_cosine == pytest.approx(1.0) and first.sparse_bm25 is not None
    assert result.fusion == "reciprocal_rank_fusion" and "never added" in result.score_note


def test_repeated_identical_inputs_give_identical_results(hybrid: HybridRetriever) -> None:
    first = hybrid.retrieve(DISPUTE_QUERY, TELLER_A)
    assert all(hybrid.retrieve(DISPUTE_QUERY, TELLER_A) == first for _ in range(5))


class ScaledSparse(BM25Retriever):
    """BM25 with every score multiplied: the ranks stay the same."""

    def __init__(self, factor: float) -> None:
        super().__init__()
        self.factor = factor

    def score_eligible(self, query: str, eligible: Mapping[str, Chunk]) -> Any:
        return tuple((s * self.factor, c) for s, c in super().score_eligible(query, eligible))


def test_raw_scores_are_never_mixed(service: RetrievalService) -> None:
    """Scaling every BM25 score by 1000 changes no fused rank or RRF score."""
    plain = HybridRetriever(service).retrieve(DISPUTE_QUERY, TELLER_A, HybridConfig(top_k=10))
    scaled = HybridRetriever(service, ScaledSparse(1000.0)).retrieve(
        DISPUTE_QUERY, TELLER_A, HybridConfig(top_k=10)
    )
    assert [c.chunk_id for c in plain.candidates] == [c.chunk_id for c in scaled.candidates]
    assert [c.rrf_score for c in plain.candidates] == [c.rrf_score for c in scaled.candidates]
    assert [c.sparse_bm25 for c in scaled.candidates] != [c.sparse_bm25 for c in plain.candidates]


def test_dense_and_sparse_orders_can_disagree(hybrid: HybridRetriever) -> None:
    result = hybrid.retrieve(STAFF_QUERY, PAYMENTS_A)
    assert result.dense[0].chunk_id != result.sparse[0].chunk_id
    assert result.candidates[0].chunk_id == result.sparse[0].chunk_id


def test_vector_only_and_bm25_only_use_the_same_path(hybrid: HybridRetriever) -> None:
    dense = hybrid.retrieve(DISPUTE_QUERY, TELLER_A, HybridConfig(branches="dense", top_k=3))
    w06 = hybrid.dense.retrieve(DISPUTE_QUERY, TELLER_A, 3)
    assert [c.chunk_id for c in dense.candidates] == [h.chunk_id for h in w06.hits]
    assert dense.sparse == () and all(c.sparse_rank is None for c in dense.candidates)
    sparse = hybrid.retrieve(DISPUTE_QUERY, TELLER_A, HybridConfig(branches="sparse"))
    assert sparse.dense == () and all(c.dense_rank is None for c in sparse.candidates)


def test_an_empty_branch_contributes_zero(hybrid: HybridRetriever) -> None:
    # No fixed query vector exists for this text: the dense branch is intentionally empty.
    result = hybrid.retrieve("Café Rewards payout", TELLER_A)
    assert result.dense == () and result.sparse
    assert [c.chunk_id for c in result.candidates] == [h.chunk_id for h in result.sparse][:3]
    both_empty = hybrid.retrieve(MORTGAGE_QUERY, TELLER_A)
    assert both_empty.status == "no_evidence" and both_empty.candidates == ()


def test_blank_query_is_rejected_before_any_branch(hybrid: HybridRetriever) -> None:
    with pytest.raises(InvalidQueryError):
        hybrid.retrieve("   ", TELLER_A)
    with pytest.raises(TypeError):
        hybrid.retrieve(DISPUTE_QUERY, {"tenant_ids": ["tenant-a"]})  # type: ignore[arg-type]


def test_chunk_level_and_source_level_are_different(hybrid: HybridRetriever) -> None:
    result = hybrid.retrieve(DISPUTE_QUERY, TELLER_A, HybridConfig(top_k=5))
    assert len({c.chunk_id for c in result.candidates}) == 5
    assert source_ids(result.candidates) == ("synthetic://tenant-a/policy-01/v1",)
    assert result.source_ids == ("synthetic://tenant-a/policy-01/v1",)


# --- scope propagation and boundary --------------------------------------------------------


class SpyStore(InMemoryVectorStore):
    def __init__(self, spec: Any) -> None:
        super().__init__(spec)
        self.calls: list[dict[str, Any]] = []

    def query(self, query_vector: Any, **kwargs: Any) -> tuple[VectorCandidate, ...]:
        self.calls.append(kwargs)
        return super().query(query_vector, **kwargs)


class SpySparse(BM25Retriever):
    def __init__(self, inject: Sequence[Any] | None = None, raise_error: bool = False) -> None:
        super().__init__()
        self.eligible: list[frozenset[str]] = []
        self.inject = inject
        self.raise_error = raise_error

    def score_eligible(self, query: str, eligible: Mapping[str, Chunk]) -> Any:
        self.eligible.append(frozenset(eligible))
        if self.raise_error:
            raise RuntimeError("backend detail that must not leak")
        found = super().score_eligible(query, eligible)
        return found if self.inject is None else (*found, *self.inject)


def _spied(index: DocumentIndex, fixed: FixedVectorEmbedder, sparse: SpySparse) -> Any:
    store = SpyStore(fixed.spec)
    dense = RetrievalService(index, store, fixed)
    dense.sync()
    return HybridRetriever(dense, sparse), store


def test_both_branches_receive_the_same_scope_and_allowlist(
    index: DocumentIndex, fixed: FixedVectorEmbedder
) -> None:
    sparse = SpySparse()
    retriever, store = _spied(index, fixed, sparse)
    retriever.retrieve(WIRE_QUERY, TELLER_A)
    allowed = frozenset(c.chunk_id for c in visible_chunks(index, TELLER_A))
    assert sparse.eligible == [allowed]
    assert [call["eligible_chunk_ids"] for call in store.calls] == [allowed]
    assert [call["scope"] for call in store.calls] == [TELLER_A]
    assert not any(i.startswith("tenant-a/policy-04/") for i in allowed)


def test_restricted_closer_candidates_are_never_returned(hybrid: HybridRetriever) -> None:
    teller = hybrid.retrieve(WIRE_QUERY, TELLER_A, HybridConfig(top_k=10))
    assert all(not c.chunk_id.startswith("tenant-a/policy-04/") for c in teller.candidates)
    payments = hybrid.retrieve(WIRE_QUERY, PAYMENTS_A)
    assert payments.candidates[0].chunk_id.startswith("tenant-a/policy-04/")


def test_same_text_across_tenants(tmp_path: Path, fixed: FixedVectorEmbedder) -> None:
    index = load_policy_index(twin_corpus(tmp_path / "twin"))
    retriever = HybridRetriever(dense_service(index, fixed))
    a = retriever.retrieve(DISPUTE_QUERY, TELLER_A)
    c = retriever.retrieve(DISPUTE_QUERY, TELLER_C)
    assert all(x.metadata.tenant_id == "tenant-a" for x in a.candidates)
    assert all(x.metadata.tenant_id == "tenant-c" for x in c.candidates)
    assert [x.rrf_score for x in a.candidates] == [x.rrf_score for x in c.candidates]


# --- fail closed ---------------------------------------------------------------------------


def test_an_unsynced_dense_branch_fails_instead_of_being_empty(
    index: DocumentIndex, fixed: FixedVectorEmbedder
) -> None:
    dense = RetrievalService(index, InMemoryVectorStore(fixed.spec), fixed)  # never synced
    with pytest.raises(HybridUnavailableError) as info:
        HybridRetriever(dense).retrieve(DISPUTE_QUERY, TELLER_A)
    assert info.value.reason == "dense_unavailable"


def test_a_failing_sparse_branch_fails_closed(
    index: DocumentIndex, fixed: FixedVectorEmbedder
) -> None:
    retriever, _ = _spied(index, fixed, SpySparse(raise_error=True))
    with pytest.raises(HybridUnavailableError) as info:
        retriever.retrieve(DISPUTE_QUERY, TELLER_A)
    assert info.value.reason == "sparse_failed"
    assert "backend detail" not in str(info.value)


def _restricted_chunk(index: DocumentIndex) -> Chunk:
    return next(c for r in index.records() for c in r.chunks if c.chunk_id == cid("a", "04", 1))


@pytest.mark.parametrize(
    "bad",
    [
        "out_of_scope_low_score",
        "nan",
        "inf",
        "overflow",
        "zero",
        "negative",
        "bool",
        "duplicate",
        "altered_chunk",
        "not_a_pair",
    ],
)
def test_every_sparse_candidate_is_checked_before_the_cut(
    index: DocumentIndex, fixed: FixedVectorEmbedder, bad: str
) -> None:
    allowed = visible_chunks(index, TELLER_A)
    own = next(c for c in allowed if c.chunk_id == cid("a", "01", 5))
    restricted = _restricted_chunk(index)
    inject = {
        # Would be cut by branch_depth=1 if the check ran after the cut.
        "out_of_scope_low_score": (1e-9, restricted),
        "nan": (float("nan"), own),
        "inf": (float("inf"), own),
        "overflow": (10**400, own),
        "zero": (0.0, own),
        "negative": (-1.0, own),
        "bool": (True, own),
        "duplicate": (0.001, next(c for c in allowed if c.chunk_id == cid("a", "01", 2))),
        "altered_chunk": (0.5, own.model_copy(update={"title": "Changed title"})),
        "not_a_pair": ("score", own, "extra"),
    }[bad]
    retriever, _ = _spied(index, fixed, SpySparse(inject=[inject]))
    with pytest.raises(HybridUnavailableError) as info:
        retriever.retrieve(DISPUTE_QUERY, TELLER_A, HybridConfig(branch_depth=1, top_k=1))
    assert info.value.reason == "sparse_inconsistent"
    assert cid("a", "04", 1) not in str(info.value)


def test_a_non_sequence_sparse_result_fails_closed(
    index: DocumentIndex, fixed: FixedVectorEmbedder
) -> None:
    class Broken(BM25Retriever):
        def score_eligible(self, query: str, eligible: Mapping[str, Chunk]) -> Any:
            return {"not": "a list"}

    retriever = HybridRetriever(dense_service(index, fixed), Broken())
    with pytest.raises(HybridUnavailableError):
        retriever.retrieve(DISPUTE_QUERY, TELLER_A)


@pytest.mark.parametrize("bad", ["extra_hit", "below_threshold", "nan", "metadata", "order"])
def test_dense_hits_are_checked_again(
    hybrid: HybridRetriever, monkeypatch: pytest.MonkeyPatch, bad: str
) -> None:
    dense = hybrid.dense
    real = dense.retrieve(WIRE_QUERY, PAYMENTS_A, 3)
    hits = list(real.hits)
    if bad == "extra_hit":
        other = dense.retrieve(DISPUTE_QUERY, TELLER_A, 1).hits[0]
        hits.append(other.model_copy(update={"rank": len(hits) + 1}))
    elif bad == "below_threshold":
        hits[-1] = hits[-1].model_copy(update={"score": 0.1})
    elif bad == "nan":
        hits[0] = hits[0].model_copy(update={"score": float("nan")})
    elif bad == "metadata":
        meta = hits[0].metadata.model_copy(update={"version": 2})
        hits[0] = hits[0].model_copy(update={"metadata": meta})
    else:
        hits[0], hits[1] = (
            hits[1].model_copy(update={"rank": 1}),
            hits[0].model_copy(update={"rank": 2}),
        )
    fake = real.model_copy(update={"hits": tuple(hits)})
    monkeypatch.setattr(dense, "retrieve", lambda *a, **k: fake)
    scope = TELLER_A if bad == "extra_hit" else PAYMENTS_A
    with pytest.raises(HybridUnavailableError) as info:
        hybrid.retrieve(WIRE_QUERY, scope)
    assert info.value.reason == "dense_inconsistent"


def test_an_index_change_between_branches_is_stale(
    index: DocumentIndex, fixed: FixedVectorEmbedder
) -> None:
    class Mutating(BM25Retriever):
        def score_eligible(self, query: str, eligible: Mapping[str, Chunk]) -> Any:
            index.block("tenant-a", "policy-02")
            return super().score_eligible(query, eligible)

    retriever = HybridRetriever(dense_service(index, fixed), Mutating())
    with pytest.raises(HybridUnavailableError) as info:
        retriever.retrieve(DISPUTE_QUERY, TELLER_A)
    assert info.value.reason == "stale_index"


def test_config_is_validated() -> None:
    for bad in ({"rrf_k": 0}, {"top_k": 11}, {"branch_depth": 0}, {"branches": "all"}):
        with pytest.raises(ValueError):
            HybridConfig(**bad)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        HybridRetriever(object())  # type: ignore[arg-type]
    assert BM25Parameters().k1 == 1.2
