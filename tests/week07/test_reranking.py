"""D03: the simulated reranker, pool bounds, output validation and MMR."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from week07_support import (
    DISPUTE_QUERY,
    PAYMENTS_A,
    RAG_DIR,
    STAFF_QUERY,
    TELLER_A,
    cid,
    text_index,
)

from agentic_ai_lab.models.strict_json import FixtureError
from agentic_ai_lab.rag.access import AccessScope, visible_chunks
from agentic_ai_lab.rag.documents import Chunk
from agentic_ai_lab.rag.embeddings import FixedVectorEmbedder
from agentic_ai_lab.rag.hybrid import HybridConfig, HybridRetriever, ScopedCandidates
from agentic_ai_lab.rag.ingestion import DocumentIndex
from agentic_ai_lab.rag.reranking import (
    SIMULATED_NOTE,
    FixtureReranker,
    MMRVectorError,
    RerankError,
    RerankInput,
    RerankScore,
    check_lambda,
    document_vectors,
    load_reranker_fixture,
    mmr_select,
    rerank,
)
from agentic_ai_lab.rag.retrieval import load_policy_index


@pytest.fixture(scope="module")
def reranker() -> FixtureReranker:
    return FixtureReranker.from_fixture(RAG_DIR / "reranker_scores.json")


def _pool(hybrid: HybridRetriever, query: str, scope: AccessScope, size: int = 5) -> Any:
    return hybrid.retrieve_scoped(query, scope, HybridConfig(top_k=size))


# --- the fixture ---------------------------------------------------------------------------


def test_fixture_is_labeled_simulated_and_matches_the_corpus() -> None:
    fixture = load_reranker_fixture(RAG_DIR / "reranker_scores.json")
    assert fixture.mode == "simulated" and fixture.provenance == "hand_authored_simulated_scores"
    assert "not model predictions" in fixture.note.lower() or "SIMULATED" in fixture.note
    index = load_policy_index()
    by_locator: dict[str, set[str]] = {}
    for record in index.records():
        for chunk in record.chunks:
            by_locator.setdefault(chunk.locator.uri, set()).add(chunk.content_hash)
    for pair in fixture.pairs:
        assert pair.content_hash in by_locator[pair.example_source]
        assert 0.0 <= pair.score <= 1.0


def test_fixture_rejects_duplicates_and_unnormalized_queries(tmp_path: Path) -> None:
    data = json.loads((RAG_DIR / "reranker_scores.json").read_text(encoding="utf-8"))
    duplicated = {**data, "pairs": [data["pairs"][0], data["pairs"][0]]}
    upper = {**data, "pairs": [{**data["pairs"][0], "query": "Card Dispute"}]}
    nan = (
        (RAG_DIR / "reranker_scores.json")
        .read_text(encoding="utf-8")
        .replace('"default_score": 0.0', '"default_score": NaN')
    )
    for name, content in (
        ("dup.json", json.dumps(duplicated)),
        ("upper.json", json.dumps(upper)),
        ("nan.json", nan),
    ):
        path = tmp_path / name
        path.write_text(content, encoding="utf-8")
        with pytest.raises(FixtureError):
            load_reranker_fixture(path)


# --- reranking a pool ----------------------------------------------------------------------


def test_reranking_reorders_the_pool_by_fixture_scores(
    hybrid: HybridRetriever, reranker: FixtureReranker
) -> None:
    scoped = _pool(hybrid, DISPUTE_QUERY, TELLER_A)
    before = [c.chunk_id for c in scoped.result.candidates]
    result = rerank(scoped, DISPUTE_QUERY, reranker, pool_size=5, top_k=3)
    assert result.mode == "simulated" and result.real_model is False
    assert result.note == SIMULATED_NOTE and result.reranker == "fixture-reranker-v1"
    assert result.pool_size == 5 and result.top_k == 3
    after = [c.chunk_id for c in result.candidates]
    assert after == [cid("a", "01", 2), cid("a", "01", 3), cid("a", "01", 1)]
    assert after != before[:3]
    assert [c.input_rank for c in result.candidates] == [before.index(i) + 1 for i in after]
    assert [c.rerank_score for c in result.candidates] == [0.95, 0.6, 0.3]
    assert rerank(scoped, DISPUTE_QUERY, reranker, pool_size=5, top_k=3) == result


def test_unlisted_pairs_keep_their_fused_order(
    hybrid: HybridRetriever, reranker: FixtureReranker
) -> None:
    query = "dispute escalation team lead"  # no pair of this query is in the fixture
    scoped = _pool(hybrid, query, TELLER_A)
    result = rerank(scoped, query, reranker, pool_size=5, top_k=5)
    assert [c.chunk_id for c in result.candidates] == [c.chunk_id for c in scoped.result.candidates]
    assert {c.rerank_score for c in result.candidates} == {0.0}


class Spy:
    """Records what a reranker receives and returns a chosen output."""

    name = "spy-reranker"
    mode = "simulated"
    score_range = (0.0, 1.0)

    def __init__(self, output: Any = None, error: bool = False) -> None:
        self.output = output
        self.error = error
        self.received: list[tuple[RerankInput, ...]] = []

    def score(self, query: str, pool: Sequence[RerankInput]) -> Any:
        self.received.append(tuple(pool))
        if self.error:
            raise RuntimeError("remote detail that must not leak")
        if self.output is not None:
            return self.output(pool) if callable(self.output) else self.output
        return [RerankScore(i.chunk_id, i.content_hash, 0.5) for i in pool]


def test_the_pool_is_bounded_and_text_is_resolved_only_for_it(
    hybrid: HybridRetriever, index: DocumentIndex
) -> None:
    scoped = _pool(hybrid, STAFF_QUERY, PAYMENTS_A, size=5)
    resolved: list[str] = []

    def resolver(chunk: Chunk) -> str:
        resolved.append(chunk.chunk_id)
        return chunk.text

    spy = Spy()
    result = rerank(scoped, STAFF_QUERY, spy, pool_size=2, top_k=2, text_resolver=resolver)
    assert len(spy.received) == 1 and len(spy.received[0]) == 2
    assert resolved == [c.chunk_id for c in scoped.result.candidates[:2]]
    allowed = {c.chunk_id for c in visible_chunks(index, PAYMENTS_A)}
    assert set(resolved) <= allowed
    assert {c.chunk_id for c in result.candidates} <= set(resolved)
    with pytest.raises(ValueError):
        rerank(scoped, STAFF_QUERY, spy, pool_size=2, top_k=3)
    for bad in (0, 11, True):
        with pytest.raises(ValueError):
            rerank(scoped, STAFF_QUERY, spy, pool_size=bad, top_k=1)  # type: ignore[arg-type]


def test_reranking_cannot_recover_a_candidate_outside_the_pool(
    hybrid: HybridRetriever, reranker: FixtureReranker
) -> None:
    """The fixture gives a01#3 (exceptions) 0.6, but with a pool of 1 it never appears."""
    scoped = _pool(hybrid, DISPUTE_QUERY, TELLER_A, size=5)
    narrow = rerank(scoped, DISPUTE_QUERY, reranker, pool_size=1, top_k=1)
    assert [c.chunk_id for c in narrow.candidates] == [cid("a", "01", 2)]
    assert narrow.pool_size == 1
    # A source that retrieval never returned cannot appear at any pool size.
    staff = _pool(hybrid, STAFF_QUERY, PAYMENTS_A, size=5)
    closing_count = cid("a", "05", 2)  # the closing count also needs two people
    assert closing_count not in {c.chunk_id for c in staff.result.candidates}
    wide = rerank(staff, STAFF_QUERY, reranker, pool_size=5, top_k=5)
    assert closing_count not in {c.chunk_id for c in wide.candidates}


def _bad_outputs(pool: Sequence[RerankInput]) -> dict[str, Any]:
    ok = [RerankScore(i.chunk_id, i.content_hash, 0.5) for i in pool]
    first = pool[0]
    return {
        "duplicate": [ok[0], ok[0], *ok[2:]],
        "unknown_id": [RerankScore("tenant-a/policy-99/v1/structural-400/0000", "x", 0.5), *ok[1:]],
        "out_of_pool": [RerankScore(cid("a", "04", 1), first.content_hash, 0.5), *ok[1:]],
        "missing": ok[:-1],
        "wrong_hash": [RerankScore(first.chunk_id, "sha256:" + "0" * 64, 0.5), *ok[1:]],
        "nan": [RerankScore(first.chunk_id, first.content_hash, math.nan), *ok[1:]],
        "inf": [RerankScore(first.chunk_id, first.content_hash, math.inf), *ok[1:]],
        "overflow": [RerankScore(first.chunk_id, first.content_hash, 10**400), *ok[1:]],  # type: ignore[arg-type]
        "bool": [RerankScore(first.chunk_id, first.content_hash, True), *ok[1:]],
        "above_range": [RerankScore(first.chunk_id, first.content_hash, 1.5), *ok[1:]],
        "below_range": [RerankScore(first.chunk_id, first.content_hash, -0.1), *ok[1:]],
        "wrong_type": [{"chunk_id": first.chunk_id, "score": 0.5}, *ok[1:]],
        "not_a_list": {"scores": ok},
    }


@pytest.mark.parametrize(
    "case",
    [
        "duplicate",
        "unknown_id",
        "out_of_pool",
        "missing",
        "wrong_hash",
        "nan",
        "inf",
        "overflow",
        "bool",
        "above_range",
        "below_range",
        "wrong_type",
        "not_a_list",
    ],
)
def test_invalid_reranker_output_is_rejected_whole(hybrid: HybridRetriever, case: str) -> None:
    scoped = _pool(hybrid, DISPUTE_QUERY, TELLER_A, size=5)
    spy = Spy(output=lambda pool: _bad_outputs(pool)[case])
    with pytest.raises(RerankError) as info:
        rerank(scoped, DISPUTE_QUERY, spy, pool_size=5, top_k=3)
    assert info.value.reason == "invalid_output"
    assert cid("a", "04", 1) not in str(info.value)


def test_a_failing_reranker_and_a_bad_mode_fail_closed(hybrid: HybridRetriever) -> None:
    scoped = _pool(hybrid, DISPUTE_QUERY, TELLER_A)
    with pytest.raises(RerankError) as info:
        rerank(scoped, DISPUTE_QUERY, Spy(error=True))
    assert info.value.reason == "reranker_failed" and "remote" not in str(info.value)
    odd = Spy()
    odd.mode = "magic"  # type: ignore[assignment]
    with pytest.raises(RerankError) as info:
        rerank(scoped, DISPUTE_QUERY, odd)
    assert info.value.reason == "invalid_mode" and not odd.received
    ranged = Spy()
    ranged.score_range = (1.0, 0.0)  # type: ignore[assignment]
    with pytest.raises(RerankError):
        rerank(scoped, DISPUTE_QUERY, ranged)


def test_a_text_mismatch_and_a_foreign_pool_fail_closed(hybrid: HybridRetriever) -> None:
    scoped = _pool(hybrid, DISPUTE_QUERY, TELLER_A)
    with pytest.raises(RerankError) as info:
        rerank(scoped, DISPUTE_QUERY, Spy(), text_resolver=lambda chunk: chunk.text + " ")
    assert info.value.reason == "text_mismatch"
    foreign = ScopedCandidates(scoped.result, {}, scoped.fingerprint, scoped.principal_id)
    spy = Spy()
    with pytest.raises(RerankError) as info:
        rerank(foreign, DISPUTE_QUERY, spy)
    assert info.value.reason == "invalid_pool" and not spy.received


def test_an_empty_pool_is_an_empty_result(
    hybrid: HybridRetriever, reranker: FixtureReranker
) -> None:
    scoped = _pool(hybrid, "What is the mortgage interest rate for first-time buyers?", TELLER_A)
    result = rerank(scoped, "mortgage", reranker)
    assert result.candidates == () and result.pool_size == 0


# --- MMR -----------------------------------------------------------------------------------

VECTORS = {"A": (1.0, 0.0), "B": (1.0, 0.0), "C": (0.0, 1.0)}


def test_mmr_prefers_a_diverse_lower_ranked_candidate() -> None:
    """Input order A, B, C; B duplicates A, C is orthogonal. With lambda 0.7:
    pick A (0.7 * 1 = 0.7); then B = 0.7 * 1/2 - 0.3 * 1 = 0.05 and
    C = 0.7 * 1/3 - 0.3 * 0.5 = 0.0833..., so C (rank 3) is chosen before B (rank 2)."""
    selection = mmr_select(["A", "B", "C"], VECTORS, dimension=2, lambda_=0.7, k=3)
    assert selection.selected == ("A", "C", "B")
    second = selection.steps[1]
    assert second.chunk_id == "C" and second.mmr_score == pytest.approx(0.7 / 3 - 0.15)
    assert selection.steps[0].redundancy == 0.0
    assert selection.relevance_transform == "reciprocal_rank"


def test_mmr_lambda_extremes() -> None:
    assert mmr_select(["A", "B", "C"], VECTORS, dimension=2, lambda_=1.0).selected == (
        "A",
        "B",
        "C",
    )
    assert mmr_select(["A", "B", "C"], VECTORS, dimension=2, lambda_=0.0).selected == (
        "A",
        "C",
        "B",
    )
    assert mmr_select(["A", "B", "C"], VECTORS, dimension=2, k=1).selected == ("A",)


def test_mmr_ties_go_to_the_better_input_rank() -> None:
    same = {"A": (1.0, 0.0), "B": (0.0, 1.0), "C": (0.0, -1.0)}
    # After A, B and C are both orthogonal to A; B has the better rank.
    assert mmr_select(["A", "B", "C"], same, dimension=2, lambda_=0.0).selected[:2] == ("A", "B")


@pytest.mark.parametrize(
    "vectors",
    [
        {"A": (1.0, 0.0), "B": (1.0, 0.0)},
        {**VECTORS, "C": (0.0, 0.0)},
        {**VECTORS, "C": (math.nan, 1.0)},
        {**VECTORS, "C": (1.0, 0.0, 0.0)},
    ],
)
def test_missing_or_invalid_vectors_fail_closed(vectors: dict[str, Any]) -> None:
    with pytest.raises(MMRVectorError):
        mmr_select(["A", "B", "C"], vectors, dimension=2)


@pytest.mark.parametrize("value", [-0.1, 1.5, math.nan, 10**400, True, "0.5"])
def test_lambda_is_validated(value: object) -> None:
    with pytest.raises(ValueError):
        check_lambda(value)
    with pytest.raises(ValueError):
        mmr_select(["A"], VECTORS, dimension=2, lambda_=value)  # type: ignore[arg-type]


def test_mmr_rejects_repeated_candidates() -> None:
    with pytest.raises(ValueError, match="repeat"):
        mmr_select(["A", "A"], VECTORS, dimension=2)


def test_document_vectors_use_the_week06_space(
    hybrid: HybridRetriever, fixed: FixedVectorEmbedder, tmp_path: Path
) -> None:
    scoped = _pool(hybrid, DISPUTE_QUERY, TELLER_A)
    chunks = [scoped.chunks[c.chunk_id] for c in scoped.result.candidates]
    vectors = document_vectors(chunks, fixed, hybrid.dense.store.spec)
    assert set(vectors) == {c.chunk_id for c in chunks}
    selection = mmr_select(
        [c.chunk_id for c in scoped.result.candidates],
        vectors,
        dimension=fixed.spec.dimension,
        lambda_=0.5,
    )
    assert selection.selected[0] == scoped.result.candidates[0].chunk_id
    other_spec = fixed.spec.model_copy(update={"revision": "v2"})
    with pytest.raises(MMRVectorError):
        document_vectors(chunks, fixed, other_spec)
    unknown = text_index(
        tmp_path, [("tenant-t", "policy-94", "internal", "A text never embedded.")]
    )
    scope = AccessScope(
        principal_id="tester-t", tenant_ids=("tenant-t",), access_labels=("internal",)
    )
    with pytest.raises(MMRVectorError):
        document_vectors(visible_chunks(unknown, scope), fixed, fixed.spec)
