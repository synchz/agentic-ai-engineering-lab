"""D01: tokenizer, BM25 arithmetic, exact identifiers and scope-local statistics."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from week07_support import (
    AUDIT_AC,
    PAYMENTS_A,
    TELLER_A,
    TELLER_B,
    TELLER_C,
    cid,
    text_index,
    twin_corpus,
)

from agentic_ai_lab.rag import access, lexical
from agentic_ai_lab.rag.access import AccessScope, visible_chunks
from agentic_ai_lab.rag.embeddings import InvalidQueryError
from agentic_ai_lab.rag.ingestion import DocumentIndex
from agentic_ai_lab.rag.lexical import (
    TOKENIZER_VERSION,
    BM25Index,
    BM25Parameters,
    BM25Retriever,
    InvalidBM25ParametersError,
    bm25_search,
    query_tokens,
    tokenize,
)
from agentic_ai_lab.rag.retrieval import load_policy_index

TOLERANCE = 1e-9

# --- tokenizer -------------------------------------------------------------------------------


def test_tokenizer_folds_case_and_unicode_form() -> None:
    composed = "Café"
    decomposed = "Café"  # e + combining acute accent
    assert tokenize(composed) == tokenize(decomposed) == tokenize("CAFÉ") == ("café",)
    assert TOKENIZER_VERSION == "bm25-nfc-casefold-joined-alnum-v1"


def test_exact_identifiers_and_amounts_stay_one_token() -> None:
    assert tokenize("Invoice INV-2026-0042 for 10,000.00 and 25.00") == (
        "invoice",
        "inv-2026-0042",
        "10,000.00",
        "25.00",
    )
    assert tokenize("path a/b/c and v1.2") == ("path", "a/b/c", "v1.2")


def test_trailing_punctuation_is_dropped_but_inner_joiners_stay() -> None:
    assert tokenize("within 60 days. Then, review!") == ("60", "days", "then", "review")
    assert tokenize("two-person rule") == ("two-person", "rule")
    assert tokenize("snake_case") == ("snake", "case")


def test_no_stemming_and_documented_stop_words() -> None:
    assert tokenize("dispute disputes disputed") == ("dispute", "disputes", "disputed")
    assert tokenize("What is the window for a dispute?") == ("window", "dispute")
    assert lexical.STOPWORDS == access._STOPWORDS


def test_query_tokens_are_distinct_and_validated() -> None:
    assert query_tokens("fee fee waiver") == ("fee", "waiver")
    for bad in ("", "   ", "x" * 501):
        with pytest.raises(InvalidQueryError):
            query_tokens(bad)
    with pytest.raises(InvalidQueryError):
        query_tokens(42)  # type: ignore[arg-type]


# --- BM25 arithmetic -------------------------------------------------------------------------


def _hand_index(tmp_path: Path) -> DocumentIndex:
    return text_index(
        tmp_path,
        [
            (
                "tenant-t",
                "policy-90",
                "internal",
                "Alpha Doc\n\nfee fee waiver\n\nfee schedule review",
            )
        ],
    )


SCOPE_T = AccessScope(
    principal_id="tester-t", tenant_ids=("tenant-t",), access_labels=("internal",)
)


def test_bm25_matches_a_hand_calculation(tmp_path: Path) -> None:
    """Three chunks: "Alpha Doc" (2 tokens), "fee fee waiver" (3), "fee schedule review" (3).

    N = 3, avgdl = 8 / 3, df(fee) = 2, df(waiver) = 1, k1 = 1.2, b = 0.75.
    idf(fee) = ln(1 + 1.5 / 2.5) = ln 1.6; idf(waiver) = ln(1 + 2.5 / 1.5) = ln(8 / 3).
    For a 3-token chunk, the length factor is 1 - 0.75 + 0.75 * 3 / (8 / 3) = 1.09375.
    """
    chunks = visible_chunks(_hand_index(tmp_path), SCOPE_T)
    bm25 = BM25Index(chunks)
    assert bm25.size == 3 and bm25.average_length == pytest.approx(8 / 3)
    assert bm25.document_frequency("fee") == 2 and bm25.document_frequency("waiver") == 1
    assert bm25.idf("fee") == pytest.approx(math.log(1.6), abs=TOLERANCE)
    norm = 0.25 + 0.75 * 3 / (8 / 3)
    tf2 = 2 * 2.2 / (2 + 1.2 * norm)
    tf1 = 1 * 2.2 / (1 + 1.2 * norm)
    expected_waiver_chunk = math.log(1.6) * tf2 + math.log(8 / 3) * tf1
    expected_schedule_chunk = math.log(1.6) * tf1
    # The same numbers written out, so a reader can check them with a calculator.
    assert expected_waiver_chunk == pytest.approx(1.5574199, abs=1e-6)
    assert expected_schedule_chunk == pytest.approx(0.4471386, abs=1e-6)
    scores = {chunk.text: score for score, chunk in bm25.score_all("fee waiver")}
    assert scores == {
        "fee fee waiver": pytest.approx(expected_waiver_chunk, abs=TOLERANCE),
        "fee schedule review": pytest.approx(expected_schedule_chunk, abs=TOLERANCE),
    }


def test_term_frequency_saturates_and_length_normalization_can_be_disabled(
    tmp_path: Path,
) -> None:
    index = text_index(
        tmp_path,
        [("tenant-t", "policy-91", "internal", "fee\n\nfee fee fee fee\n\nfee padding words here")],
    )
    chunks = visible_chunks(index, SCOPE_T)
    by_text = {c.text: s for s, c in BM25Index(chunks).score_all("fee")}
    # Five occurrences score higher than one, but far less than five times as much.
    assert by_text["fee fee fee fee"] > by_text["fee"]
    assert by_text["fee fee fee fee"] < 2 * by_text["fee"]
    # With length normalization on, the long chunk with one "fee" scores below the short one.
    assert by_text["fee padding words here"] < by_text["fee"]
    flat = {c.text: s for s, c in BM25Index(chunks, BM25Parameters(b=0.0)).score_all("fee")}
    assert flat["fee padding words here"] == pytest.approx(flat["fee"])
    binary = {c.text: s for s, c in BM25Index(chunks, BM25Parameters(k1=0.0)).score_all("fee")}
    assert len(set(round(v, 12) for v in binary.values())) == 1


@pytest.mark.parametrize(
    ("k1", "b"),
    [
        (-0.1, 0.75),
        (3.5, 0.75),
        (1.2, 1.5),
        (math.nan, 0.75),
        (1.2, math.inf),
        (10**400, 0.75),
        (True, 0.75),
        ("1.2", 0.75),
    ],
)
def test_invalid_parameters_are_typed_errors(k1: object, b: object) -> None:
    with pytest.raises(InvalidBM25ParametersError):
        BM25Parameters(k1=k1, b=b)  # type: ignore[arg-type]


def test_repeated_chunk_ids_are_rejected(index: DocumentIndex) -> None:
    chunks = visible_chunks(index, TELLER_A)
    with pytest.raises(ValueError, match="repeat"):
        BM25Index((*chunks, chunks[0]))


# --- the committed corpus ------------------------------------------------------------------


def test_exact_amount_finds_its_chunk(index: DocumentIndex) -> None:
    result = bm25_search(index, TELLER_A, "teller drawer 8,000.00")
    assert result.status == "ok"
    assert result.hits[0].chunk_id == cid("a", "05", 1)
    only = bm25_search(index, TELLER_A, "8,000.00")
    assert [hit.chunk_id for hit in only.hits] == [cid("a", "05", 1)]
    # The same digits without the separator are a different token: a lexical mismatch.
    assert bm25_search(index, TELLER_A, "8000").status == "no_evidence"


def test_exact_identifier_in_a_test_document(tmp_path: Path) -> None:
    index = text_index(
        tmp_path,
        [
            ("tenant-t", "policy-92", "internal", "Refund for invoice INV-2026-0042 is approved."),
            ("tenant-t", "policy-93", "internal", "Refund for invoice INV-2026-0043 is pending."),
        ],
    )
    hits = bm25_search(index, SCOPE_T, "INV-2026-0042").hits
    assert [hit.source_id for hit in hits] == ["synthetic://tenant-t/policy-92/v1"]
    assert bm25_search(index, SCOPE_T, "INV 2026 0042").status == "no_evidence"


def test_lexical_mismatch_is_an_empty_result(index: DocumentIndex) -> None:
    # A paraphrase of the dispute window with no shared token.
    result = bm25_search(index, TELLER_A, "contest unrecognised purchase")
    assert result.status == "no_evidence" and result.hits == ()


def test_empty_inputs_give_typed_results(index: DocumentIndex) -> None:
    with pytest.raises(InvalidQueryError):
        bm25_search(index, TELLER_A, "   ")
    stop_words_only = bm25_search(index, TELLER_A, "what is the")
    assert stop_words_only.status == "no_evidence"
    nobody = AccessScope(
        principal_id="nobody", tenant_ids=("tenant-z",), access_labels=("internal",)
    )
    empty_scope = bm25_search(index, nobody, "card dispute")
    assert empty_scope.status == "no_evidence" and empty_scope.hits == ()
    assert bm25_search(index, TELLER_A, "zebra").status == "no_evidence"
    assert BM25Index(()).score_all("fee") == ()
    assert BM25Retriever().score_eligible("fee", {}) == ()
    with pytest.raises(InvalidQueryError):
        BM25Retriever().score_eligible("  ", {})


@pytest.mark.parametrize("top_k", [0, 11, True, 2.0])
def test_top_k_is_bounded(index: DocumentIndex, top_k: object) -> None:
    with pytest.raises(ValueError):
        bm25_search(index, TELLER_A, "fee", top_k)  # type: ignore[arg-type]


def test_result_labels_its_scale(index: DocumentIndex) -> None:
    result = bm25_search(index, TELLER_A, "overdraft fee")
    assert result.metric == "bm25" and "not comparable to cosine" in result.score_note
    assert (result.k1, result.b) == (1.2, 0.75)
    assert all(hit.score > 0 for hit in result.hits)


def test_ties_are_ordered_by_chunk_id(tmp_path: Path) -> None:
    index = load_policy_index(twin_corpus(tmp_path / "twin"))
    hits = bm25_search(index, AUDIT_AC, "dispute window", top_k=4).hits
    assert hits[0].score == hits[1].score
    assert hits[0].chunk_id.startswith("tenant-a/") and hits[1].chunk_id.startswith("tenant-c/")
    assert [h.chunk_id for h in hits] == [
        h.chunk_id for h in bm25_search(index, AUDIT_AC, "dispute window", top_k=4).hits
    ]


def test_same_text_in_two_tenants_stays_in_its_scope(tmp_path: Path) -> None:
    index = load_policy_index(twin_corpus(tmp_path / "twin"))
    a = bm25_search(index, TELLER_A, "dispute window")
    c = bm25_search(index, TELLER_C, "dispute window")
    assert all(h.chunk_id.startswith("tenant-a/") for h in a.hits)
    assert all(h.chunk_id.startswith("tenant-c/") for h in c.hits)
    assert [h.score for h in a.hits] == [h.score for h in c.hits]


def test_same_query_under_different_scopes(index: DocumentIndex) -> None:
    a = bm25_search(index, TELLER_A, "card dispute window calendar days", top_k=10)
    b = bm25_search(index, TELLER_B, "card dispute window calendar days", top_k=10)
    allowed_a = {c.chunk_id for c in visible_chunks(index, TELLER_A)}
    allowed_b = {c.chunk_id for c in visible_chunks(index, TELLER_B)}
    assert a.hits and {h.chunk_id for h in a.hits} <= allowed_a
    assert b.hits and {h.chunk_id for h in b.hits} <= allowed_b


def test_restricted_text_is_never_scored_for_a_scope_without_it(index: DocumentIndex) -> None:
    teller = bm25_search(index, TELLER_A, "wire transfer daily limit dual approval", top_k=10)
    assert all(not h.chunk_id.startswith("tenant-a/policy-04/") for h in teller.hits)
    payments = bm25_search(index, PAYMENTS_A, "wire transfer daily limit dual approval")
    assert payments.hits[0].chunk_id.startswith("tenant-a/policy-04/")


def test_statistics_are_local_to_the_scope(index: DocumentIndex) -> None:
    """Hidden documents change neither N, df, avgdl nor any score of the scope."""
    before = bm25_search(index, TELLER_A, "overdraft fee charged", top_k=10)
    index.block("tenant-a", "policy-04")
    index.delete("tenant-b", "policy-02")
    index.block("tenant-b", "policy-01")
    after = bm25_search(index, TELLER_A, "overdraft fee charged", top_k=10)
    assert after == before
    # A wider scope has other statistics, so the same chunk scores differently.
    wider = bm25_search(load_policy_index(), PAYMENTS_A, "overdraft fee charged", top_k=10)
    shared = {h.chunk_id: h.score for h in wider.hits}
    assert any(shared.get(h.chunk_id) not in (None, h.score) for h in before.hits)


def test_denied_text_is_never_tokenized(
    index: DocumentIndex, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []
    original = lexical.tokenize

    def spy(text: str) -> tuple[str, ...]:
        seen.append(text)
        return original(text)

    monkeypatch.setattr(lexical, "tokenize", spy)
    bm25_search(index, TELLER_A, "wire transfer daily limit dual approval")
    restricted = [
        c.text for r in index.records() for c in r.chunks if c.metadata.access_label == "restricted"
    ]
    tenant_b = [c.text for r in index.records() for c in r.chunks if c.tenant_id == "tenant-b"]
    assert seen and not set(seen) & (set(restricted) | set(tenant_b))
