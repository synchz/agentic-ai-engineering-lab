"""D01: the embedding spec, fixed vectors, validation and compatibility checks."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from week06_support import (
    DISPUTE_QUERY,
    POLICY_DIR,
    RAG_DIR,
    REPO_ROOT,
    UNMAPPED_QUERY,
    manifest,
    respecified,
    twin_corpus,
)

from agentic_ai_lab.models.similarity import cosine_similarity
from agentic_ai_lab.models.strict_json import FixtureError
from agentic_ai_lab.rag.chunking import FixedSizeChunker
from agentic_ai_lab.rag.embeddings import (
    MAX_QUERY_CHARS,
    FixedVectorEmbedder,
    IncompatibleEmbeddingError,
    InvalidQueryError,
    InvalidVectorError,
    UnknownDocumentError,
    check_compatible,
    load_fixed_vectors,
    normalize_query,
    validate_vector,
)
from agentic_ai_lab.rag.ingestion import DocumentIndex
from agentic_ai_lab.rag.retrieval import load_policy_index
from labs.week06 import build_fixed_vectors

VECTORS = RAG_DIR / "fixed_vectors.json"


def _raw() -> dict[str, Any]:
    return json.loads(VECTORS.read_text(encoding="utf-8"))


def _write(tmp_path: Path, data: dict[str, Any] | str) -> Path:
    path = tmp_path / "vectors.json"
    path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
    return path


# --- spec and fixture ----------------------------------------------------------------------


def test_spec_is_explicit_and_stable(fixed: FixedVectorEmbedder) -> None:
    spec = fixed.spec
    assert (spec.model_id, spec.revision, spec.dimension) == ("fixed-policy-vectors", "v1", 11)
    assert (spec.metric, spec.normalization) == ("cosine", "none")
    assert spec.document_encoder != spec.query_encoder
    assert spec.identity == f"fixed-policy-vectors@v1#{spec.fingerprint()[:16]}"
    assert load_fixed_vectors(VECTORS).spec.identity == spec.identity
    assert fixed.mode == "illustrative_fixed_vectors"


def test_fixture_loading_is_repeatable() -> None:
    assert load_fixed_vectors(VECTORS) == load_fixed_vectors(VECTORS)


def test_committed_fixture_matches_the_builder() -> None:
    """The fixture is reproducible from the lexicon and the committed corpus and queries."""
    assert VECTORS.read_text(encoding="utf-8") == build_fixed_vectors.render(
        build_fixed_vectors.build()
    ), "run: uv run --locked python -m labs.week06.build_fixed_vectors"


def test_query_entries_hold_only_query_text_and_vector() -> None:
    """No case ID, principal or expected source can select a vector."""
    for entry in _raw()["queries"]:
        assert set(entry) == {"query", "vector"}
    for entry in _raw()["documents"]:
        assert set(entry) == {"content_hash", "example_source", "vector"}


def test_every_current_chunk_has_a_vector(fixed: FixedVectorEmbedder) -> None:
    index = load_policy_index()
    for record in index.records():
        for chunk in record.chunks:
            assert fixed.has_document(chunk.text)


# --- embeddings ------------------------------------------------------------------------------


def test_same_input_same_vector_and_one_space(fixed: FixedVectorEmbedder) -> None:
    again = FixedVectorEmbedder.from_fixture(VECTORS)
    assert fixed.embed_query(DISPUTE_QUERY) == again.embed_query(DISPUTE_QUERY)
    query = fixed.embed_query(DISPUTE_QUERY)
    text = load_policy_index().records()[0].chunks[2].text
    document = fixed.embed_document(text)
    assert query.spec_identity == document.spec_identity == fixed.spec.identity
    assert (query.kind, document.kind) == ("query", "document")
    assert query.query_match == "fixture_exact" and document.query_match is None
    assert len(query.vector) == len(document.vector) == fixed.spec.dimension


def test_query_normalization_is_deterministic(fixed: FixedVectorEmbedder) -> None:
    assert normalize_query("  Card   DISPUTE\twindow calendar days \n") == DISPUTE_QUERY
    assert fixed.embed_query("  CARD dispute window   calendar DAYS") == fixed.embed_query(
        DISPUTE_QUERY
    )
    for bad in ("", "   \n\t", "x" * (MAX_QUERY_CHARS + 1), 3, None):
        with pytest.raises(InvalidQueryError):
            fixed.embed_query(bad)  # type: ignore[arg-type]


def test_same_text_in_two_tenants_has_the_same_vector(
    tmp_path: Path, fixed: FixedVectorEmbedder
) -> None:
    index = load_policy_index(twin_corpus(tmp_path / "twin"))
    a, c = (record.chunks for record in index.records())
    assert [x.tenant_id for x in (a[0], c[0])] == ["tenant-a", "tenant-c"]
    for left, right in zip(a, c, strict=True):
        assert left.chunk_id != right.chunk_id
        assert fixed.embed_document(left.text) == fixed.embed_document(right.text)


def test_hand_calculated_cosine(fixed: FixedVectorEmbedder) -> None:
    query = fixed.embed_query(DISPUTE_QUERY).vector
    purpose = load_policy_index().records()[0].chunks[1]
    assert purpose.locator.uri == "synthetic://tenant-a/policy-01/v1#section-2"
    vector = fixed.embed_document(purpose.text).vector
    assert query == (2.0,) + (0.0,) * 10
    assert vector == (4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
    # dot = 2 * 4 = 8; |q| = 2; |d| = sqrt(16 + 1) = sqrt(17); cosine = 8 / (2 * sqrt(17))
    assert cosine_similarity(query, vector) == pytest.approx(4 / math.sqrt(17), abs=1e-12)
    assert round(cosine_similarity(query, vector), 6) == 0.970143


def test_two_query_texts_can_point_the_same_way(fixed: FixedVectorEmbedder) -> None:
    first = fixed.embed_query(DISPUTE_QUERY)
    second = fixed.embed_query("How many days do I have to contest an unrecognised card purchase?")
    assert first.vector != second.vector
    assert cosine_similarity(first.vector, second.vector) == pytest.approx(1.0)


def test_unmapped_query_gets_the_orthogonal_reserved_vector(fixed: FixedVectorEmbedder) -> None:
    unmapped = fixed.embed_query(UNMAPPED_QUERY)
    assert unmapped.query_match == "reserved_unmapped"
    assert unmapped.vector == (0.0,) * 10 + (1.0,)
    for entry in fixed.fixture.documents:
        assert cosine_similarity(unmapped.vector, entry.vector) == 0.0


def test_unknown_document_text_is_a_typed_error(fixed: FixedVectorEmbedder) -> None:
    secret = "Unlisted synthetic text that must not be echoed."
    with pytest.raises(UnknownDocumentError) as caught:
        fixed.embed_document(secret)
    assert secret not in str(caught.value)
    assert caught.value.code == "unknown_document"
    # A different chunker produces texts the fixture never saw: no vector is invented.
    fixed_size = DocumentIndex(chunker=FixedSizeChunker(size=300, overlap=60))
    fixed_size.ingest_manifest(manifest(), POLICY_DIR)
    with pytest.raises(UnknownDocumentError):
        fixed.embed_document(fixed_size.records()[0].chunks[0].text)


# --- vector validation ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ((0.0, 0.0, 0.0), "zero vector"),
        ((1.0, math.nan, 0.0), "finite"),
        ((1.0, math.inf, 0.0), "finite"),
        ((1.0, -math.inf, 0.0), "finite"),
        ((True, 0.0, 0.0), "real numbers"),
        (("1", 0.0, 0.0), "real numbers"),
        ((None, 0.0, 0.0), "real numbers"),
        ((1.0, 0.0), "dimension 3"),
        ((1.0, 0.0, 0.0, 0.0), "dimension 3"),
        ("abc", "sequence"),
        (None, "sequence"),
        ((10**400, 0, 0), "too large"),
    ],
)
def test_invalid_vectors_are_rejected(values: Any, message: str) -> None:
    with pytest.raises(InvalidVectorError, match=message):
        validate_vector(values, 3)


def test_valid_vector_becomes_a_float_tuple() -> None:
    assert validate_vector([1, 0, 2.5], 3) == (1.0, 0.0, 2.5)


def test_incompatible_specs_fail_even_with_equal_dimension(fixed: FixedVectorEmbedder) -> None:
    v2 = respecified(fixed.fixture, revision="v2").spec
    assert v2.dimension == fixed.spec.dimension
    assert v2.identity != fixed.spec.identity
    with pytest.raises(IncompatibleEmbeddingError, match="revision"):
        check_compatible(fixed.spec, v2)
    encoder = respecified(fixed.fixture, query_encoder="other-query-encoder").spec
    with pytest.raises(IncompatibleEmbeddingError, match="query_encoder"):
        check_compatible(fixed.spec, encoder)
    check_compatible(fixed.spec, load_fixed_vectors(VECTORS).spec)


# --- malformed fixtures -------------------------------------------------------------------


def _mutated(change: Any) -> dict[str, Any]:
    data = _raw()
    change(data)
    return data


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d["documents"][0].__setitem__("vector", [0.0] * 11),
        lambda d: d["documents"][0].__setitem__("vector", [1.0] * 10),
        lambda d: d["documents"][0].__setitem__("vector", [True] + [0.0] * 10),
        lambda d: d["documents"][0].__setitem__("vector", ["1"] + [0.0] * 10),
        lambda d: d["documents"][0].__setitem__("vector", [1.0] * 11),  # reserved axis set
        lambda d: d["documents"].append(dict(d["documents"][0])),
        lambda d: d["queries"][0].__setitem__("case_id", "w06-c01"),
        lambda d: d["queries"][0].__setitem__("query", "Card Dispute"),
        lambda d: d["queries"].append(dict(d["queries"][0])),
        lambda d: d["spec"].__setitem__("dimension", 12),
        lambda d: d["spec"].__setitem__("metric", "dot"),
        lambda d: d.__setitem__("reserved_axis", 0),
        lambda d: d.__setitem__("provenance", "downloaded_model"),
        lambda d: d.pop("spec"),
    ],
)
def test_malformed_fixture_is_rejected(tmp_path: Path, change: Any) -> None:
    with pytest.raises(FixtureError):
        load_fixed_vectors(_write(tmp_path, _mutated(change)))


@pytest.mark.parametrize(
    "text",
    [
        '{"fixture_version": "fixed-vectors-v1", "fixture_version": "fixed-vectors-v1"}',
        '{"vector": NaN}',
        "not json",
    ],
)
def test_non_strict_json_is_rejected(tmp_path: Path, text: str) -> None:
    with pytest.raises(FixtureError):
        load_fixed_vectors(_write(tmp_path, text))


def test_missing_fixture_is_a_fixture_error(tmp_path: Path) -> None:
    with pytest.raises(FixtureError, match="file not found"):
        load_fixed_vectors(tmp_path / "missing.json")


# --- offline -------------------------------------------------------------------------------


def test_importing_week06_modules_does_not_import_chromadb() -> None:
    code = (
        "import sys; import agentic_ai_lab.rag.vector_store, agentic_ai_lab.rag.retrieval, "
        "agentic_ai_lab.api.main; print('chromadb' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=REPO_ROOT
    )
    assert result.stdout.strip() == "False"
