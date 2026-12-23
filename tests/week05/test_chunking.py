"""Fixed-size and structural chunkers: overlap, source mapping, boundaries and stable IDs."""

from __future__ import annotations

import pytest
from pydantic import ValidationError
from week05_support import MARKDOWN, POLICY_DIR, main_manifest, make_entry

from agentic_ai_lab.rag.chunking import (
    FixedSizeChunker,
    StructuralChunker,
    chunk_document,
    chunk_stats,
)
from agentic_ai_lab.rag.documents import Chunk, Document, check_lineage, text_digest
from agentic_ai_lab.rag.ingestion import IngestionLimits, build_document, read_source

FIXED = FixedSizeChunker(size=300, overlap=60)
STRUCTURAL = StructuralChunker(max_chars=400)


def _fixture_documents() -> list[Document]:
    limits = IngestionLimits()
    return [
        build_document(entry, read_source(entry, POLICY_DIR, limits))
        for entry in main_manifest().documents
    ]


DOCUMENTS = _fixture_documents()


def _document(data: bytes, **overrides: object) -> Document:
    return build_document(make_entry(data, **overrides), data)


def _by_key(key: str) -> Document:
    return next(d for d in DOCUMENTS if d.key == key)


# --- fixed-size ---------------------------------------------------------------------------


@pytest.mark.parametrize(("size", "overlap"), [(300, 60), (100, 0), (50, 49), (7, 3)])
def test_fixed_windows_have_exact_size_step_and_overlap(size: int, overlap: int) -> None:
    chunker = FixedSizeChunker(size=size, overlap=overlap)
    for document in DOCUMENTS:
        chunks = chunk_document(document, chunker)
        starts = [c.locator.char_start for c in chunks]
        assert starts == list(range(0, len(starts) * (size - overlap), size - overlap))
        assert all(len(c.text) == size for c in chunks[:-1])
        assert 1 <= len(chunks[-1].text) <= size
        assert chunks[-1].locator.char_end == len(document.text)
        for first, second in zip(chunks, chunks[1:], strict=False):
            shared = first.locator.char_end - second.locator.char_start
            assert shared == overlap
            if overlap:
                assert first.text[-overlap:] == second.text[:overlap]


def test_fixed_overlap_duplicates_exactly_the_overlapping_characters() -> None:
    chunks = [c for d in DOCUMENTS for c in chunk_document(d, FIXED)]
    stats = chunk_stats(FIXED.strategy, DOCUMENTS, chunks)
    expected = 0
    for document in DOCUMENTS:
        own = [c for c in chunks if c.locator.source_uri == document.source_uri]
        expected += sum(
            a.locator.char_end - b.locator.char_start for a, b in zip(own, own[1:], strict=False)
        )
    assert stats.duplicated_chars == expected > 0
    assert stats.stored_chars == stats.source_chars + stats.duplicated_chars
    assert stats.uncovered_chars == 0


def test_short_document_is_one_fixed_chunk() -> None:
    document = _document(b"Tiny fictional rule.\n")
    chunks = chunk_document(document, FixedSizeChunker(size=300, overlap=60))
    assert len(chunks) == 1 and chunks[0].text == document.text


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (10, 10), (10, 11), (10, -1)])
def test_fixed_chunker_rejects_bad_settings(size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        FixedSizeChunker(size=size, overlap=overlap)


# --- structural ---------------------------------------------------------------------------


def test_structural_chunks_never_cross_a_section() -> None:
    for document in DOCUMENTS:
        for chunk in chunk_document(document, STRUCTURAL):
            assert len(chunk.sections_spanned) == 1
            section = document.section(chunk.locator.section_index)
            assert section.char_start <= chunk.locator.char_start
            assert chunk.locator.char_end <= section.char_end
            assert chunk.locator.section_heading == section.heading
            assert chunk.locator.page == section.page


def test_structural_chunks_respect_the_limit_and_cover_every_paragraph() -> None:
    chunks = [c for d in DOCUMENTS for c in chunk_document(d, STRUCTURAL)]
    stats = chunk_stats(STRUCTURAL.strategy, DOCUMENTS, chunks)
    assert stats.max_chars <= 400
    assert stats.duplicated_chars == 0
    assert stats.uncovered_chars == 0
    assert stats.cross_section == 0
    assert stats.mid_word_cuts == 0


def test_structural_packs_whole_paragraphs_up_to_the_limit() -> None:
    data = b"# T\n\n" + b"\n\n".join(b"Paragraph %d has words." % n for n in range(6)) + b"\n"
    document = _document(data)
    chunks = chunk_document(document, StructuralChunker(max_chars=60))
    assert all(len(c.text) <= 60 for c in chunks)
    for chunk in chunks:
        assert not chunk.text.startswith((" ", "\n")) and not chunk.text.endswith((" ", "\n"))
        assert chunk.text.split("\n\n")[-1].endswith(".") or chunk.text == "# T"
    joined = "".join(c.text for c in chunks)
    assert joined.count("Paragraph") == 6


def test_structural_splits_a_long_paragraph_at_sentence_ends() -> None:
    sentence = b"This fictional sentence has some words. "
    document = _document(b"# T\n\n" + sentence * 8 + b"\n")
    chunks = chunk_document(document, StructuralChunker(max_chars=100))
    body = [c for c in chunks if c.text != "# T"]
    assert len(body) > 1
    assert all(len(c.text) <= 100 for c in chunks)
    assert all(c.text.endswith("words.") for c in body)


def test_structural_hard_cuts_only_a_word_longer_than_the_limit() -> None:
    document = _document(b"# T\n\n" + b"x" * 50 + b"\n")
    chunks = chunk_document(document, StructuralChunker(max_chars=20))
    assert [len(c.text) for c in chunks] == [3, 20, 20, 10]


def test_structural_chunker_rejects_tiny_limits() -> None:
    with pytest.raises(ValueError):
        StructuralChunker(max_chars=10)


def test_pdf_structural_chunks_are_per_page() -> None:
    pdf = _by_key("tenant-a/policy-05")
    chunks = chunk_document(pdf, STRUCTURAL)
    assert {c.locator.page for c in chunks} == {1, 2}
    assert all(c.locator.uri.endswith(f"#page-{c.locator.page}") for c in chunks)
    page_two = [c for c in chunks if c.locator.page == 2]
    assert page_two[0].text.startswith("3. Discrepancies.")


def test_fixed_chunks_crossing_pages_report_every_page() -> None:
    pdf = _by_key("tenant-a/policy-05")
    crossing = [c for c in chunk_document(pdf, FIXED) if len(c.sections_spanned) > 1]
    assert crossing and all(c.sections_spanned == (1, 2) for c in crossing)


def test_exception_sentence_survives_overlap_and_structure_but_not_plain_windows() -> None:
    a1 = _by_key("tenant-a/policy-01")
    sentence = "Exception: when the cardholder reports suspected fraud"
    whole = a1.text[a1.text.index(sentence) : a1.text.index("120 calendar days.") + 18]

    def intact(chunker: object) -> bool:
        return any(whole in c.text for c in chunk_document(a1, chunker))  # type: ignore[arg-type]

    assert intact(FIXED)
    assert not intact(FixedSizeChunker(size=300, overlap=0))
    assert intact(STRUCTURAL)


# --- shared guarantees --------------------------------------------------------------------


@pytest.mark.parametrize("chunker", [FIXED, STRUCTURAL], ids=lambda c: c.strategy)
def test_every_chunk_maps_to_its_source_slice(chunker: object) -> None:
    for document in DOCUMENTS:
        for chunk in chunk_document(document, chunker):  # type: ignore[arg-type]
            start, end = chunk.locator.char_start, chunk.locator.char_end
            assert document.text[start:end] == chunk.text
            assert check_lineage(document, chunk)
            assert chunk.content_hash == text_digest(chunk.text)
            assert chunk.document_content_hash == document.content_hash
            assert chunk.metadata == document.metadata
            assert chunk.locator.source_uri == document.source_uri


@pytest.mark.parametrize("chunker", [FIXED, STRUCTURAL], ids=lambda c: c.strategy)
def test_chunk_ids_are_stable_unique_and_version_bound(chunker: object) -> None:
    first = [c for d in DOCUMENTS for c in chunk_document(d, chunker)]  # type: ignore[arg-type]
    second = [c for d in _fixture_documents() for c in chunk_document(d, chunker)]  # type: ignore[arg-type]
    assert first == second
    ids = [c.chunk_id for c in first]
    assert len(ids) == len(set(ids))
    for chunk in first:
        assert chunk.chunk_id.startswith(
            f"{chunk.tenant_id}/{chunk.document_id}/v{chunk.version}/{chunk.strategy}/"
        )


def test_same_text_in_two_tenants_gives_distinct_chunk_ids() -> None:
    a = _document(MARKDOWN, tenant_id="tenant-a")
    b = _document(MARKDOWN, tenant_id="tenant-b")
    ids_a = {c.chunk_id for c in chunk_document(a, STRUCTURAL)}
    ids_b = {c.chunk_id for c in chunk_document(b, STRUCTURAL)}
    assert ids_a.isdisjoint(ids_b)
    assert [c.content_hash for c in chunk_document(a, STRUCTURAL)] == [
        c.content_hash for c in chunk_document(b, STRUCTURAL)
    ]


def test_lineage_check_detects_another_version() -> None:
    v1 = _document(MARKDOWN)
    v2 = _document(MARKDOWN, version=2)
    chunk = chunk_document(v1, STRUCTURAL)[0]
    assert check_lineage(v1, chunk)
    assert not check_lineage(v2, chunk)


def test_chunk_model_rejects_inconsistent_values() -> None:
    chunk = chunk_document(_document(MARKDOWN), STRUCTURAL)[0]
    values = chunk.model_dump()
    values["locator"] = chunk.locator
    values["metadata"] = chunk.metadata
    with pytest.raises(ValidationError, match="chunk_id"):
        Chunk(**{**values, "chunk_id": "tenant-t/doc-01/v1/structural-400/9999"})
    with pytest.raises(ValidationError, match="content_hash"):
        Chunk(**{**values, "text": chunk.text[:-1] + "X"})
    with pytest.raises(ValidationError, match="length"):
        Chunk(**{**values, "text": chunk.text + "!", "content_hash": text_digest(chunk.text + "!")})


def test_stats_measure_a_known_split() -> None:
    document = _document(b"Title\n\nAlpha beta gamma.\n", path="doc-01-v1.txt")
    chunks = chunk_document(document, FixedSizeChunker(size=10, overlap=2))
    stats = chunk_stats("fixed-10-2", [document], chunks)
    assert stats.chunks == len(chunks) == 3
    assert stats.source_chars == len(document.text) == 25
    assert stats.duplicated_chars == 4
    assert stats.cross_section == 1
    assert stats.mid_word_cuts > 0
