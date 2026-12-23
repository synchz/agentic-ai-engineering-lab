"""Parser adapters: provenance, Unicode normalization and visible failures."""

from __future__ import annotations

import re
import unicodedata

import pytest
from week05_support import MARKDOWN, POLICY_DIR

from agentic_ai_lab.rag.errors import (
    EmptyDocumentError,
    MalformedDocumentError,
    NoTextLayerError,
    OversizedDocumentError,
    UnsupportedFormatError,
)
from agentic_ai_lab.rag.parsing import (
    normalize_text,
    paragraph_spans,
    parse_bytes,
    parse_markdown,
    parse_pdf,
    parse_plain_text,
)
from labs.week05.build_pdf_fixtures import (
    CASH_HANDLING_PAGES,
    build_pdf,
    fixture_files,
    scanned_page_content,
    text_content,
)

SRC = "synthetic://tenant-t/doc-01/v1"


# --- normalization ------------------------------------------------------------------------


def test_normalization_is_reported() -> None:
    text, report = normalize_text("﻿Café\r\nline\rend")
    assert text == "Café\nline\nend"
    assert report.bom_removed is True
    assert report.line_endings_converted == 2
    assert report.unicode_changed is True
    assert report.form == "NFC"
    assert report.changed


def test_normalization_of_clean_text_reports_nothing() -> None:
    text, report = normalize_text("plain\ntext")
    assert text == "plain\ntext"
    assert not report.changed


def test_normalization_is_idempotent_and_deterministic() -> None:
    once, _ = normalize_text("é\r\nﬁ")
    twice, report = normalize_text(once)
    assert once == twice
    assert not report.changed
    assert "ﬁ" in once  # NFC keeps the ligature; NFKC would rewrite it


def test_fixture_with_decomposed_accent_is_composed() -> None:
    data = (POLICY_DIR / "tenant-a" / "policy-03-v1.txt").read_bytes()
    assert "é".encode() in data
    parsed = parse_plain_text(data, SRC)
    assert parsed.normalization.unicode_changed
    assert "Café Rewards" in parsed.text
    assert unicodedata.is_normalized("NFC", parsed.text)


def test_fixture_with_bom_and_crlf_is_normalized() -> None:
    data = (POLICY_DIR / "tenant-b" / "policy-03-v1.txt").read_bytes()
    assert data.startswith(b"\xef\xbb\xbf") and b"\r\n" in data
    parsed = parse_plain_text(data, SRC)
    assert parsed.normalization.bom_removed
    assert parsed.normalization.line_endings_converted == 9
    assert "\r" not in parsed.text and not parsed.text.startswith("﻿")


# --- Markdown and text --------------------------------------------------------------------


def test_markdown_sections_keep_headings_levels_and_offsets() -> None:
    parsed = parse_markdown(MARKDOWN, SRC)
    assert [(s.index, s.heading, s.level) for s in parsed.sections] == [
        (1, "Test Policy", 1),
        (2, "1. Rule", 2),
        (3, "2. Exception", 2),
    ]
    for section in parsed.sections:
        part = parsed.text[section.char_start : section.char_end]
        assert part == part.strip()
        if section.heading:
            assert part.startswith("#") and section.heading in part.split("\n")[0]
    assert all(s.page is None for s in parsed.sections)


def test_markdown_text_before_the_first_heading_is_its_own_section() -> None:
    parsed = parse_markdown(b"Preamble line.\n\n# Title\n\nBody.\n", SRC)
    assert [(s.heading, s.level) for s in parsed.sections] == [(None, 0), ("Title", 1)]


def test_markdown_headings_inside_code_fences_are_not_sections() -> None:
    data = b"# Real\n\n```\n# not a heading\n```\n\n## Also real\n\ntext\n"
    parsed = parse_markdown(data, SRC)
    assert [s.heading for s in parsed.sections] == ["Real", "Also real"]


def test_markdown_closing_hashes_are_not_part_of_the_heading() -> None:
    parsed = parse_markdown(b"## Fees ##\n\nbody\n", SRC)
    assert parsed.sections[0].heading == "Fees"


def test_markdown_unterminated_fence_is_malformed() -> None:
    with pytest.raises(MalformedDocumentError, match="unterminated code fence starting on line 3"):
        parse_markdown(b"# T\n\n```\ncode\n", SRC)


def test_plain_text_paragraphs_become_sections() -> None:
    parsed = parse_plain_text(b"Title\n\nFirst para\nstill first.\n\n\n  Second para.  \n", SRC)
    texts = [parsed.text[s.char_start : s.char_end] for s in parsed.sections]
    assert texts == ["Title", "First para\nstill first.", "Second para."]
    assert all(s.heading is None and s.level == 0 for s in parsed.sections)


def test_paragraph_spans_respect_bounds() -> None:
    text = "a\n\nbb\n \ncc"
    assert paragraph_spans(text) == [(0, 1), (3, 5), (8, 10)]
    assert paragraph_spans(text, 3, 10) == [(3, 5), (8, 10)]


@pytest.mark.parametrize("parser", [parse_markdown, parse_plain_text])
def test_empty_and_whitespace_only_input_is_rejected(parser) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(EmptyDocumentError, match="file is empty"):
        parser(b"", SRC)
    with pytest.raises(EmptyDocumentError, match="no text after normalization"):
        parser(b" \r\n\t\n", SRC)


@pytest.mark.parametrize("parser", [parse_markdown, parse_plain_text])
def test_invalid_utf8_is_malformed_with_position_not_content(parser) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(MalformedDocumentError) as info:
        parser(b"secret words \xff\xfe", SRC)
    assert "offset 13" in str(info.value)
    assert "secret" not in str(info.value)
    assert info.value.code == "malformed"


def test_control_characters_are_malformed() -> None:
    with pytest.raises(MalformedDocumentError, match="U\\+0000"):
        parse_plain_text(b"abc\x00def", SRC)
    with pytest.raises(MalformedDocumentError, match="U\\+001B"):
        parse_markdown(b"# T\n\x1b[31m", SRC)


def test_parse_bytes_rejects_unknown_media_types() -> None:
    with pytest.raises(UnsupportedFormatError) as info:
        parse_bytes(b"<html></html>", "text/html", SRC)
    assert info.value.code == "unsupported_format"


# --- PDF ----------------------------------------------------------------------------------


def test_text_layer_pdf_keeps_page_numbers() -> None:
    data = (POLICY_DIR / "tenant-a" / "policy-05-v1.pdf").read_bytes()
    parsed = parse_pdf(data, SRC)
    assert parsed.page_count == 2
    assert [(s.index, s.page) for s in parsed.sections] == [(1, 1), (2, 2)]
    page_one = parsed.text[parsed.sections[0].char_start : parsed.sections[0].char_end]
    page_two = parsed.text[parsed.sections[1].char_start : parsed.sections[1].char_end]
    assert page_one.startswith("Branch Cash Handling Policy\n\nSynthetic policy")
    assert "2. Teller limit. A teller drawer holds at most 8,000.00" in page_one
    assert page_two.startswith("3. Discrepancies.")
    assert "Discrepancies" not in page_one
    assert page_two.endswith("locked by the manager on duty.")


def test_pdf_lines_and_paragraphs_follow_the_content_stream() -> None:
    parsed = parse_pdf(build_pdf([text_content(CASH_HANDLING_PAGES[1])]), SRC)
    assert parsed.text == "\n".join(CASH_HANDLING_PAGES[1])


def test_flate_compressed_pdf_gives_the_same_text() -> None:
    pages = [text_content(page) for page in CASH_HANDLING_PAGES]
    plain = parse_pdf(build_pdf(pages), SRC)
    compressed = parse_pdf(build_pdf(pages, compress=True), SRC)
    assert compressed.text == plain.text
    assert compressed.sections == plain.sections


def test_pdf_string_escapes_are_decoded() -> None:
    content = b"BT (a\\(b\\)c \\\\ \\101\\t) Tj ET\nBT [(Lim) -300 (it)] TJ ET\n"
    parsed = parse_pdf(build_pdf([content]), SRC)
    assert parsed.text == "a(b)c \\ A\nLim it"


def test_scanned_pdf_has_no_text_layer() -> None:
    data = (POLICY_DIR / "variants" / "tenant-a-policy-11-v1.pdf").read_bytes()
    with pytest.raises(NoTextLayerError, match="page 1 has no extractable text") as info:
        parse_pdf(data, SRC)
    assert info.value.code == "no_text_layer"


def test_a_single_page_without_text_rejects_the_whole_pdf() -> None:
    data = build_pdf([text_content(["page one text"]), scanned_page_content()], image_page=True)
    with pytest.raises(NoTextLayerError, match="page 2"):
        parse_pdf(data, SRC)


def test_truncated_pdf_is_malformed() -> None:
    data = (POLICY_DIR / "variants" / "tenant-a-policy-10-v1.pdf").read_bytes()
    with pytest.raises(MalformedDocumentError, match="EOF"):
        parse_pdf(data, SRC)


@pytest.mark.parametrize(
    ("data", "error", "message"),
    [
        (b"", EmptyDocumentError, "empty"),
        (b"not a pdf %%EOF", MalformedDocumentError, "header"),
        (b"%PDF-1.4\n%%EOF\n", MalformedDocumentError, "no PDF objects"),
        (
            b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\n%%EOF",
            MalformedDocumentError,
            "/Pages",
        ),
        (b"%PDF-1.4\n1 0 obj << /Encrypt 2 0 R >> endobj %%EOF", UnsupportedFormatError, "encrypt"),
        (b"%PDF-1.4\n1 0 obj << /Type /ObjStm >> endobj %%EOF", UnsupportedFormatError, "object"),
        (b"%PDF-1.4\n1 0 obj << /Subtype /Type0 >> endobj %%EOF", UnsupportedFormatError, "Type0"),
    ],
)
def test_bad_pdfs_fail_with_typed_errors(data: bytes, error: type, message: str) -> None:
    with pytest.raises(error, match=f"(?i){message}"):
        parse_pdf(data, SRC)


def test_wrong_stream_length_is_malformed() -> None:
    data = build_pdf([text_content(["hello"])])
    length = re.search(rb"/Length (\d+) >>\nstream\nBT", data)
    assert length is not None
    data = data.replace(length.group(0), length.group(0).replace(length.group(1), b"40"))
    with pytest.raises(MalformedDocumentError, match="stream length"):
        parse_pdf(data, SRC)


def test_unbalanced_string_in_content_is_malformed() -> None:
    with pytest.raises(MalformedDocumentError, match="unterminated string"):
        parse_pdf(build_pdf([b"BT (never closed Tj ET\n"]), SRC)


def test_corrupt_flate_stream_is_malformed() -> None:
    data = build_pdf([text_content(["hello"])], compress=True)
    start = data.index(b"stream\n") + len(b"stream\n")
    corrupt = data[:start] + b"\x00\x01\x02" + data[start + 3 :]
    with pytest.raises(MalformedDocumentError, match="decompressed"):
        parse_pdf(corrupt, SRC)


def test_too_many_pages_is_oversized() -> None:
    data = build_pdf([text_content([f"page {n}"]) for n in range(3)])
    with pytest.raises(OversizedDocumentError, match="3 pages, the limit is 2"):
        parse_pdf(data, SRC, max_pages=2)


def test_pdf_fixture_builder_reproduces_the_committed_files() -> None:
    for relative, data in fixture_files().items():
        assert (POLICY_DIR / relative).read_bytes() == data, relative
