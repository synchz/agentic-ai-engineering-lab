"""Parser adapters: plain text, Markdown and a minimal text-layer PDF reader.

Each parser turns raw bytes into normalized text plus `Section` records with provenance:

- Markdown: one section per ATX heading (`#` to `######`), plus a leading section with no
  heading if text comes before the first heading. Headings inside fenced code blocks are not
  headings. Setext headings (underlined with `===`) are not recognized.
- Plain text: one section per paragraph (blocks separated by blank lines).
- PDF: one section per page, with the page number. See `parse_pdf` for the supported subset.

Nothing is dropped silently: invalid UTF-8, control characters, an unterminated code fence,
an unreadable PDF, a page without a text layer or an empty result raise a typed
`IngestionError`. Messages name the source and a position, never document text.

Normalization (see `NormalizationReport`) happens before sections are found, so every offset
refers to the normalized text that chunks are cut from.
"""

from __future__ import annotations

import re
import unicodedata
import zlib
from dataclasses import dataclass
from typing import Final

from agentic_ai_lab.rag.documents import NormalizationReport, Section
from agentic_ai_lab.rag.errors import (
    EmptyDocumentError,
    MalformedDocumentError,
    NoTextLayerError,
    OversizedDocumentError,
    UnsupportedFormatError,
)

MEDIA_TYPE_EXTENSIONS: Final[dict[str, str]] = {
    "text/markdown": ".md",
    "text/plain": ".txt",
    "application/pdf": ".pdf",
}
"""The allowlist of formats. Anything else is rejected with `UnsupportedFormatError`."""

DEFAULT_MAX_PDF_PAGES: Final = 20
_ALLOWED_CONTROLS: Final = frozenset("\n\r\t")
_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(\S.*?)(?:[ \t]+#+)?[ \t]*$")
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_BLANK_LINES = re.compile(r"\n[ \t]*\n(?:[ \t]*\n)*")


@dataclass(frozen=True, slots=True)
class ParsedContent:
    """Normalized text and its sections, before manifest identity is attached."""

    text: str
    sections: tuple[Section, ...]
    normalization: NormalizationReport
    page_count: int | None = None


def parse_bytes(
    data: bytes, media_type: str, source: str, *, max_pdf_pages: int = DEFAULT_MAX_PDF_PAGES
) -> ParsedContent:
    """Dispatch on the declared media type. Unknown types raise `UnsupportedFormatError`."""
    if media_type == "text/markdown":
        return parse_markdown(data, source)
    if media_type == "text/plain":
        return parse_plain_text(data, source)
    if media_type == "application/pdf":
        return parse_pdf(data, source, max_pages=max_pdf_pages)
    raise UnsupportedFormatError(source, f"media type {media_type!r} is not supported")


# --- text decoding and normalization ------------------------------------------------------


def decode_utf8(data: bytes, source: str) -> str:
    """Strict UTF-8. A control character other than tab, LF or CR is malformed input."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as err:
        raise MalformedDocumentError(
            source, f"not valid UTF-8 (first bad byte at offset {err.start})"
        ) from None
    for offset, char in enumerate(text):
        if unicodedata.category(char) == "Cc" and char not in _ALLOWED_CONTROLS:
            raise MalformedDocumentError(
                source, f"control character U+{ord(char):04X} at character {offset}"
            )
    return text


def normalize_text(text: str) -> tuple[str, NormalizationReport]:
    """Remove a leading BOM, convert CRLF/CR to LF and apply NFC. Returns text and report."""
    bom_removed = text.startswith("﻿")
    if bom_removed:
        text = text[1:]
    converted = text.count("\r\n")
    text = text.replace("\r\n", "\n")
    converted += text.count("\r")
    text = text.replace("\r", "\n")
    normalized = unicodedata.normalize("NFC", text)
    report = NormalizationReport(
        bom_removed=bom_removed,
        line_endings_converted=converted,
        unicode_changed=normalized != text,
    )
    return normalized, report


def _decode_and_normalize(data: bytes, source: str) -> tuple[str, NormalizationReport]:
    if not data:
        raise EmptyDocumentError(source, "file is empty")
    text, report = normalize_text(decode_utf8(data, source))
    if not text.strip():
        raise EmptyDocumentError(source, "no text after normalization")
    return text, report


def _trimmed(text: str, start: int, end: int) -> tuple[int, int]:
    """Shrink [start, end) to exclude leading and trailing whitespace."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def paragraph_spans(text: str, start: int = 0, end: int | None = None) -> list[tuple[int, int]]:
    """Blank-line-separated paragraphs inside text[start:end], as trimmed (start, end) pairs."""
    stop = len(text) if end is None else end
    spans: list[tuple[int, int]] = []
    cursor = start
    for match in _BLANK_LINES.finditer(text, start, stop):
        s, e = _trimmed(text, cursor, match.start())
        if e > s:
            spans.append((s, e))
        cursor = match.end()
    s, e = _trimmed(text, cursor, stop)
    if e > s:
        spans.append((s, e))
    return spans


# --- plain text and Markdown --------------------------------------------------------------


def parse_plain_text(data: bytes, source: str) -> ParsedContent:
    """Plain text: one section per paragraph, no headings."""
    text, report = _decode_and_normalize(data, source)
    sections = tuple(
        Section(index=i, heading=None, level=0, page=None, char_start=s, char_end=e)
        for i, (s, e) in enumerate(paragraph_spans(text), start=1)
    )
    return ParsedContent(text=text, sections=sections, normalization=report)


def parse_markdown(data: bytes, source: str) -> ParsedContent:
    """Markdown: one section per ATX heading, keeping heading text and level."""
    text, report = _decode_and_normalize(data, source)
    starts: list[tuple[int, str | None, int]] = []  # (offset, heading, level)
    fence: str | None = None
    fence_line = 0
    offset = 0
    for line_number, line in enumerate(text.split("\n"), start=1):
        fence_match = _FENCE.match(line)
        if fence is not None:
            if fence_match and fence_match.group(1)[0] == fence[0]:
                if len(fence_match.group(1)) >= len(fence):
                    fence = None
        elif fence_match:
            fence = fence_match.group(1)
            fence_line = line_number
        else:
            heading = _HEADING.match(line)
            if heading:
                starts.append((offset, heading.group(2), len(heading.group(1))))
        offset += len(line) + 1
    if fence is not None:
        raise MalformedDocumentError(
            source, f"unterminated code fence starting on line {fence_line}"
        )

    if not starts or text[: starts[0][0]].strip():
        starts.insert(0, (0, None, 0))
    sections: list[Section] = []
    for position, (start, heading, level) in enumerate(starts):
        end = starts[position + 1][0] if position + 1 < len(starts) else len(text)
        s, e = _trimmed(text, start, end)
        if e <= s:
            continue
        sections.append(
            Section(
                index=len(sections) + 1,
                heading=heading,
                level=level,
                page=None,
                char_start=s,
                char_end=e,
            )
        )
    return ParsedContent(text=text, sections=tuple(sections), normalization=report)


# --- minimal text-layer PDF ---------------------------------------------------------------

_OBJ_START = re.compile(rb"(\d+)\s+(\d+)\s+obj\b")
_STREAM = re.compile(rb"\bstream\r?\n")
_ENDOBJ = re.compile(rb"\bendobj\b")
_LENGTH = re.compile(rb"/Length\s+(\d+)(?!\s+\d+\s+R)")
_REF = re.compile(rb"(\d+)\s+\d+\s+R")
_TYPE_PAGE = re.compile(rb"/Type\s*/Page(?![A-Za-z])")
_TYPE_PAGES = re.compile(rb"/Type\s*/Pages\b")
_TYPE_CATALOG = re.compile(rb"/Type\s*/Catalog\b")
_FILTER = re.compile(rb"/Filter\s*(/[A-Za-z0-9]+|\[)")
_DELIMITERS: Final = b"()<>[]{}/%"
_WHITESPACE: Final = b" \t\r\n\f\x00"


@dataclass(frozen=True, slots=True)
class _PdfObject:
    header: bytes
    stream: bytes | None


def parse_pdf(data: bytes, source: str, *, max_pages: int = DEFAULT_MAX_PDF_PAGES) -> ParsedContent:
    """Extract text from a small, unencrypted, text-layer PDF, one section per page.

    Supported subset (enough for the committed synthetic fixtures, not general PDF):
    classic objects (no object or cross-reference streams), page tree with `/Kids`, content
    streams uncompressed or `/FlateDecode`, and text drawn with `Tj`, `TJ`, `'` and `"` in a
    single-byte font, decoded as Windows-1252. Line breaks come from `T*`, `Td`, `TD`, `Tm`,
    `'` and `"`; an empty line separates paragraphs. Positions and layout are not analyzed,
    so columns and tables are read in content-stream order.

    Rejected, with a typed error: a missing header or `%%EOF` (malformed or truncated),
    encryption, object streams, composite (`Type0`) fonts and other filters (unsupported),
    a page without extractable text (`NoTextLayerError`: scans need OCR, which is not
    implemented) and more than `max_pages` pages (`OversizedDocumentError`).
    """
    if not data:
        raise EmptyDocumentError(source, "file is empty")
    if not data.startswith(b"%PDF-"):
        raise MalformedDocumentError(source, "missing %PDF- header")
    if b"%%EOF" not in data[-1024:]:
        raise MalformedDocumentError(source, "missing %%EOF marker (truncated file?)")
    for marker, what in (
        (b"/Encrypt", "encrypted PDF"),
        (b"/ObjStm", "PDF object streams"),
        (b"/XRefStm", "PDF cross-reference streams"),
        (b"/Type0", "composite (Type0) fonts"),
    ):
        if marker in data:
            raise UnsupportedFormatError(source, f"{what} are not supported by this parser")

    objects = _read_objects(data, source)
    pages = _page_objects(objects, source)
    if not pages:
        raise MalformedDocumentError(source, "the page tree has no pages")
    if len(pages) > max_pages:
        raise OversizedDocumentError(source, f"{len(pages)} pages, the limit is {max_pages}")

    texts: list[str] = []
    changed = False
    converted = 0
    for page_number, page in enumerate(pages, start=1):
        raw = "\n".join(
            _content_text(_stream_data(objects, ref, source), source, page_number)
            for ref in _content_refs(page.header)
        )
        page_text, report = normalize_text(raw)
        changed = changed or report.unicode_changed
        converted += report.line_endings_converted
        page_text = "\n".join(line.rstrip() for line in page_text.split("\n")).strip()
        if not page_text:
            raise NoTextLayerError(
                source,
                f"page {page_number} has no extractable text; scanned pages need OCR, "
                "which is not supported",
            )
        texts.append(page_text)

    sections: list[Section] = []
    parts: list[str] = []
    cursor = 0
    for page_number, page_text in enumerate(texts, start=1):
        if parts:
            parts.append("\n\n")
            cursor += 2
        sections.append(
            Section(
                index=page_number,
                heading=None,
                level=0,
                page=page_number,
                char_start=cursor,
                char_end=cursor + len(page_text),
            )
        )
        parts.append(page_text)
        cursor += len(page_text)
    report = NormalizationReport(
        bom_removed=False, line_endings_converted=converted, unicode_changed=changed
    )
    return ParsedContent(
        text="".join(parts), sections=tuple(sections), normalization=report, page_count=len(pages)
    )


def _read_objects(data: bytes, source: str) -> dict[int, _PdfObject]:
    objects: dict[int, _PdfObject] = {}
    position = 0
    while (start := _OBJ_START.search(data, position)) is not None:
        number = int(start.group(1))
        body = start.end()
        end = _ENDOBJ.search(data, body)
        if end is None:
            raise MalformedDocumentError(source, f"object {number} has no endobj")
        stream = _STREAM.search(data, body, end.start())
        if stream is None:
            objects[number] = _PdfObject(header=data[body : end.start()], stream=None)
            position = end.end()
            continue
        header = data[body : stream.start()]
        length = _LENGTH.search(header)
        if length is None:
            raise MalformedDocumentError(
                source, f"object {number}: stream /Length must be a direct integer"
            )
        stream_start = stream.end()
        stream_end = stream_start + int(length.group(1))
        if not data[stream_end : stream_end + 32].lstrip().startswith(b"endstream"):
            raise MalformedDocumentError(source, f"object {number}: stream length is wrong")
        end = _ENDOBJ.search(data, stream_end)
        if end is None:
            raise MalformedDocumentError(source, f"object {number} has no endobj")
        objects[number] = _PdfObject(header=header, stream=data[stream_start:stream_end])
        position = end.end()
    if not objects:
        raise MalformedDocumentError(source, "no PDF objects found")
    return objects


def _page_objects(objects: dict[int, _PdfObject], source: str) -> list[_PdfObject]:
    catalogs = [o for o in objects.values() if _TYPE_CATALOG.search(o.header)]
    if len(catalogs) != 1:
        raise MalformedDocumentError(source, "expected exactly one /Catalog object")
    root = re.search(rb"/Pages\s+(\d+)\s+\d+\s+R", catalogs[0].header)
    if root is None:
        raise MalformedDocumentError(source, "the catalog has no /Pages reference")
    pages: list[_PdfObject] = []
    seen: set[int] = set()

    def visit(number: int, depth: int) -> None:
        if number in seen or depth > 16:
            raise MalformedDocumentError(source, "the page tree has a cycle or is too deep")
        seen.add(number)
        node = objects.get(number)
        if node is None:
            raise MalformedDocumentError(source, f"page tree object {number} is missing")
        if _TYPE_PAGES.search(node.header):
            kids = re.search(rb"/Kids\s*\[(.*?)\]", node.header, re.DOTALL)
            if kids is None:
                raise MalformedDocumentError(source, f"pages object {number} has no /Kids")
            for ref in _REF.finditer(kids.group(1)):
                visit(int(ref.group(1)), depth + 1)
        elif _TYPE_PAGE.search(node.header):
            pages.append(node)
        else:
            raise MalformedDocumentError(source, f"object {number} is not a page or page tree")

    visit(int(root.group(1)), 0)
    return pages


def _content_refs(page_header: bytes) -> list[int]:
    single = re.search(rb"/Contents\s+(\d+)\s+\d+\s+R", page_header)
    if single:
        return [int(single.group(1))]
    many = re.search(rb"/Contents\s*\[(.*?)\]", page_header, re.DOTALL)
    if many:
        return [int(ref.group(1)) for ref in _REF.finditer(many.group(1))]
    return []


def _stream_data(objects: dict[int, _PdfObject], number: int, source: str) -> bytes:
    obj = objects.get(number)
    if obj is None or obj.stream is None:
        raise MalformedDocumentError(source, f"content stream object {number} is missing")
    filters = _FILTER.search(obj.header)
    if filters is None:
        return obj.stream
    if filters.group(1) != b"/FlateDecode":
        name = filters.group(1).decode("ascii", "replace")
        raise UnsupportedFormatError(source, f"stream filter {name} is not supported")
    try:
        return zlib.decompress(obj.stream)
    except zlib.error:
        raise MalformedDocumentError(
            source, f"content stream object {number} cannot be decompressed"
        ) from None


class _ContentLexer:
    """Tokens of a PDF content stream: strings (bytes), numbers, names, arrays, operators."""

    def __init__(self, data: bytes, source: str, page: int) -> None:
        self.data = data
        self.i = 0
        self.source = source
        self.page = page

    def fail(self, reason: str) -> MalformedDocumentError:
        return MalformedDocumentError(self.source, f"page {self.page}: {reason}")

    def tokens(self) -> list[object]:
        """Return a flat token list; arrays become Python lists."""
        out: list[object] = []
        stack: list[list[object]] = []
        data = self.data
        while self.i < len(data):
            c = data[self.i]
            if c in _WHITESPACE:
                self.i += 1
            elif c == ord("%"):
                while self.i < len(data) and data[self.i] not in b"\r\n":
                    self.i += 1
            elif c == ord("("):
                self._emit(out, stack, self._literal())
            elif data.startswith(b"<<", self.i):
                self._skip_dict()
            elif c == ord("<"):
                self._emit(out, stack, self._hex())
            elif c == ord("["):
                stack.append([])
                self.i += 1
            elif c == ord("]"):
                if not stack:
                    raise self.fail("unbalanced ]")
                array = stack.pop()
                self.i += 1
                self._emit(out, stack, array)
            elif c == ord("/"):
                self.i += 1
                self._emit(out, stack, ("name", self._word()))
            else:
                word = self._word()
                if not word:
                    raise self.fail(f"unexpected byte 0x{c:02x}")
                number = _number(word)
                if number is not None:
                    self._emit(out, stack, number)
                    continue
                if stack:
                    raise self.fail("operator inside an array")
                out.append(("op", word))
                if word == "BI":
                    end = self.data.find(b"EI", self.i)
                    if end < 0:
                        raise self.fail("inline image without EI")
                    self.i = end + 2
        if stack:
            raise self.fail("unbalanced [")
        return out

    @staticmethod
    def _emit(out: list[object], stack: list[list[object]], value: object) -> None:
        (stack[-1] if stack else out).append(value)

    def _word(self) -> str:
        start = self.i
        while (
            self.i < len(self.data)
            and self.data[self.i] not in _WHITESPACE
            and self.data[self.i] not in _DELIMITERS
        ):
            self.i += 1
        return self.data[start : self.i].decode("latin-1")

    def _skip_dict(self) -> None:
        end = self.data.find(b">>", self.i + 2)
        if end < 0:
            raise self.fail("unterminated dictionary")
        self.i = end + 2

    def _hex(self) -> bytes:
        end = self.data.find(b">", self.i)
        if end < 0:
            raise self.fail("unterminated hex string")
        digits = bytes(b for b in self.data[self.i + 1 : end] if b not in _WHITESPACE)
        self.i = end + 1
        if len(digits) % 2:
            digits += b"0"
        try:
            return bytes.fromhex(digits.decode("ascii"))
        except (ValueError, UnicodeDecodeError):
            raise self.fail("invalid hex string") from None

    def _literal(self) -> bytes:
        escapes = {ord("n"): b"\n", ord("r"): b"\r", ord("t"): b"\t", ord("b"): b"\b"}
        escapes[ord("f")] = b"\f"
        data = self.data
        self.i += 1
        depth = 1
        out = bytearray()
        while self.i < len(data):
            c = data[self.i]
            if c == ord("\\"):
                self.i += 1
                if self.i >= len(data):
                    break
                e = data[self.i]
                if e in escapes:
                    out += escapes[e]
                    self.i += 1
                elif ord("0") <= e <= ord("7"):
                    digits = data[self.i : self.i + 3]
                    count = 0
                    while count < len(digits) and ord("0") <= digits[count] <= ord("7"):
                        count += 1
                    out.append(int(digits[:count], 8) & 0xFF)
                    self.i += count
                elif e in b"\r\n":
                    self.i += 2 if data[self.i : self.i + 2] == b"\r\n" else 1
                else:
                    out.append(e)
                    self.i += 1
                continue
            if c == ord("("):
                depth += 1
            elif c == ord(")"):
                depth -= 1
                if depth == 0:
                    self.i += 1
                    return bytes(out)
            out.append(c)
            self.i += 1
        raise self.fail("unterminated string")


def _content_text(stream: bytes, source: str, page: int) -> str:
    lexer = _ContentLexer(stream, source, page)
    lines: list[str] = []
    current: list[str] = []
    operands: list[object] = []

    def show(value: object) -> None:
        if isinstance(value, bytes):
            current.append(_decode_pdf_string(value, lexer))
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, bytes):
                    current.append(_decode_pdf_string(item, lexer))
                elif isinstance(item, float) and item < -200:
                    current.append(" ")

    def newline() -> None:
        lines.append("".join(current))
        current.clear()

    for token in lexer.tokens():
        if not (isinstance(token, tuple) and token[0] == "op"):
            operands.append(token)
            continue
        op = token[1]
        if op in ("Tj", "TJ") and operands:
            show(operands[-1])
        elif op in ("'", '"') and operands:
            newline()
            show(operands[-1])
        elif op == "T*" or op == "Tm":
            newline()
        elif op in ("Td", "TD") and len(operands) >= 2:
            if operands[-1] != 0.0:
                newline()
        elif op == "ET" and current:
            newline()
        operands.clear()
    if current:
        newline()
    return "\n".join(lines)


def _number(word: str) -> float | None:
    try:
        return float(word)
    except ValueError:
        return None


def _decode_pdf_string(value: bytes, lexer: _ContentLexer) -> str:
    try:
        return value.decode("cp1252")
    except UnicodeDecodeError:
        raise lexer.fail("text uses bytes outside the single-byte encoding") from None
