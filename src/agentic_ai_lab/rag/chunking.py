"""Two chunkers on the same documents: fixed-size with overlap, and structural.

Length unit: **characters** (Python `str` code points) of the normalized document text. Not
bytes and not model tokens; a later week can map characters to tokens for a given tokenizer.

- `FixedSizeChunker(size, overlap)`: windows of `size` characters, each starting
  `size - overlap` characters after the previous one, over the whole text. Simple and
  predictable, but it cuts through words, sentences and sections, and the overlap stores the
  same characters twice.
- `StructuralChunker(max_chars)`: never crosses a section (Markdown heading section, text
  paragraph or PDF page). Inside a section it packs whole paragraphs up to `max_chars`. A
  paragraph longer than that is split recursively at the last sentence end, then the last
  line break, then the last space before the limit, and only as a last resort mid-word.

Both return chunks whose text is exactly `document.text[char_start:char_end]`, with IDs from
`make_chunk_id`, so the same document and settings always produce the same chunks and IDs.
"""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from agentic_ai_lab.rag.documents import (
    Chunk,
    Document,
    SourceLocator,
    make_chunk_id,
    text_digest,
)
from agentic_ai_lab.rag.parsing import paragraph_spans


class Chunker(Protocol):
    @property
    def strategy(self) -> str: ...

    def spans(self, document: Document) -> list[tuple[int, int]]: ...


@dataclass(frozen=True, slots=True)
class FixedSizeChunker:
    """Fixed windows of `size` characters with `overlap` characters shared by neighbours."""

    size: int = 300
    overlap: int = 60

    def __post_init__(self) -> None:
        if self.size < 1:
            raise ValueError("size must be at least 1")
        if not 0 <= self.overlap < self.size:
            raise ValueError("overlap must be at least 0 and smaller than size")

    @property
    def strategy(self) -> str:
        return f"fixed-{self.size}-{self.overlap}"

    def spans(self, document: Document) -> list[tuple[int, int]]:
        length = len(document.text)
        step = self.size - self.overlap
        spans: list[tuple[int, int]] = []
        start = 0
        while True:
            end = min(start + self.size, length)
            spans.append((start, end))
            if end == length:
                return spans
            start += step


@dataclass(frozen=True, slots=True)
class StructuralChunker:
    """Whole paragraphs packed up to `max_chars`, never across a section boundary."""

    max_chars: int = 400

    def __post_init__(self) -> None:
        if self.max_chars < 20:
            raise ValueError("max_chars must be at least 20")

    @property
    def strategy(self) -> str:
        return f"structural-{self.max_chars}"

    def spans(self, document: Document) -> list[tuple[int, int]]:
        text = document.text
        spans: list[tuple[int, int]] = []
        for section in document.sections:
            pieces: list[tuple[int, int]] = []
            for start, end in paragraph_spans(text, section.char_start, section.char_end):
                pieces.extend(_split_long(text, start, end, self.max_chars))
            group_start, group_end = pieces[0]
            for start, end in pieces[1:]:
                if end - group_start <= self.max_chars:
                    group_end = end
                else:
                    spans.append((group_start, group_end))
                    group_start, group_end = start, end
            spans.append((group_start, group_end))
        return spans


def _split_long(text: str, start: int, end: int, limit: int) -> list[tuple[int, int]]:
    """Split [start, end) into pieces of at most `limit` characters at natural boundaries."""
    pieces: list[tuple[int, int]] = []
    while end - start > limit:
        window = text[start : start + limit]
        cut = -1
        for separator in (". ", ".\n", "\n", " "):
            found = window.rfind(separator)
            if found > 0:
                cut = start + found + len(separator.rstrip())
                break
        if cut <= start:
            cut = start + limit
        piece_end = cut
        while piece_end > start and text[piece_end - 1].isspace():
            piece_end -= 1
        pieces.append((start, piece_end))
        start = cut
        while start < end and text[start].isspace():
            start += 1
    if end > start:
        pieces.append((start, end))
    return pieces


def chunk_document(document: Document, chunker: Chunker) -> tuple[Chunk, ...]:
    """Cut a document into chunks with stable IDs, locators and metadata."""
    chunks: list[Chunk] = []
    for ordinal, (start, end) in enumerate(chunker.spans(document)):
        spanned = tuple(
            s.index for s in document.sections if s.char_start < end and s.char_end > start
        )
        if not spanned:  # a window made only of the whitespace between two sections
            spanned = (max(s.index for s in document.sections if s.char_end <= start),)
        first = document.section(spanned[0])
        text = document.text[start:end]
        chunks.append(
            Chunk(
                chunk_id=make_chunk_id(
                    document.tenant_id,
                    document.document_id,
                    document.version,
                    chunker.strategy,
                    ordinal,
                ),
                tenant_id=document.tenant_id,
                document_id=document.document_id,
                version=document.version,
                title=document.title,
                strategy=chunker.strategy,
                ordinal=ordinal,
                text=text,
                locator=SourceLocator(
                    source_uri=document.source_uri,
                    section_index=first.index,
                    section_heading=first.heading,
                    page=first.page,
                    char_start=start,
                    char_end=end,
                ),
                sections_spanned=spanned,
                content_hash=text_digest(text),
                document_content_hash=document.content_hash,
                metadata=document.metadata,
            )
        )
    return tuple(chunks)


@dataclass(frozen=True, slots=True)
class ChunkStats:
    """Size distribution and boundary behaviour of one chunker over a set of documents.

    - `source_chars`: total characters of the documents.
    - `stored_chars`: total characters of all chunks; above `source_chars` means duplication.
    - `duplicated_chars`: characters stored more than once (overlap).
    - `uncovered_chars`: non-whitespace characters in no chunk (must be 0).
    - `cross_section`: chunks that span more than one section.
    - `mid_word_cuts`: chunk starts or ends that split a word (letter or digit on both sides).
    """

    strategy: str
    documents: int
    chunks: int
    min_chars: int
    median_chars: float
    mean_chars: float
    max_chars: int
    source_chars: int
    stored_chars: int
    duplicated_chars: int
    uncovered_chars: int
    cross_section: int
    mid_word_cuts: int

    @property
    def duplication_ratio(self) -> float:
        return self.stored_chars / self.source_chars


def chunk_stats(
    strategy: str, documents: Sequence[Document], chunks: Sequence[Chunk]
) -> ChunkStats:
    """Measure chunks produced by one strategy for the given documents."""
    by_key: dict[tuple[str, str, int], list[Chunk]] = {}
    for chunk in chunks:
        by_key.setdefault((chunk.tenant_id, chunk.document_id, chunk.version), []).append(chunk)
    lengths = [len(chunk.text) for chunk in chunks]
    duplicated = 0
    uncovered = 0
    mid_word = 0
    for document in documents:
        text = document.text
        counts = [0] * len(text)
        for chunk in by_key.get((document.tenant_id, document.document_id, document.version), []):
            start, end = chunk.locator.char_start, chunk.locator.char_end
            for position in range(start, end):
                counts[position] += 1
            if 0 < start and text[start - 1].isalnum() and text[start].isalnum():
                mid_word += 1
            if end < len(text) and text[end - 1].isalnum() and text[end].isalnum():
                mid_word += 1
        duplicated += sum(count - 1 for count in counts if count > 1)
        uncovered += sum(1 for c, n in zip(text, counts, strict=True) if n == 0 and not c.isspace())
    return ChunkStats(
        strategy=strategy,
        documents=len(documents),
        chunks=len(chunks),
        min_chars=min(lengths),
        median_chars=float(statistics.median(lengths)),
        mean_chars=statistics.fmean(lengths),
        max_chars=max(lengths),
        source_chars=sum(len(d.text) for d in documents),
        stored_chars=sum(lengths),
        duplicated_chars=duplicated,
        uncovered_chars=uncovered,
        cross_section=sum(1 for chunk in chunks if len(chunk.sections_spanned) > 1),
        mid_word_cuts=mid_word,
    )
