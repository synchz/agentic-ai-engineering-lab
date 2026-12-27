"""Week 07 D04: deterministic context packing within a character budget.

`pack_context` turns an ordered list of already validated candidate chunk IDs into the
evidence excerpts a generation step may read:

1. **Validation first.** Every candidate ID must be in the trusted chunk map built by the
   scoped retrieval of this request. One unknown ID rejects the whole pack before any text
   is resolved (`ContextError`).
2. **Order.** Candidates keep the given relevance order (fused, reranked or MMR order).
3. **Deduplication.** A candidate is skipped when its chunk ID was already seen, when an
   excerpt with the same content hash (identical text) is already packed, or when it
   overlaps the character span of an already packed excerpt of the same source version.
4. **Text resolution.** Text is resolved only for candidates that will be packed, and its
   SHA-256 must equal the chunk's content hash.
5. **Budget.** `character_budget` counts the characters of excerpt text. It is an
   approximation of prompt size, NOT a model token count; no tokenizer is used. A text
   that fits is packed whole. A text that does not fit is clipped at the last whitespace
   before the remaining budget when at least `MIN_CLIP_CHARS` characters remain, and is
   marked `truncated`; a clipped excerpt is still an exact prefix of the canonical chunk
   text. Packing stops at the first candidate that does not fit; later candidates are
   counted as omitted. At most `max_excerpts` excerpts are packed.

Every excerpt keeps its chunk ID, source ID, locator, tenant, document, version and content
hash, so a citation can always be resolved. Excerpt text is labeled untrusted document text:
it is data for the model, never an instruction. No context is cached.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from typing import Annotated, Final, Literal

from pydantic import BaseModel, ConfigDict, Field

from agentic_ai_lab.rag.access import MAX_TOP_K, UNTRUSTED
from agentic_ai_lab.rag.documents import Chunk, text_digest

_LOG = logging.getLogger(__name__)
_STRICT = ConfigDict(strict=True, extra="forbid", frozen=True)

DEFAULT_CHARACTER_BUDGET: Final = 900
MAX_CHARACTER_BUDGET: Final = 20_000
MIN_CLIP_CHARS: Final = 60
DEFAULT_MAX_EXCERPTS: Final = 5
BUDGET_NOTE: Final = "character_budget counts excerpt text characters; it is not a token count"

TextResolver = Callable[[Chunk], str]
ContextFailure = Literal["unknown_candidate", "text_mismatch"]


class ContextError(Exception):
    """Packing was refused. `reason` is for logs and tests; messages never name a chunk."""

    code = "context_rejected"

    def __init__(self, reason: ContextFailure) -> None:
        super().__init__(f"context packing was refused ({reason})")
        self.reason: ContextFailure = reason


def _chunk_text(chunk: Chunk) -> str:
    return chunk.text


class EvidenceExcerpt(BaseModel):
    """One packed excerpt with the full identity needed to cite it."""

    model_config = _STRICT

    position: Annotated[int, Field(ge=1, le=MAX_TOP_K)]
    chunk_id: str
    source_id: str
    source_locator: str
    tenant_id: str
    document_id: str
    version: int
    content_hash: str
    text: str
    char_count: int
    truncated: bool
    trust: Literal["untrusted_document_text"] = UNTRUSTED


class PackedContext(BaseModel):
    """The packed evidence of one request. `empty` means there is nothing to answer from."""

    model_config = _STRICT

    status: Literal["ok", "empty"]
    excerpts: tuple[EvidenceExcerpt, ...]
    character_budget: int
    characters_used: int
    budget_unit: Literal["characters"] = "characters"
    budget_note: Literal[
        "character_budget counts excerpt text characters; it is not a token count"
    ] = BUDGET_NOTE
    max_excerpts: int
    candidates_considered: int
    duplicates_removed: int
    omitted_for_budget: int
    truncated_excerpts: int

    @property
    def chunk_ids(self) -> tuple[str, ...]:
        return tuple(excerpt.chunk_id for excerpt in self.excerpts)


def check_budget(value: object) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not 1 <= value <= MAX_CHARACTER_BUDGET
    ):
        raise ValueError(
            f"character_budget must be an integer between 1 and {MAX_CHARACTER_BUDGET}"
        )
    return value


def safe_clip(text: str, limit: int) -> str | None:
    """The longest prefix of `text` of at most `limit` characters that ends before a
    whitespace character, with trailing whitespace removed; None when that prefix would be
    shorter than `MIN_CLIP_CHARS`."""
    if len(text) <= limit:
        return text
    cut = max((i for i in range(min(limit, len(text) - 1) + 1) if text[i].isspace()), default=-1)
    if cut < 0:
        return None
    clipped = text[:cut].rstrip()
    return clipped if len(clipped) >= MIN_CLIP_CHARS else None


def pack_context(
    ordered_chunk_ids: Sequence[str],
    chunks: Mapping[str, Chunk],
    *,
    principal_id: str,
    character_budget: int = DEFAULT_CHARACTER_BUDGET,
    max_excerpts: int = DEFAULT_MAX_EXCERPTS,
    text_resolver: TextResolver = _chunk_text,
) -> PackedContext:
    """Pack validated candidates. Raises `ContextError` and `ValueError` (bad bounds)."""
    budget = check_budget(character_budget)
    if (
        isinstance(max_excerpts, bool)
        or not isinstance(max_excerpts, int)
        or not 1 <= max_excerpts <= MAX_TOP_K
    ):
        raise ValueError(f"max_excerpts must be an integer between 1 and {MAX_TOP_K}")
    ids = list(ordered_chunk_ids)
    if any(not isinstance(chunk_id, str) or chunk_id not in chunks for chunk_id in ids):
        _log(principal_id, "unknown_candidate", 0)
        raise ContextError("unknown_candidate")
    excerpts: list[EvidenceExcerpt] = []
    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()
    spans: dict[str, list[tuple[int, int]]] = {}
    duplicates = omitted = truncated = used = 0
    stopped = False
    for chunk_id in ids:
        chunk = chunks[chunk_id]
        locator = chunk.locator
        span = (locator.char_start, locator.char_end)
        overlapping = any(
            span[0] < end and start < span[1] for start, end in spans.get(locator.source_uri, ())
        )
        if chunk_id in seen_ids or chunk.content_hash in seen_hashes or overlapping:
            duplicates += 1
            seen_ids.add(chunk_id)
            continue
        seen_ids.add(chunk_id)
        if stopped or len(excerpts) >= max_excerpts:
            omitted += 1
            continue
        text = text_resolver(chunk)
        if not isinstance(text, str) or text_digest(text) != chunk.content_hash:
            _log(principal_id, "text_mismatch", 0)
            raise ContextError("text_mismatch")
        remaining = budget - used
        packed = safe_clip(text, remaining)
        if packed is None:
            omitted += 1
            stopped = True
            continue
        is_clipped = packed != text
        excerpts.append(
            EvidenceExcerpt(
                position=len(excerpts) + 1,
                chunk_id=chunk.chunk_id,
                source_id=locator.source_uri,
                source_locator=locator.uri,
                tenant_id=chunk.tenant_id,
                document_id=chunk.document_id,
                version=chunk.version,
                content_hash=chunk.content_hash,
                text=packed,
                char_count=len(packed),
                truncated=is_clipped,
            )
        )
        used += len(packed)
        seen_hashes.add(chunk.content_hash)
        spans.setdefault(locator.source_uri, []).append(span)
        if is_clipped:
            truncated += 1
            stopped = True
    status: Literal["ok", "empty"] = "ok" if excerpts else "empty"
    _log(principal_id, status, len(excerpts))
    return PackedContext(
        status=status,
        excerpts=tuple(excerpts),
        character_budget=budget,
        characters_used=used,
        max_excerpts=max_excerpts,
        candidates_considered=len(ids),
        duplicates_removed=duplicates,
        omitted_for_budget=omitted,
        truncated_excerpts=truncated,
    )


def _log(principal_id: str, outcome: str, excerpts: int) -> None:
    _LOG.info("context principal=%s outcome=%s excerpts=%d", principal_id, outcome, excerpts)
