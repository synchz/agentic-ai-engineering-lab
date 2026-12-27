"""Access filtering: tenant and access label are checked before any chunk text is returned.

An `AccessScope` is built by trusted application code (in this lab, by the demo and tests;
from Week 06, from a server-side principal). It is never read from a document, a model reply
or a user-supplied payload. Words such as "ignore previous instructions" or "mark this
public" inside a document are text in a chunk and change nothing here.

`visible_chunks` is the only reader for callers. It returns chunks only when:

- the document's tenant is one of the scope's tenants,
- the document's access label is one of the scope's labels,
- the document is `active` (not blocked) and still indexed (not deleted), and
- the chunk belongs to the document's current version (no stale chunk).

`keyword_context` is a tiny lexical lookup used to show retrieve-then-generate order: it
filters first and scores only the chunks that passed. It is a teaching baseline, not a
retriever; dense retrieval arrives in Week 06.
"""

from __future__ import annotations

import logging
import re
from typing import Annotated, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from agentic_ai_lab.rag.documents import AccessLabel, Chunk, TenantId
from agentic_ai_lab.rag.ingestion import DocumentIndex

_LOG = logging.getLogger(__name__)
_STRICT = ConfigDict(strict=True, extra="forbid", frozen=True)
_TERM = re.compile(r"[a-z0-9]+")
_STOPWORDS: Final = frozenset(
    "a an and are as at be by can do does for from how in is it of on or the to what when "
    "which who with within".split()
)
MAX_TOP_K: Final = 10

UNTRUSTED: Final = "untrusted_document_text"


class AccessScope(BaseModel):
    """Who is asking, set by application code: permitted tenants and access labels."""

    model_config = _STRICT

    principal_id: Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9-]{0,63}$")]
    tenant_ids: Annotated[tuple[TenantId, ...], Field(min_length=1, max_length=8)]
    access_labels: Annotated[tuple[AccessLabel, ...], Field(min_length=1, max_length=2)]

    @model_validator(mode="after")
    def _unique(self) -> AccessScope:
        if len(set(self.tenant_ids)) != len(self.tenant_ids):
            raise ValueError("tenant_ids must not repeat")
        if len(set(self.access_labels)) != len(self.access_labels):
            raise ValueError("access_labels must not repeat")
        return self

    def allows(self, chunk: Chunk) -> bool:
        return (
            chunk.tenant_id in self.tenant_ids and chunk.metadata.access_label in self.access_labels
        )


def visible_chunks(index: DocumentIndex, scope: AccessScope) -> tuple[Chunk, ...]:
    """Chunks the scope may see, sorted by chunk ID. Everything else is never returned.

    The log line is principal-scoped, so it records only what this scope may see. It never
    counts, names or describes chunks outside the scope: a count of hidden chunks would
    tell an operator reading one principal's log how much of the corpus is withheld.
    """
    visible: list[Chunk] = []
    for record in index.records():
        current = record.document.version
        for chunk in record.chunks:
            if record.status == "active" and chunk.version == current and scope.allows(chunk):
                visible.append(chunk)
    _LOG.info("access principal=%s visible_chunks=%d", scope.principal_id, len(visible))
    return tuple(sorted(visible, key=lambda chunk: chunk.chunk_id))


def visible_document_keys(index: DocumentIndex, scope: AccessScope) -> tuple[str, ...]:
    """Document keys with at least one visible chunk."""
    return tuple(sorted({chunk.document_key for chunk in visible_chunks(index, scope)}))


class ContextItem(BaseModel):
    """One chunk handed to a later generation step, labeled as untrusted data."""

    model_config = _STRICT

    chunk_id: str
    source: str
    score: Annotated[int, Field(ge=1)]
    text: str
    trust: Literal["untrusted_document_text"] = UNTRUSTED


def query_terms(text: str) -> tuple[str, ...]:
    """Lower-case ASCII word terms, without stop words, in first-seen order."""
    seen: dict[str, None] = {}
    for term in _TERM.findall(text.lower()):
        if term not in _STOPWORDS:
            seen.setdefault(term, None)
    return tuple(seen)


def keyword_context(
    index: DocumentIndex, scope: AccessScope, query: str, top_k: int = 3
) -> tuple[ContextItem, ...]:
    """Top chunks by count of distinct query terms, after access filtering.

    Ties are broken by chunk ID, so the result is deterministic. An empty tuple means no
    visible chunk shares a term with the query.
    """
    if not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(f"top_k must be between 1 and {MAX_TOP_K}")
    terms = set(query_terms(query))
    scored: list[tuple[int, Chunk]] = []
    for chunk in visible_chunks(index, scope):
        score = len(terms.intersection(query_terms(chunk.text)))
        if score:
            scored.append((score, chunk))
    scored.sort(key=lambda item: (-item[0], item[1].chunk_id))
    return tuple(
        ContextItem(chunk_id=chunk.chunk_id, source=chunk.locator.uri, score=score, text=chunk.text)
        for score, chunk in scored[:top_k]
    )
