"""Week 07 D04: bounded, deterministic query variants that can never widen access.

A **query rewrite** rephrases a query (for example with a synonym) to find chunks the
original words miss. A **decomposition** splits a multi-part question into a few subqueries.
Both can **drift**: a rewrite that drops an exact identifier, a named entity or a month
answers a different question. In this lab rewrites are NOT produced by a language model.
They come from the committed fixture `fixtures/rag/query_variants.json`, looked up by the
normalized original query, and every variant is checked before it is used:

- the original query is always variant 1 and is always used;
- at most `MAX_VARIANTS` extra variants are considered; later ones are rejected as
  `over_limit`;
- a variant must be non-blank text of at most 500 characters and must not repeat another
  variant (after normalization);
- every **required constraint** of the original must survive as a contiguous token sequence
  (BM25 tokenizer, so case and Unicode form do not matter, but spelling does). Required
  constraints are every token that contains a digit (amounts, dates, codes) or an internal
  joiner (`INV-2026-0042`), every English month name, and every phrase the fixture declares
  (for example the named scheme `Café Rewards`). A variant missing any of them is rejected
  as `constraint_dropped` and the original is used without it.

`retrieve_variants` runs every accepted variant through the SAME `HybridRetriever` with the
SAME trusted `AccessScope` object. A variant is text only: it carries no principal, tenant,
label or allowlist. The runs must see the same index snapshot; otherwise the result is
unavailable. Results are merged by reciprocal rank fusion over the variant lists, after
each list was access-scoped and validated.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from agentic_ai_lab.models.strict_json import load_json_model
from agentic_ai_lab.rag.access import MAX_TOP_K, AccessScope
from agentic_ai_lab.rag.documents import Chunk
from agentic_ai_lab.rag.embeddings import (
    MAX_QUERY_CHARS,
    REPO_ROOT,
    InvalidQueryError,
    normalize_query,
)
from agentic_ai_lab.rag.hybrid import (
    HybridConfig,
    HybridRetriever,
    HybridUnavailableError,
    reciprocal_rank_fusion,
)
from agentic_ai_lab.rag.lexical import tokenize

_LOG = logging.getLogger(__name__)
_STRICT = ConfigDict(strict=True, extra="forbid", frozen=True)

DEFAULT_VARIANTS_PATH: Final = REPO_ROOT / "fixtures" / "rag" / "query_variants.json"
MAX_VARIANTS: Final = 3
"""Extra variants considered after the original. A teaching bound, not a tuned value."""
MONTHS: Final = frozenset(
    "january february march april may june july august september october november december".split()
)
_JOINERS: Final = frozenset("-./,")

VariantKind = Literal["original", "rewrite", "subquery"]
Rejection = Literal["over_limit", "invalid_text", "duplicate", "constraint_dropped"]


def required_constraints(query: str, declared: Sequence[str] = ()) -> tuple[tuple[str, ...], ...]:
    """The token sequences a variant must keep, in first-seen order, without repeats."""
    found: dict[tuple[str, ...], None] = {}
    for phrase in declared:
        tokens = tokenize(phrase)
        if tokens:
            found.setdefault(tokens, None)
    for token in tokenize(query):
        if (
            any(ch.isdigit() for ch in token)
            or any(ch in _JOINERS for ch in token)
            or token in MONTHS
        ):
            found.setdefault((token,), None)
    return tuple(found)


def missing_constraints(text: str, constraints: Sequence[tuple[str, ...]]) -> tuple[str, ...]:
    """Each required constraint (joined by spaces) that `text` does not contain."""
    tokens = tokenize(text)
    missing: list[str] = []
    for phrase in constraints:
        size = len(phrase)
        if not any(tokens[i : i + size] == phrase for i in range(len(tokens) - size + 1)):
            missing.append(" ".join(phrase))
    return tuple(missing)


class QueryVariant(BaseModel):
    """One candidate variant and the outcome of its checks."""

    model_config = _STRICT

    position: Annotated[int, Field(ge=1)]
    kind: VariantKind
    text: str
    accepted: bool
    rejection: Rejection | None
    missing: tuple[str, ...]


class RewritePlan(BaseModel):
    """The original query, its required constraints and every checked variant."""

    model_config = _STRICT

    original: str
    constraints: tuple[str, ...]
    variants: tuple[QueryVariant, ...]
    source: Literal["fixture", "original_only"]
    """`fixture` when the fixture lists the query, otherwise only the original is used."""

    @property
    def accepted(self) -> tuple[QueryVariant, ...]:
        return tuple(variant for variant in self.variants if variant.accepted)


class VariantEntry(BaseModel):
    model_config = _STRICT

    kind: Literal["rewrite", "subquery"]
    text: Annotated[str, StringConstraints(max_length=2 * MAX_QUERY_CHARS)]
    expect_accepted: bool
    note: Annotated[str, StringConstraints(min_length=1, max_length=200)]


class RewriteEntry(BaseModel):
    model_config = _STRICT

    id: Annotated[str, StringConstraints(pattern=r"^rw-[0-9]{2}$")]
    original: Annotated[str, StringConstraints(min_length=1, max_length=MAX_QUERY_CHARS)]
    declared_constraints: Annotated[tuple[str, ...], Field(max_length=8)]
    variants: Annotated[tuple[VariantEntry, ...], Field(min_length=1, max_length=8)]
    rationale: Annotated[str, StringConstraints(min_length=1, max_length=400)]


class RewriteFixture(BaseModel):
    """`fixtures/rag/query_variants.json`, validated as a whole."""

    model_config = _STRICT

    fixture_version: Literal["query-variants-v1"]
    provenance: Literal["hand_authored_deterministic_variants"]
    entries: Annotated[tuple[RewriteEntry, ...], Field(min_length=1, max_length=50)]

    @model_validator(mode="after")
    def _unique(self) -> RewriteFixture:
        ids = [entry.id for entry in self.entries]
        originals = [normalize_query(entry.original) for entry in self.entries]
        if len(set(ids)) != len(ids) or len(set(originals)) != len(originals):
            raise ValueError("entry IDs and original queries must be unique")
        return self


def load_rewrite_fixture(path: Path = DEFAULT_VARIANTS_PATH) -> RewriteFixture:
    """Read and validate the fixture. Raises `FixtureError` with a one-line reason."""
    return load_json_model(path, RewriteFixture)


def plan_variants(
    original: str,
    candidates: Sequence[tuple[VariantKind, str]],
    declared: Sequence[str] = (),
    *,
    source: Literal["fixture", "original_only"] = "fixture",
) -> RewritePlan:
    """Check candidate variants against the original. Raises `InvalidQueryError` for an
    invalid original; an invalid variant is only rejected."""
    normalized_original = normalize_query(original)
    constraints = required_constraints(original, declared)
    variants = [
        QueryVariant(
            position=1, kind="original", text=original, accepted=True, rejection=None, missing=()
        )
    ]
    seen = {normalized_original}
    for offset, (kind, text) in enumerate(candidates):
        position = offset + 2
        rejection: Rejection | None = None
        missing: tuple[str, ...] = ()
        normalized: str | None = None
        try:
            normalized = normalize_query(text)
        except InvalidQueryError:
            rejection = "invalid_text"
        if offset >= MAX_VARIANTS:
            rejection = "over_limit"
        elif rejection is None and normalized in seen:
            rejection = "duplicate"
        elif rejection is None:
            missing = missing_constraints(text, constraints)
            if missing:
                rejection = "constraint_dropped"
        if rejection is None and normalized is not None:
            seen.add(normalized)
        variants.append(
            QueryVariant(
                position=position,
                kind=kind,
                text=text if isinstance(text, str) else "",
                accepted=rejection is None,
                rejection=rejection,
                missing=missing,
            )
        )
    return RewritePlan(
        original=original,
        constraints=tuple(" ".join(phrase) for phrase in constraints),
        variants=tuple(variants),
        source=source,
    )


class FixtureRewriter:
    """Deterministic variants from the committed fixture; not LLM query understanding."""

    def __init__(self, fixture: RewriteFixture) -> None:
        self._entries: Mapping[str, RewriteEntry] = {
            normalize_query(entry.original): entry for entry in fixture.entries
        }

    @classmethod
    def from_fixture(cls, path: Path = DEFAULT_VARIANTS_PATH) -> FixtureRewriter:
        return cls(load_rewrite_fixture(path))

    def plan(self, query: str) -> RewritePlan:
        entry = self._entries.get(normalize_query(query))
        if entry is None:
            return plan_variants(query, (), source="original_only")
        return plan_variants(
            query,
            [(variant.kind, variant.text) for variant in entry.variants],
            entry.declared_constraints,
        )


class MergedCandidate(BaseModel):
    """One candidate merged over variants: IDs, the RRF score and its rank per variant."""

    model_config = _STRICT

    rank: Annotated[int, Field(ge=1, le=MAX_TOP_K)]
    chunk_id: str
    source_id: str
    rrf_score: float
    variant_ranks: tuple[tuple[int, int], ...]
    """(variant position, rank in that variant's fused list) pairs."""


class VariantRun(BaseModel):
    model_config = _STRICT

    position: int
    kind: VariantKind
    chunk_ids: tuple[str, ...]


class MultiQueryResult(BaseModel):
    """Merged candidates of every accepted variant, all retrieved under one trusted scope."""

    model_config = _STRICT

    status: Literal["ok", "no_evidence"]
    plan: RewritePlan
    runs: tuple[VariantRun, ...]
    candidates: tuple[MergedCandidate, ...]
    rrf_k: int
    top_k: int


@dataclass(frozen=True, slots=True)
class ScopedMultiQuery:
    """Trusted downstream view: the result plus the authoritative chunks of candidates."""

    result: MultiQueryResult
    chunks: Mapping[str, Chunk]
    fingerprint: str
    principal_id: str


def retrieve_variants(
    retriever: HybridRetriever,
    plan: RewritePlan,
    scope: AccessScope,
    config: HybridConfig | None = None,
) -> ScopedMultiQuery:
    """Run every accepted variant under the same scope and merge. Raises
    `HybridUnavailableError` if the runs saw different snapshots or principals."""
    if not isinstance(scope, AccessScope):
        raise TypeError("scope must be a trusted AccessScope")
    cfg = config or retriever.config
    runs: list[VariantRun] = []
    chunks: dict[str, Chunk] = {}
    fingerprint: str | None = None
    lists: dict[str, list[str]] = {}
    for variant in plan.accepted:
        scoped = retriever.retrieve_scoped(variant.text, scope, cfg)
        if scoped.principal_id != scope.principal_id or (
            fingerprint is not None and scoped.fingerprint != fingerprint
        ):
            raise HybridUnavailableError("stale_index")
        fingerprint = scoped.fingerprint
        ids = [candidate.chunk_id for candidate in scoped.result.candidates]
        runs.append(VariantRun(position=variant.position, kind=variant.kind, chunk_ids=tuple(ids)))
        lists[f"v{variant.position:02d}"] = ids
        chunks.update(scoped.chunks)
    fused = reciprocal_rank_fusion(lists, cfg.rrf_k)[: cfg.top_k]
    merged = tuple(
        MergedCandidate(
            rank=position,
            chunk_id=item.chunk_id,
            source_id=chunks[item.chunk_id].locator.source_uri,
            rrf_score=item.score,
            variant_ranks=tuple(sorted((int(name[1:]), rank) for name, rank in item.ranks.items())),
        )
        for position, item in enumerate(fused, start=1)
    )
    _LOG.info(
        "rewrite principal=%s variants=%d outcome=%s candidates=%d",
        scope.principal_id,
        len(runs),
        "ok" if merged else "no_evidence",
        len(merged),
    )
    result = MultiQueryResult(
        status="ok" if merged else "no_evidence",
        plan=plan,
        runs=tuple(runs),
        candidates=merged,
        rrf_k=cfg.rrf_k,
        top_k=cfg.top_k,
    )
    kept = {candidate.chunk_id: chunks[candidate.chunk_id] for candidate in merged}
    return ScopedMultiQuery(result, kept, fingerprint or "", scope.principal_id)
