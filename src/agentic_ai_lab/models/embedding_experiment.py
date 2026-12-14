"""D05: rank the same candidates two ways and compare them against human labels.

`lexical` scores word overlap (Jaccard). `illustrative_dense` scores the cosine between
hand-authored vectors from `merchant_vectors.json`. Those vectors are not embeddings from a
model; they were written by hand to make the comparison visible. Scores never read labels.
A high score is a ranking signal, not a decision that two merchants are the same.

Retrieval metrics here (hit@k, precision@k, recall@k) are per query over its own candidate
list. They are different from the D01 classification metrics, which judge one yes or no
prediction per pair.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from agentic_ai_lab.models.ml_baseline import (
    FixtureError,
    MerchantPair,
    read_json_object,
    validate_pairs,
)
from agentic_ai_lab.models.similarity import cosine_similarity, lexical_overlap

VECTOR_PROVENANCE = "hand_authored_illustrative_fixture"
VECTOR_TOP_LEVEL_FIELDS = frozenset(
    {"provenance", "version", "dimension", "axes", "construction_note", "vectors"}
)
VECTOR_ROW_FIELDS = frozenset({"id", "values", "note"})
MIN_DIMENSION = 3
MAX_DIMENSION = 8
METHODS = ("lexical", "illustrative_dense")


@dataclass(frozen=True, slots=True)
class VectorFixture:
    """Validated hand-authored vectors, keyed by query or candidate id."""

    provenance: str
    version: str
    dimension: int
    axes: tuple[str, ...]
    vectors: Mapping[str, tuple[float, ...]]


@dataclass(frozen=True, slots=True)
class RankedCandidate:
    candidate_id: str
    candidate_text: str
    is_match: bool
    score: float
    rank: int
    method: str


@dataclass(frozen=True, slots=True)
class MethodOutcome:
    """Top-k list for one query and one method, with its retrieval metrics.

    precision@k = relevant returned / returned. recall@k = relevant returned / relevant in
    the candidate list. Both denominators are at least 1 because every query has a positive.
    """

    method: str
    ranked: tuple[RankedCandidate, ...]
    hit: bool
    precision: float
    recall: float
    false_positive_ids: tuple[str, ...]
    false_negative_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class QueryComparison:
    query_id: str
    query_text: str
    group_id: str
    pool_size: int
    effective_k: int
    positive_ids: tuple[str, ...]
    lexical: MethodOutcome
    dense: MethodOutcome


@dataclass(frozen=True, slots=True)
class MacroMetrics:
    """Plain means over queries: each query counts once, whatever its list size."""

    method: str
    query_count: int
    hit_rate: float
    precision: float
    recall: float


@dataclass(frozen=True, slots=True)
class ExperimentResult:
    k: int
    query_count: int
    pair_count: int
    comparisons: tuple[QueryComparison, ...]
    lexical: MacroMetrics
    dense: MacroMetrics


def load_vectors(path: Path, pairs: Sequence[MerchantPair]) -> VectorFixture:
    """Read the vector fixture and check it covers exactly the ids used by `pairs`."""
    data = read_json_object(path)
    missing = sorted(VECTOR_TOP_LEVEL_FIELDS - data.keys())
    unknown = sorted(data.keys() - VECTOR_TOP_LEVEL_FIELDS)
    if missing or unknown:
        raise FixtureError(f"{path}: missing field(s) {missing}, unknown field(s) {unknown}")
    if data["provenance"] != VECTOR_PROVENANCE:
        raise FixtureError(f"{path}: field 'provenance' must be {VECTOR_PROVENANCE!r}")
    for name in ("version", "construction_note"):
        if not isinstance(data[name], str) or not data[name].strip():
            raise FixtureError(f"{path}: field '{name}' must be a non-blank string")
    dimension = data["dimension"]
    if (
        isinstance(dimension, bool)
        or not isinstance(dimension, int)
        or not MIN_DIMENSION <= dimension <= MAX_DIMENSION
    ):
        raise FixtureError(
            f"{path}: field 'dimension' must be an integer from {MIN_DIMENSION} to {MAX_DIMENSION}"
        )
    axes = data["axes"]
    if (
        not isinstance(axes, list)
        or len(axes) != dimension
        or not all(isinstance(a, str) and a.strip() for a in axes)
        or len(set(axes)) != len(axes)
    ):
        raise FixtureError(f"{path}: field 'axes' must list {dimension} unique non-blank names")
    rows = data["vectors"]
    if not isinstance(rows, list) or not rows:
        raise FixtureError(f"{path}: field 'vectors' must be a non-empty list")

    vectors: dict[str, tuple[float, ...]] = {}
    for index, row in enumerate(rows):
        where = f"{path}: vectors[{index}]"
        if not isinstance(row, dict) or row.keys() != VECTOR_ROW_FIELDS:
            raise FixtureError(
                f"{where}: must be an object with fields {sorted(VECTOR_ROW_FIELDS)}"
            )
        vector_id = row["id"]
        if not isinstance(vector_id, str) or not vector_id.strip():
            raise FixtureError(f"{where}: field 'id' must be a non-blank string")
        if vector_id in vectors:
            raise FixtureError(f"{where}: duplicate id {vector_id!r}")
        vectors[vector_id] = _vector_values(row["values"], dimension, f"{where} ({vector_id})")

    try:
        validate_pairs(pairs)
    except ValueError as err:
        raise FixtureError(f"{path}: pairs are invalid: {err}") from err
    needed = {p.query_id for p in pairs} | {p.candidate_id for p in pairs}
    absent = sorted(needed - vectors.keys())
    extra = sorted(vectors.keys() - needed)
    if absent:
        raise FixtureError(f"{path}: no vector for id(s) {absent}")
    if extra:
        raise FixtureError(f"{path}: vector id(s) {extra} are not used by any pair")
    return VectorFixture(
        provenance=data["provenance"],
        version=data["version"],
        dimension=dimension,
        axes=tuple(axes),
        vectors=MappingProxyType(vectors),
    )


def rank_candidates(
    query_id: str,
    pairs: Sequence[MerchantPair],
    vectors: VectorFixture,
    *,
    method: str,
    k: int,
) -> tuple[RankedCandidate, ...]:
    """Score every candidate of one query and return the top k.

    Order: higher full precision score first, then candidate id A to Z for ties. If k is
    larger than the candidate list, the whole list is returned, so check its length for the
    effective k.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be a positive integer, got {k!r}")
    pool = [pair for pair in pairs if pair.query_id == query_id]
    if not pool:
        raise ValueError(f"unknown query_id {query_id!r}")
    scored = [(_score(pair, vectors, method), pair) for pair in pool]
    scored.sort(key=lambda item: (-item[0], item[1].candidate_id))
    return tuple(
        RankedCandidate(
            candidate_id=pair.candidate_id,
            candidate_text=pair.candidate_text,
            is_match=pair.is_match,
            score=score,
            rank=rank,
            method=method,
        )
        for rank, (score, pair) in enumerate(scored[:k], start=1)
    )


def compare_rankings(
    pairs: Sequence[MerchantPair], vectors: VectorFixture, *, k: int = 3
) -> ExperimentResult:
    """Rank every query's candidates with both methods and compute retrieval metrics."""
    pairs = tuple(pairs)
    validate_pairs(pairs)
    comparisons = []
    for query_id in sorted({pair.query_id for pair in pairs}):
        pool = [pair for pair in pairs if pair.query_id == query_id]
        positives = tuple(sorted(p.candidate_id for p in pool if p.is_match))
        if not positives or len(positives) == len(pool):
            raise ValueError(f"query {query_id!r} needs at least one positive and one negative")
        lexical = _outcome(query_id, pairs, vectors, "lexical", k, positives)
        dense = _outcome(query_id, pairs, vectors, "illustrative_dense", k, positives)
        comparisons.append(
            QueryComparison(
                query_id=query_id,
                query_text=pool[0].query_text,
                group_id=pool[0].group_id,
                pool_size=len(pool),
                effective_k=len(lexical.ranked),
                positive_ids=positives,
                lexical=lexical,
                dense=dense,
            )
        )
    return ExperimentResult(
        k=k,
        query_count=len(comparisons),
        pair_count=len(pairs),
        comparisons=tuple(comparisons),
        lexical=_macro("lexical", [c.lexical for c in comparisons]),
        dense=_macro("illustrative_dense", [c.dense for c in comparisons]),
    )


def _outcome(
    query_id: str,
    pairs: Sequence[MerchantPair],
    vectors: VectorFixture,
    method: str,
    k: int,
    positives: tuple[str, ...],
) -> MethodOutcome:
    ranked = rank_candidates(query_id, pairs, vectors, method=method, k=k)
    returned = {r.candidate_id for r in ranked}
    relevant = returned & set(positives)
    return MethodOutcome(
        method=method,
        ranked=ranked,
        hit=bool(relevant),
        precision=len(relevant) / len(ranked),
        recall=len(relevant) / len(positives),
        false_positive_ids=tuple(r.candidate_id for r in ranked if not r.is_match),
        false_negative_ids=tuple(p for p in positives if p not in returned),
    )


def _macro(method: str, outcomes: Sequence[MethodOutcome]) -> MacroMetrics:
    count = len(outcomes)
    return MacroMetrics(
        method=method,
        query_count=count,
        hit_rate=sum(o.hit for o in outcomes) / count,
        precision=math.fsum(o.precision for o in outcomes) / count,
        recall=math.fsum(o.recall for o in outcomes) / count,
    )


def _score(pair: MerchantPair, vectors: VectorFixture, method: str) -> float:
    # Only texts and vectors are read here, never pair.is_match.
    if method == "lexical":
        return lexical_overlap(pair.query_text, pair.candidate_text)
    try:
        left = vectors.vectors[pair.query_id]
        right = vectors.vectors[pair.candidate_id]
    except KeyError as err:
        raise ValueError(f"no vector for id {err.args[0]!r}") from err
    return cosine_similarity(left, right)


def _vector_values(values: object, dimension: int, where: str) -> tuple[float, ...]:
    if not isinstance(values, list) or len(values) != dimension:
        raise FixtureError(f"{where}: field 'values' must be a list of {dimension} numbers")
    result = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise FixtureError(f"{where}: field 'values' must contain only numbers, got {value!r}")
        try:
            number = float(value)
        except OverflowError as err:
            # A JSON integer literal such as 1 followed by 400 zeros is a Python int here.
            raise FixtureError(
                f"{where}: field 'values' contains a number too large to convert to a float "
                f"(the limit is about {sys.float_info.max:.3e}); use smaller values"
            ) from err
        if not math.isfinite(number):
            raise FixtureError(f"{where}: field 'values' must contain only finite numbers")
        result.append(number)
    if not any(result):
        raise FixtureError(f"{where}: field 'values' must not be all zeros")
    return tuple(result)
