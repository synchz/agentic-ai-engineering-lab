"""Week 08 D02: retrieval metrics with the standard library, over exact ranked IDs.

**Unit.** In the evaluation, the unit is the version-bound SOURCE (for example
`synthetic://tenant-a/policy-02/v1`), the same unit as the expected labels and the Week 07
comparison. The pipeline selects the top `k` chunks; `ranked_sources` collapses them to
distinct sources in first-appearance order, exactly as Week 07 `hybrid.source_ids` does. The
functions below work on any exact string IDs, so the hand examples use `A`, `B`, `C`.

**Conventions** (identical for baseline and candidate):

- IDs match exactly, character for character. A repeated returned ID counts once, at its
  first rank (`dedupe`), so duplicates cannot inflate any metric. Repeated expected IDs are
  rejected. Ranks start at 1; the input order is the retrieval order, whose ties the
  retriever already broke by chunk ID.
- `k` is explicit. Only the first `k` (deduplicated) returned IDs count.
- **Recall@k** = relevant IDs in the first k / number of expected relevant IDs.
- **Precision@k** = relevant IDs in the first k / min(k, returned count). Missing results
  are not padded as irrelevant. An EMPTY returned list has precision 0 (numerator 0,
  denominator 0, value defined as 0) and is counted in `zero_result_cases`.
- **Reciprocal rank** = 1 / rank of the first relevant ID in the first k; 0 when none.
- **Hit@k** = 1 when any relevant ID is in the first k, else 0.
- **nDCG@k** uses the explicit grades (2 states the answer, 1 supports it, unlisted 0),
  gain `2**grade - 1` and discount `1 / log2(rank + 1)`. The ideal DCG sorts the same case's
  grades in descending order and cuts at k. A case with no positive grade has no nDCG.
- **Empty expected set.** Recall, precision, reciprocal rank, hit and nDCG are NOT defined:
  `score_case` returns an explicit `not_applicable` result and the case belongs to the
  abstention cohort instead. It is never scored as a perfect or a zero recall.

**Aggregates** (`aggregate`): over the answerable retrieval cohort only.

- Recall@k is MICRO: sum of relevant hits / sum of expected relevant IDs.
- Precision@k, MRR, hit rate and nDCG are means over cases: sum of per-case values / cases.
- A secondary statistic of each other form is reported under its own name
  (`macro_recall`, `pooled_precision`). The gate uses the primary forms only.
- An empty cohort gives `value=None` with a reason; no number is manufactured.

Values are exact `Fraction`s where the metric is rational; nDCG uses `math.log2` and
`math.fsum`, so its values are floats compared with a stated tolerance.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Final

METRIC_VERSION: Final = "eval-metrics-v1"
EVALUATION_UNIT: Final = "source"
PRECISION_DENOMINATOR: Final = "min(k, returned_count); empty returned list = 0"
NDCG_GAIN: Final = "2**grade - 1"
NDCG_DISCOUNT: Final = "1 / log2(rank + 1)"


def dedupe(ids: Sequence[str]) -> tuple[str, ...]:
    """Remove repeated IDs; the first occurrence keeps its rank."""
    return tuple(dict.fromkeys(ids))


def _check(expected: Sequence[str], k: int) -> None:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    if len(set(expected)) != len(expected):
        raise ValueError("expected IDs must not repeat")


def _top(ranked: Sequence[str], k: int) -> tuple[str, ...]:
    return dedupe(ranked)[:k]


@dataclass(frozen=True, slots=True)
class Ratio:
    """A value with its numerator and denominator."""

    numerator: Fraction
    denominator: int

    @property
    def value(self) -> Fraction:
        return self.numerator / self.denominator if self.denominator else Fraction(0)


def recall_at_k(expected: Sequence[str], ranked: Sequence[str], k: int) -> Ratio:
    """Relevant hits in the first k / expected. Raises `ValueError` for an empty expected
    set: recall is not defined there (see the module docstring)."""
    _check(expected, k)
    if not expected:
        raise ValueError("recall is not defined for an empty expected set")
    hits = sum(1 for item in _top(ranked, k) if item in set(expected))
    return Ratio(Fraction(hits), len(expected))


def precision_at_k(expected: Sequence[str], ranked: Sequence[str], k: int) -> Ratio:
    """Relevant hits in the first k / min(k, returned). An empty list gives 0 / 0 = 0."""
    _check(expected, k)
    if not expected:
        raise ValueError("precision is not defined for an empty expected set")
    top = _top(ranked, k)
    hits = sum(1 for item in top if item in set(expected))
    return Ratio(Fraction(hits), len(top))


def first_relevant_rank(expected: Sequence[str], ranked: Sequence[str], k: int) -> int | None:
    _check(expected, k)
    wanted = set(expected)
    return next(
        (rank for rank, item in enumerate(_top(ranked, k), start=1) if item in wanted), None
    )


def reciprocal_rank(expected: Sequence[str], ranked: Sequence[str], k: int) -> Fraction:
    """1 / first relevant rank within k, or 0 when there is none."""
    if not expected:
        raise ValueError("reciprocal rank is not defined for an empty expected set")
    rank = first_relevant_rank(expected, ranked, k)
    return Fraction(1, rank) if rank is not None else Fraction(0)


def hit_at_k(expected: Sequence[str], ranked: Sequence[str], k: int) -> bool:
    if not expected:
        raise ValueError("hit rate is not defined for an empty expected set")
    return first_relevant_rank(expected, ranked, k) is not None


def gain(grade: int) -> float:
    return float(2**grade - 1)


def dcg_at_k(grades: Mapping[str, int], ranked: Sequence[str], k: int) -> float:
    """Sum over the first k of gain(grade) / log2(rank + 1); unlisted IDs have grade 0."""
    _check((), k)
    return math.fsum(
        gain(grades.get(item, 0)) / math.log2(rank + 1)
        for rank, item in enumerate(_top(ranked, k), start=1)
    )


def ideal_dcg_at_k(grades: Mapping[str, int], k: int) -> float:
    ordered = sorted((g for g in grades.values() if g > 0), reverse=True)[:k]
    return math.fsum(gain(g) / math.log2(rank + 1) for rank, g in enumerate(ordered, start=1))


def ndcg_at_k(grades: Mapping[str, int], ranked: Sequence[str], k: int) -> float | None:
    """DCG / ideal DCG, or None when no grade is positive (excluded, reported separately)."""
    if any(isinstance(g, bool) or not isinstance(g, int) or g < 0 for g in grades.values()):
        raise ValueError("grades must be non-negative integers")
    ideal = ideal_dcg_at_k(grades, k)
    if ideal == 0.0:
        return None
    return dcg_at_k(grades, ranked, k) / ideal


@dataclass(frozen=True, slots=True)
class CaseScore:
    """Every retrieval metric of one case. `applicable` is False for an empty expected set,
    and then every metric field is None."""

    k: int
    returned: tuple[str, ...]
    applicable: bool
    expected_count: int
    hits: int | None
    recall: Ratio | None
    precision: Ratio | None
    first_rank: int | None
    reciprocal_rank: Fraction | None
    hit: bool | None
    dcg: float | None
    ideal_dcg: float | None
    ndcg: float | None
    false_positive_ids: tuple[str, ...]
    """Returned IDs in the first k that are not expected (for an empty expected set: all)."""

    @property
    def returned_count(self) -> int:
        return len(self.returned)


def score_case(grades: Mapping[str, int], ranked: Sequence[str], k: int) -> CaseScore:
    """All metrics for one case. `grades` maps each expected ID to its grade (>= 1)."""
    expected = tuple(grades)
    _check(expected, k)
    top = _top(ranked, k)
    false_positive = tuple(item for item in top if item not in grades)
    if not expected:
        return CaseScore(
            k, top, False, 0, None, None, None, None, None, None, None, None, None, false_positive
        )
    recall = recall_at_k(expected, top, k)
    return CaseScore(
        k=k,
        returned=top,
        applicable=True,
        expected_count=len(expected),
        hits=int(recall.numerator),
        recall=recall,
        precision=precision_at_k(expected, top, k),
        first_rank=first_relevant_rank(expected, top, k),
        reciprocal_rank=reciprocal_rank(expected, top, k),
        hit=hit_at_k(expected, top, k),
        dcg=dcg_at_k(grades, top, k),
        ideal_dcg=ideal_dcg_at_k(grades, k),
        ndcg=ndcg_at_k(grades, top, k),
        false_positive_ids=false_positive,
    )


@dataclass(frozen=True, slots=True)
class Aggregate:
    """One aggregate metric: `value = numerator / denominator`, or None with a reason."""

    name: str
    numerator: Fraction | float
    denominator: int
    value: Fraction | float | None
    form: str
    reason: str | None = None

    def as_float(self) -> float | None:
        return None if self.value is None else float(self.value)


def _mean(name: str, values: Sequence[Fraction | float], form: str) -> Aggregate:
    if not values:
        return Aggregate(name, Fraction(0), 0, None, form, "no case in the cohort")
    if all(isinstance(v, Fraction) for v in values):
        total: Fraction | float = sum(values, Fraction(0))
        return Aggregate(name, total, len(values), total / len(values), form)
    total = math.fsum(float(v) for v in values)
    return Aggregate(name, total, len(values), total / len(values), form)


@dataclass(frozen=True, slots=True)
class RetrievalAggregate:
    cohort: int
    excluded_empty_expected: int
    zero_result_cases: int
    recall: Aggregate
    precision: Aggregate
    mrr: Aggregate
    hit_rate: Aggregate
    ndcg: Aggregate
    ndcg_excluded_no_positive: int
    macro_recall: Aggregate
    pooled_precision: Aggregate

    def primary(self) -> dict[str, Aggregate]:
        return {
            "recall_at_k": self.recall,
            "precision_at_k": self.precision,
            "mrr": self.mrr,
            "hit_rate_at_k": self.hit_rate,
            "ndcg_at_k": self.ndcg,
        }


def aggregate(scores: Sequence[CaseScore]) -> RetrievalAggregate:
    """Aggregates over the applicable cases; empty-expected cases are only counted."""
    cohort = [s for s in scores if s.applicable]
    excluded = len(scores) - len(cohort)
    expected_total = sum(s.expected_count for s in cohort)
    hits_total = sum(s.hits or 0 for s in cohort)
    if cohort:
        recall = Aggregate(
            "recall_at_k",
            Fraction(hits_total),
            expected_total,
            Fraction(hits_total, expected_total),
            "micro: sum hits / sum expected",
        )
    else:
        recall = Aggregate("recall_at_k", Fraction(0), 0, None, "micro", "no case in the cohort")
    returned_total = sum(s.returned_count for s in cohort)
    pooled = (
        Aggregate(
            "pooled_precision",
            Fraction(hits_total),
            returned_total,
            Fraction(hits_total, returned_total),
            "pooled: sum hits / sum returned",
        )
        if returned_total
        else Aggregate("pooled_precision", Fraction(0), 0, None, "pooled", "nothing returned")
    )
    ndcg_values = [s.ndcg for s in cohort if s.ndcg is not None]
    return RetrievalAggregate(
        cohort=len(cohort),
        excluded_empty_expected=excluded,
        zero_result_cases=sum(1 for s in cohort if s.returned_count == 0),
        recall=recall,
        precision=_mean(
            "precision_at_k",
            [s.precision.value for s in cohort if s.precision is not None],
            "mean of per-case precision",
        ),
        mrr=_mean(
            "mrr",
            [s.reciprocal_rank for s in cohort if s.reciprocal_rank is not None],
            "mean reciprocal rank",
        ),
        hit_rate=_mean(
            "hit_rate_at_k",
            [Fraction(int(bool(s.hit))) for s in cohort],
            "cases with a hit / cases",
        ),
        ndcg=_mean("ndcg_at_k", ndcg_values, "mean of per-case nDCG"),
        ndcg_excluded_no_positive=len(cohort) - len(ndcg_values),
        macro_recall=_mean(
            "macro_recall",
            [s.recall.value for s in cohort if s.recall is not None],
            "macro: mean of per-case recall (secondary, not gated)",
        ),
        pooled_precision=pooled,
    )
