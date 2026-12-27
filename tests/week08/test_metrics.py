"""D02: retrieval metrics against hand calculations, with every edge case explicit.

Hand calculations (log2(3) = 1.5849625, log2(4) = 2):

- expected {A, C}, ranked [B, A, D], k 3: A is the only hit, at rank 2.
  recall 1/2, precision 1/3, reciprocal rank 1/2, hit 1.
- grades A = 2, C = 1 for the same ranking: gains 3 and 1.
  DCG = 0/1 + 3/log2(3) + 0/2 = 1.8927893; ideal = 3/1 + 1/log2(3) = 3.6309298;
  nDCG = 0.5212960.
- grades A = 2, B = 1, C = 1, ranked [C, A, B]:
  DCG = 1/1 + 3/log2(3) + 1/2 = 3.3927893; ideal = 3/1 + 1/log2(3) + 1/2 = 4.1309298;
  nDCG = 0.8213137.
"""

from __future__ import annotations

import math
from fractions import Fraction

import pytest

from agentic_ai_lab.evaluation.retrieval_metrics import (
    aggregate,
    dcg_at_k,
    dedupe,
    first_relevant_rank,
    hit_at_k,
    ideal_dcg_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    score_case,
)

EXPECTED = ("A", "C")
RANKED = ("B", "A", "D")


def test_the_curriculum_example_matches_the_hand_calculation() -> None:
    recall = recall_at_k(EXPECTED, RANKED, 3)
    precision = precision_at_k(EXPECTED, RANKED, 3)
    assert (recall.numerator, recall.denominator, recall.value) == (1, 2, Fraction(1, 2))
    assert (precision.numerator, precision.denominator, precision.value) == (1, 3, Fraction(1, 3))
    assert reciprocal_rank(EXPECTED, RANKED, 3) == Fraction(1, 2)
    assert hit_at_k(EXPECTED, RANKED, 3) is True
    assert first_relevant_rank(EXPECTED, RANKED, 3) == 2


def test_graded_ndcg_matches_the_hand_calculation() -> None:
    grades = {"A": 2, "C": 1}
    assert dcg_at_k(grades, RANKED, 3) == pytest.approx(1.8927893, abs=1e-7)
    assert ideal_dcg_at_k(grades, 3) == pytest.approx(3.6309298, abs=1e-7)
    assert ndcg_at_k(grades, RANKED, 3) == pytest.approx(0.5212960, abs=1e-7)
    exact = (3 / math.log2(3)) / (3 + 1 / math.log2(3))
    assert ndcg_at_k(grades, RANKED, 3) == pytest.approx(exact, abs=1e-15)


def test_a_second_graded_ndcg_example() -> None:
    grades = {"A": 2, "B": 1, "C": 1}
    ranked = ("C", "A", "B")
    assert dcg_at_k(grades, ranked, 3) == pytest.approx(3.3927893, abs=1e-7)
    assert ideal_dcg_at_k(grades, 3) == pytest.approx(4.1309298, abs=1e-7)
    assert ndcg_at_k(grades, ranked, 3) == pytest.approx(0.8213137, abs=1e-7)
    assert ndcg_at_k(grades, ("A", "B", "C"), 3) == pytest.approx(1.0)


def test_a_perfect_ranking_has_ndcg_one_and_an_ideal_cut_at_k() -> None:
    grades = {"A": 2, "B": 2, "C": 1}
    assert ndcg_at_k(grades, ("A", "B", "C"), 3) == pytest.approx(1.0)
    # With k 2 the ideal uses the two best grades only.
    assert ideal_dcg_at_k(grades, 2) == pytest.approx(3 + 3 / math.log2(3))
    assert ndcg_at_k(grades, ("A", "B"), 2) == pytest.approx(1.0)


def test_no_hit_contributes_zero() -> None:
    case = score_case({"A": 1}, ("X", "Y", "Z"), 3)
    assert case.applicable and case.hits == 0
    assert case.recall is not None and case.recall.value == 0
    assert case.precision is not None and case.precision.value == 0
    assert case.reciprocal_rank == 0 and case.hit is False and case.ndcg == 0.0
    assert case.false_positive_ids == ("X", "Y", "Z")


def test_an_empty_returned_list_has_zero_precision_and_is_counted() -> None:
    precision = precision_at_k(("A",), (), 3)
    assert (precision.numerator, precision.denominator, precision.value) == (0, 0, 0)
    case = score_case({"A": 1}, (), 3)
    assert case.returned_count == 0 and case.hit is False
    agg = aggregate([case, score_case({"A": 1}, ("A",), 3)])
    assert agg.zero_result_cases == 1
    assert agg.precision.value == Fraction(1, 2)  # mean of 0 and 1: the empty case is kept


def test_fewer_than_k_results_use_min_k_returned() -> None:
    precision = precision_at_k(("A", "C"), ("A",), 3)
    assert (precision.numerator, precision.denominator) == (1, 1)
    recall = recall_at_k(("A", "C"), ("A",), 3)
    assert (recall.numerator, recall.denominator) == (1, 2)


def test_multiple_relevant_items() -> None:
    case = score_case({"A": 2, "B": 1, "C": 1}, ("A", "X", "C"), 3)
    assert case.hits == 2 and case.recall is not None and case.recall.value == Fraction(2, 3)
    assert case.precision is not None and case.precision.value == Fraction(2, 3)
    assert case.reciprocal_rank == 1 and case.first_rank == 1


def test_duplicates_cannot_inflate_any_metric() -> None:
    assert dedupe(("A", "A", "B", "A")) == ("A", "B")
    case = score_case({"A": 2, "C": 1}, ("A", "A", "A"), 3)
    assert case.returned == ("A",)
    assert case.recall is not None and case.recall.value == Fraction(1, 2)
    assert case.precision is not None and (
        case.precision.numerator,
        case.precision.denominator,
    ) == (1, 1)
    # A repeat inside the top k does not push a later relevant item out of the window.
    assert recall_at_k(("A", "C"), ("A", "A", "C"), 2).value == 1


def test_ties_follow_the_given_rank_order() -> None:
    # The retriever already broke ties (by chunk ID); metrics never reorder.
    first = score_case({"B": 1}, ("A", "B"), 3)
    second = score_case({"B": 1}, ("B", "A"), 3)
    assert first.reciprocal_rank == Fraction(1, 2) and second.reciprocal_rank == 1


def test_items_after_k_do_not_count() -> None:
    assert recall_at_k(("D",), ("A", "B", "C", "D"), 3).value == 0
    assert hit_at_k(("D",), ("A", "B", "C", "D"), 3) is False
    assert recall_at_k(("D",), ("A", "B", "C", "D"), 4).value == 1


def test_matching_is_exact() -> None:
    expected = ("synthetic://tenant-a/policy-01/v2",)
    assert recall_at_k(expected, ("synthetic://tenant-a/policy-01/v1",), 3).value == 0
    assert recall_at_k(expected, ("SYNTHETIC://tenant-a/policy-01/v2",), 3).value == 0
    assert recall_at_k(expected, (" synthetic://tenant-a/policy-01/v2",), 3).value == 0


def test_an_empty_expected_set_is_not_scored() -> None:
    case = score_case({}, ("A", "B"), 3)
    assert not case.applicable
    assert case.recall is None and case.precision is None and case.reciprocal_rank is None
    assert case.hit is None and case.ndcg is None
    assert case.false_positive_ids == ("A", "B")
    for metric in (recall_at_k, precision_at_k, reciprocal_rank, hit_at_k):
        with pytest.raises(ValueError):
            metric((), ("A",), 3)


def test_empty_expected_cases_stay_out_of_every_denominator() -> None:
    scores = [score_case({"A": 1}, ("A",), 3), score_case({}, ("A",), 3), score_case({}, (), 3)]
    agg = aggregate(scores)
    assert agg.cohort == 1 and agg.excluded_empty_expected == 2
    for item in agg.primary().values():
        assert item.denominator == 1 and item.value == 1


def test_no_positive_relevance_has_no_ndcg() -> None:
    assert ndcg_at_k({"A": 0}, ("A",), 3) is None
    assert ndcg_at_k({}, ("A",), 3) is None
    with pytest.raises(ValueError):
        ndcg_at_k({"A": -1}, ("A",), 3)
    with pytest.raises(ValueError):
        ndcg_at_k({"A": True}, ("A",), 3)


def test_an_empty_cohort_is_not_applicable_not_zero() -> None:
    agg = aggregate([score_case({}, ("A",), 3)])
    for item in agg.primary().values():
        assert item.value is None and item.denominator == 0 and item.reason


def test_aggregates_keep_numerators_and_denominators_and_forms_apart() -> None:
    scores = [
        score_case({"A": 2, "C": 1}, ("B", "A", "D"), 3),  # recall 1/2, precision 1/3, rr 1/2
        score_case({"E": 1}, ("E",), 3),  # recall 1/1, precision 1/1, rr 1
        score_case({"F": 1, "G": 1, "H": 1}, ("X",), 3),  # recall 0/3, precision 0/1, rr 0
    ]
    agg = aggregate(scores)
    assert (agg.recall.numerator, agg.recall.denominator) == (2, 6)  # micro
    assert agg.recall.value == Fraction(1, 3)
    assert agg.macro_recall.value == Fraction(1, 2)  # (1/2 + 1 + 0) / 3, a separate statistic
    assert agg.precision.numerator == Fraction(4, 3) and agg.precision.denominator == 3
    assert agg.pooled_precision.value == Fraction(2, 5)  # 2 hits / 5 returned, separate
    assert agg.mrr.numerator == Fraction(3, 2) and agg.mrr.value == Fraction(1, 2)
    assert agg.hit_rate.numerator == 2 and agg.hit_rate.denominator == 3
    assert agg.ndcg.denominator == 3


def test_bad_arguments_are_rejected() -> None:
    with pytest.raises(ValueError):
        recall_at_k(("A", "A"), ("A",), 3)
    for k in (0, -1, True, 2.0):
        with pytest.raises(ValueError):
            recall_at_k(("A",), ("A",), k)  # type: ignore[arg-type]
