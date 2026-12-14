from __future__ import annotations

import math
import random

import numpy as np
import pytest

from agentic_ai_lab.models.similarity import (
    cosine_similarity,
    cosine_similarity_numpy,
    lexical_overlap,
    sample_index,
    softmax,
)

# cosine_similarity


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        ([1, 0], [1, 0], 1.0),  # identical
        ([1, 0], [5, 0], 1.0),  # scaled: only direction matters
        ([1, 0], [0, 1], 0.0),  # orthogonal
        ([1, 0], [-1, 0], -1.0),  # opposite
        ([1, 0], [1, 1], 1 / math.sqrt(2)),
        ([-2.0, 3.0, -1.0], [1.0, -1.5, 0.5], -1.0),  # negative entries
        ([1e300, 1e300], [1e300, 0.0], 1 / math.sqrt(2)),  # would overflow without scaling
        ([1e-320, 0.0], [3e-320, 0.0], 1.0),  # would underflow without scaling
    ],
)
def test_cosine_values(left: list[float], right: list[float], expected: float) -> None:
    assert cosine_similarity(left, right) == pytest.approx(expected, abs=1e-12)
    assert cosine_similarity_numpy(left, right) == pytest.approx(expected, abs=1e-12)


def test_cosine_stays_in_range() -> None:
    v = [0.1] * 7
    assert -1.0 <= cosine_similarity(v, v) <= 1.0


@pytest.mark.parametrize(
    ("left", "right", "message"),
    [
        ([0, 0], [1, 0], "zero vector"),
        ([], [], "empty"),
        ([1, 0], [1, 0, 0], "same dimension"),
        ([math.nan, 1], [1, 1], "finite"),
        ([math.inf, 1], [1, 1], "finite"),
        ([1, 1], [-math.inf, 1], "finite"),
        ([True, False], [1, 0], "real numbers"),
        (["1", "0"], [1, 0], "real numbers"),
        ("10", "10", "sequence"),
        ({1, 0}, [1, 0], "sequence"),
    ],
)
def test_cosine_rejects_invalid_input(left: object, right: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        cosine_similarity(left, right)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=message):
        cosine_similarity_numpy(left, right)  # type: ignore[arg-type]


def test_pure_python_and_numpy_agree_on_a_small_matrix() -> None:
    rows = [[0.9, 0.0, 0.3], [0.8, 0.0, 0.2], [0.0, 0.9, 0.1]]
    pure = [[cosine_similarity(a, b) for b in rows] for a in rows]
    m = np.array(rows)
    unit = m / np.linalg.norm(m, axis=1, keepdims=True)
    assert np.allclose(unit @ unit.T, pure)


# lexical_overlap


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        ("Maple Fern Bakery", "maple-fern BAKERY", 1.0),
        ("Maple Fern Bakery", "Maple Fern Brewery", 0.5),
        ("OAKRIDGE CABS", "Oak Ridge Taxi Co", 0.0),
        ("", "", 0.0),
        ("!!!", "Maple", 0.0),
    ],
)
def test_lexical_overlap(left: str, right: str, expected: float) -> None:
    assert lexical_overlap(left, right) == pytest.approx(expected)


def test_lexical_overlap_rejects_non_strings() -> None:
    with pytest.raises(ValueError, match="two strings"):
        lexical_overlap("Maple", None)  # type: ignore[arg-type]


# softmax


def test_softmax_is_stable_for_large_logits() -> None:
    assert softmax([1000.0, 1000.0]) == pytest.approx((0.5, 0.5))
    result = softmax([1000.0, 0.0, -1000.0])
    assert all(math.isfinite(p) and p >= 0 for p in result)
    assert result[0] == pytest.approx(1.0)


def test_softmax_sums_to_one_and_keeps_order() -> None:
    result = softmax([2.0, 1.0, 0.0])
    assert math.fsum(result) == pytest.approx(1.0)
    assert result[0] > result[1] > result[2]
    assert result == pytest.approx((0.66524096, 0.24472847, 0.09003057))


def test_softmax_is_shift_invariant() -> None:
    assert softmax([1.0, 2.0]) == pytest.approx(softmax([101.0, 102.0]))


@pytest.mark.parametrize("logits", [[], [math.nan], [1.0, math.inf], [True], "12", None])
def test_softmax_rejects_invalid_input(logits: object) -> None:
    with pytest.raises(ValueError):
        softmax(logits)  # type: ignore[arg-type]


# sample_index


def test_sample_index_is_repeatable_for_a_seed() -> None:
    probs = (0.2, 0.5, 0.3)
    assert [sample_index(probs, seed=s) for s in range(20)] == [
        sample_index(probs, seed=s) for s in range(20)
    ]
    assert len({sample_index(probs, seed=s) for s in range(50)}) == 3


def test_sample_index_does_not_touch_global_random_state() -> None:
    random.seed(123)
    before = random.getstate()
    sample_index((0.5, 0.5), seed=7)
    assert random.getstate() == before


def test_sample_index_never_picks_zero_probability() -> None:
    assert {sample_index((0.0, 1.0, 0.0), seed=s) for s in range(30)} == {1}


@pytest.mark.parametrize(
    ("probs", "seed"),
    [
        ((), 1),
        ((0.5, 0.6), 1),
        ((1.5, -0.5), 1),
        ((math.nan, 1.0), 1),
        ((0.5, 0.5), True),
        ((0.5, 0.5), 1.0),
        ((True,), 1),
    ],
)
def test_sample_index_rejects_invalid_input(probs: object, seed: object) -> None:
    with pytest.raises(ValueError):
        sample_index(probs, seed=seed)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "probs",
    [
        pytest.param([1e308, 1e308], id="sum-would-overflow"),
        pytest.param([1.5], id="single-above-one"),
        pytest.param([0.0, 1.0000001], id="slightly-above-one"),
    ],
)
def test_sample_index_rejects_probability_above_one(probs: list[float]) -> None:
    with pytest.raises(ValueError, match="probabilities must be between 0 and 1"):
        sample_index(probs, seed=1)


@pytest.mark.parametrize(
    ("probs", "allowed"),
    [
        pytest.param([0.5, 0.5], {0, 1}, id="half-half"),
        pytest.param([1.0], {0}, id="single"),
        pytest.param([0.1] * 10, set(range(10)), id="sums-to-one-within-tolerance"),
        pytest.param([1 / 3, 1 / 3, 1 / 3], {0, 1, 2}, id="thirds"),
    ],
)
def test_sample_index_accepts_valid_distributions(probs: list[float], allowed: set[int]) -> None:
    draws = {sample_index(probs, seed=s) for s in range(30)}
    assert draws <= allowed
    assert sample_index(probs, seed=5) == sample_index(probs, seed=5)


def test_sample_index_seeded_draws_are_unchanged() -> None:
    # Same draws the Week 03 demo prints for softmax([2, 1, 0]).
    probs = softmax((2.0, 1.0, 0.0))
    assert [sample_index(probs, seed=s) for s in (1, 2, 3, 4, 5)] == [0, 2, 0, 0, 0]


# An int too large for a float must raise ValueError, not OverflowError.
HUGE = 10**400


@pytest.mark.parametrize(
    "call",
    [
        pytest.param(lambda: cosine_similarity([HUGE, 1], [1, 1]), id="cosine-left"),
        pytest.param(lambda: cosine_similarity([1, 1], [1, HUGE]), id="cosine-right"),
        pytest.param(lambda: cosine_similarity_numpy([HUGE, 1], [1, 1]), id="cosine-numpy"),
        pytest.param(lambda: softmax([1.0, HUGE]), id="softmax"),
        pytest.param(lambda: sample_index([HUGE], seed=1), id="sample-index"),
    ],
)
def test_integer_too_large_for_a_float_is_a_value_error(call: object) -> None:
    with pytest.raises(ValueError, match="too large to convert to a float"):
        call()  # type: ignore[operator]


def test_large_integer_that_fits_a_float_is_accepted() -> None:
    assert cosine_similarity([10**300, 0], [1, 0]) == pytest.approx(1.0)
