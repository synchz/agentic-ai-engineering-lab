from __future__ import annotations

import math

import numpy as np
import pytest

from agentic_ai_lab.models.attention import scaled_dot_product_attention

Q = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
K = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
V = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]


def test_equal_scores_give_uniform_weights() -> None:
    q = np.zeros((2, 3))
    k = np.arange(12, dtype=float).reshape(4, 3)
    v = np.arange(8, dtype=float).reshape(4, 2)
    result = scaled_dot_product_attention(q, k, v)
    assert np.allclose(result.weights, 0.25)
    assert np.allclose(result.output, v.mean(axis=0))


def test_hand_checked_full_attention() -> None:
    result = scaled_dot_product_attention(Q, K, V)
    s = 1 / math.sqrt(2)
    assert np.allclose(result.scores, [[s, 0, s], [0, s, s], [s, s, 2 * s]])
    # Row 0 by hand: exp(s), exp(0), exp(s), normalized.
    row0 = np.array([math.exp(s), 1.0, math.exp(s)])
    row0 /= row0.sum()
    assert np.allclose(result.weights[0], row0)
    assert np.allclose(result.output, result.weights @ np.array(V))


def test_causal_mask_hides_future_positions() -> None:
    result = scaled_dot_product_attention(Q, K, V, causal=True)
    assert result.mask is not None
    assert result.mask.tolist() == [[True, False, False], [True, True, False], [True, True, True]]
    assert result.weights[0].tolist() == [1.0, 0.0, 0.0]
    assert result.weights[1, 2] == 0.0
    # The first position attends only to itself, so its output is exactly V[0].
    assert result.output[0].tolist() == V[0]
    # Row 1 by hand: scores [0, s] over the first two positions.
    s = 1 / math.sqrt(2)
    assert result.weights[1, 1] == pytest.approx(math.exp(s) / (1 + math.exp(s)))


def test_masked_positions_get_zero_even_with_large_future_values() -> None:
    q = [[1.0], [1.0]]
    k = [[0.0], [50.0]]  # the future key would dominate without the mask
    v = [[1.0], [1000.0]]
    result = scaled_dot_product_attention(q, k, v, causal=True)
    assert result.weights[0].tolist() == [1.0, 0.0]
    assert result.output[0, 0] == 1.0


def test_rows_sum_to_one_and_shapes_match() -> None:
    q = np.array([[0.2, -0.1, 0.4], [1.0, 0.5, -0.3]])
    k = np.array([[0.1, 0.2, 0.3], [0.3, -0.2, 0.1], [-0.5, 0.4, 0.2], [0.0, 0.0, 1.0]])
    v = np.array([[1.0, 2.0, 3.0, 4.0, 5.0]] * 4)
    result = scaled_dot_product_attention(q, k, v)
    assert result.scores.shape == (2, 4)
    assert result.weights.shape == (2, 4)
    assert result.output.shape == (2, 5)
    assert result.mask is None
    assert np.allclose(result.weights.sum(axis=1), 1.0)


def test_single_position() -> None:
    result = scaled_dot_product_attention([[3.0]], [[2.0]], [[7.0, -1.0]], causal=True)
    assert result.weights.tolist() == [[1.0]]
    assert result.output.tolist() == [[7.0, -1.0]]


def test_large_scores_stay_stable() -> None:
    q = [[1e200, 0.0]]  # 1e200 * 1e200 does not fit in a float64
    k = [[1e200, 0.0], [0.0, 1.0]]
    with pytest.raises(ValueError, match="overflow"):
        scaled_dot_product_attention(q, k, [[1.0], [2.0]])
    result = scaled_dot_product_attention([[300.0]], [[300.0], [299.0]], [[1.0], [2.0]])
    assert np.all(np.isfinite(result.weights))
    assert result.weights.sum() == pytest.approx(1.0)


def test_inputs_are_not_mutated_and_results_are_read_only() -> None:
    q = np.array(Q)
    k = np.array(K)
    v = np.array(V)
    copies = (q.copy(), k.copy(), v.copy())
    result = scaled_dot_product_attention(q, k, v, causal=True)
    for original, copy in zip((q, k, v), copies, strict=True):
        assert np.array_equal(original, copy)
    with pytest.raises(ValueError):
        result.weights[0, 0] = 0.5


@pytest.mark.parametrize(
    ("q", "k", "v", "causal", "message"),
    [
        ([[1.0, 0.0]], [[1.0]], [[1.0]], False, "same number of columns"),
        ([[1.0]], [[1.0], [2.0]], [[1.0]], False, "same number of rows"),
        ([[1.0]], [[1.0], [2.0]], [[1.0], [2.0]], True, "causal"),
        ([1.0, 2.0], [[1.0]], [[1.0]], False, "2D"),
        (np.zeros((0, 2)), [[1.0, 0.0]], [[1.0]], False, "non-empty"),
        ([[1.0]], [[1.0]], np.zeros((1, 0)), False, "non-empty"),
        ([[math.nan]], [[1.0]], [[1.0]], False, "finite"),
        ([[1.0]], [[math.inf]], [[1.0]], False, "finite"),
        ([[1.0]], [[1.0]], [[-math.inf]], False, "finite"),
        ([[True]], [[1.0]], [[1.0]], False, "real numbers"),
        ([["a"]], [[1.0]], [[1.0]], False, "real numbers"),
        ([[1.0], [1.0, 2.0]], [[1.0]], [[1.0]], False, "rectangular"),
        ([[1.0]], [[1.0]], [[1.0]], 1, "causal must be a bool"),
    ],
)
def test_invalid_inputs(q: object, k: object, v: object, causal: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        scaled_dot_product_attention(q, k, v, causal=causal)  # type: ignore[arg-type]


# NumPy would turn a bool next to a number into 0 or 1 without a word, so bools are rejected.
BOOL_MATRICES = [
    pytest.param([[True, 1.0], [0.0, 1.0]], id="python-bool-in-list"),
    pytest.param(((1.0, False), (0.0, 1.0)), id="python-bool-in-tuple"),
    pytest.param([[np.True_, 1.0], [0.0, 1.0]], id="numpy-bool-in-list"),
    pytest.param([np.array([True, False]), [0.0, 1.0]], id="bool-array-row"),
    pytest.param(np.array([[1.0, True], [0.0, 1.0]], dtype=object), id="object-array"),
    pytest.param([[True, False], [False, True]], id="all-bools"),
    pytest.param(np.array([[True, False], [False, True]]), id="bool-dtype-array"),
]


def _two_by_two_inputs() -> dict[str, object]:
    return {"query": [[1.0, 0.0]], "key": [[1.0, 0.0], [0.0, 1.0]], "value": [[1.0], [0.0]]}


@pytest.mark.parametrize("matrix", BOOL_MATRICES)
@pytest.mark.parametrize("position", ["query", "key", "value"])
def test_bools_are_rejected_in_every_input(matrix: object, position: str) -> None:
    inputs = _two_by_two_inputs()
    inputs[position] = matrix
    with pytest.raises(ValueError, match=f"^{position} must contain only real numbers"):
        scaled_dot_product_attention(**inputs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "matrix",
    [
        [[1, 0], [0, 1]],
        [[1.0, 0.5], [0.0, 1.0]],
        np.array([[1, 0], [0, 1]], dtype=np.int64),
        np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        np.array([[1, 0.5], [0, 1]], dtype=object),
    ],
)
def test_plain_numbers_are_still_accepted(matrix: object) -> None:
    result = scaled_dot_product_attention(matrix, matrix, matrix)  # type: ignore[arg-type]
    assert result.output.shape == (2, 2)
    assert result.weights.sum(axis=1) == pytest.approx([1.0, 1.0])


@pytest.mark.parametrize("position", ["query", "key", "value"])
def test_integer_too_large_for_a_float_is_rejected(position: str) -> None:
    inputs: dict[str, object] = {"query": [[1.0]], "key": [[1.0]], "value": [[1.0]]}
    inputs[position] = [[10**400]]
    with pytest.raises(ValueError, match=f"^{position} contains a number too large"):
        scaled_dot_product_attention(**inputs)  # type: ignore[arg-type]
