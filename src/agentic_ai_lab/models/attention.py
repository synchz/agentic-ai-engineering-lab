"""D04: one head of scaled dot-product attention on small, hand-chosen matrices.

Shapes, for n query positions, m key positions, key size d_k and value size d_v:

    Q (n, d_k)   K (m, d_k)   V (m, d_v)
    scores  = Q @ K.T / sqrt(d_k)      (n, m)
    weights = softmax of each row      (n, m)   every row sums to 1
    output  = weights @ V              (n, d_v)

With `causal=True`, position i may only look at positions 0..i. Future positions are masked
before the softmax and get a weight of exactly 0. Nothing here is trained: the matrices are
supplied by the caller, and there is no positional encoding, no multiple heads and no model.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class AttentionResult:
    """Read-only arrays from one attention call.

    `scores` are the scaled scores before masking. `mask` is True where a key position is
    allowed; it is None when no mask was applied.
    """

    scores: FloatArray
    mask: NDArray[np.bool_] | None
    weights: FloatArray
    output: FloatArray


def scaled_dot_product_attention(
    query: ArrayLike, key: ArrayLike, value: ArrayLike, *, causal: bool = False
) -> AttentionResult:
    """Score each key for each query, softmax the scores per row and mix the value rows."""
    if not isinstance(causal, bool):
        raise ValueError("causal must be a bool")
    q = _matrix(query, "query")
    k = _matrix(key, "key")
    v = _matrix(value, "value")
    if q.shape[1] != k.shape[1]:
        raise ValueError(
            f"query and key must have the same number of columns (d_k), got {q.shape[1]} "
            f"and {k.shape[1]}"
        )
    if k.shape[0] != v.shape[0]:
        raise ValueError(
            f"key and value must have the same number of rows, got {k.shape[0]} and {v.shape[0]}"
        )
    if causal and q.shape[0] != k.shape[0]:
        raise ValueError(
            "causal self-attention needs as many query rows as key rows, got "
            f"{q.shape[0]} and {k.shape[0]}"
        )

    with np.errstate(all="ignore"):
        scores = (q @ k.T) / math.sqrt(q.shape[1])
    if not np.all(np.isfinite(scores)):
        raise ValueError("attention scores overflowed; use smaller input values")

    mask = np.tril(np.ones(scores.shape, dtype=bool)) if causal else None
    weights = _masked_softmax(scores, mask)
    with np.errstate(all="ignore"):
        output = weights @ v
    if not np.all(np.isfinite(output)):
        raise ValueError("attention output overflowed; use smaller input values")

    for array in (scores, weights, output) if mask is None else (scores, mask, weights, output):
        array.flags.writeable = False
    return AttentionResult(scores=scores, mask=mask, weights=weights, output=output)


def _masked_softmax(scores: FloatArray, mask: NDArray[np.bool_] | None) -> FloatArray:
    allowed = np.ones(scores.shape, dtype=bool) if mask is None else mask
    if not np.all(allowed.any(axis=1)):
        raise ValueError("every row needs at least one allowed position")
    # Masked cells become -inf only inside this function; exp(-inf) is exactly 0.
    masked = np.where(allowed, scores, -np.inf)
    shifted = masked - masked.max(axis=1, keepdims=True)
    exps = np.where(allowed, np.exp(shifted), 0.0)
    weights = exps / exps.sum(axis=1, keepdims=True)
    if not np.all(np.isfinite(weights)):
        raise ValueError("softmax produced a non-finite weight")
    return weights


def _matrix(data: ArrayLike, name: str) -> FloatArray:
    not_real = f"{name} must contain only real numbers (not bools or text)"
    # NumPy turns [[True, 1.0]] into floats without a word, so look for bools first.
    if _contains_bool(data):
        raise ValueError(not_real)
    try:
        raw = np.asarray(data)
    except ValueError as err:  # ragged nested lists
        raise ValueError(f"{name} must be a rectangular 2D matrix") from err
    if raw.dtype.kind == "O":
        # Python ints too large for int64 end up here, next to anything that is not a number.
        if not all(isinstance(x, numbers.Real) for x in raw.flat):
            raise ValueError(not_real)
    elif raw.dtype.kind not in "iuf":
        raise ValueError(not_real)
    if raw.ndim != 2 or raw.shape[0] == 0 or raw.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty 2D matrix, got shape {raw.shape}")
    try:
        matrix = np.array(raw, dtype=np.float64, copy=True)
    except OverflowError as err:
        raise ValueError(
            f"{name} contains a number too large to convert to a float; use smaller input values"
        ) from err
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must contain only finite numbers")
    return matrix


def _contains_bool(data: object) -> bool:
    """True if a bool or numpy.bool_ appears anywhere in nested lists, tuples or arrays."""
    stack = [data]
    while stack:
        item = stack.pop()
        if isinstance(item, (bool, np.bool_)):
            return True
        if isinstance(item, np.ndarray):
            if item.dtype.kind == "b":
                return True
            if item.dtype.kind == "O":
                stack.extend(item.flat)
        elif isinstance(item, (list, tuple)):
            stack.extend(item)
    return False
