"""D02: lexical overlap, cosine similarity, a stable softmax and seeded sampling.

All functions are pure Python except `cosine_similarity_numpy`, which computes the same cosine
with NumPy so the two styles can be compared side by side. None of these scores is a
probability that two merchants are the same, and none of them is a fact.
"""

from __future__ import annotations

import math
import numbers
import random
import sys
from collections.abc import Sequence

import numpy as np

from agentic_ai_lab.models.ml_baseline import normalize_name

PROBABILITY_TOLERANCE = 1e-9


def lexical_tokens(text: str) -> frozenset[str]:
    """The set of normalized words in a name."""
    return frozenset(normalize_name(text).split())


def lexical_overlap(left: str, right: str) -> float:
    """Jaccard overlap of the two word sets: |shared words| / |all distinct words|.

    If either side has no words, the score is 0.0, even when both are empty. Having no
    evidence of a match is not evidence of a match. A score of 0.0 does not prove the
    names are different either: an abbreviation shares no words with its full name.
    """
    if not isinstance(left, str) or not isinstance(right, str):
        raise ValueError("lexical_overlap needs two strings")
    a = lexical_tokens(left)
    b = lexical_tokens(right)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    """Dot product divided by the product of the two lengths (L2 norms).

    Each vector is first divided by its largest absolute value. That keeps the direction
    unchanged and avoids overflow or underflow for very large or very small finite values.
    Small floating point error is clamped into [-1, 1].
    """
    a = _finite_vector(left, "left")
    b = _finite_vector(right, "right")
    if len(a) != len(b):
        raise ValueError(f"vectors must have the same dimension, got {len(a)} and {len(b)}")
    a = _scale(a, "left")
    b = _scale(b, "right")
    dot = math.fsum(x * y for x, y in zip(a, b, strict=True))
    result = dot / (math.hypot(*a) * math.hypot(*b))
    return max(-1.0, min(1.0, result))


def cosine_similarity_numpy(left: Sequence[float], right: Sequence[float]) -> float:
    """The same cosine written with NumPy arrays, for comparison with the pure Python one."""
    a = np.array(_finite_vector(left, "left"), dtype=np.float64)
    b = np.array(_finite_vector(right, "right"), dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"vectors must have the same dimension, got {a.size} and {b.size}")
    a = a / np.max(np.abs(a)) if np.any(a) else a
    b = b / np.max(np.abs(b)) if np.any(b) else b
    norms = float(np.linalg.norm(a)) * float(np.linalg.norm(b))
    if norms == 0.0:
        raise ValueError("cosine is undefined for a zero vector")
    return float(np.clip(np.dot(a, b) / norms, -1.0, 1.0))


def softmax(logits: Sequence[float]) -> tuple[float, ...]:
    """Turn scores (logits) into non-negative weights that sum to 1.

    The largest logit is subtracted first, so exp() never overflows: softmax([1000, 1000])
    is (0.5, 0.5). The output says how the scores compare with each other. It is not the
    chance that any answer is true.
    """
    values = _finite_vector(logits, "logits")
    top = max(values)
    exps = [math.exp(value - top) for value in values]
    total = math.fsum(exps)
    return tuple(e / total for e in exps)


def sample_index(probabilities: Sequence[float], *, seed: int) -> int:
    """Draw one index from a probability distribution with a private seeded generator.

    The same seed gives the same draw. The global `random` state is never used or changed.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an int")
    probs = _finite_vector(probabilities, "probabilities")
    if any(p < 0 for p in probs):
        raise ValueError("probabilities must not be negative")
    if any(p > 1.0 for p in probs):
        raise ValueError("probabilities must be between 0 and 1")
    try:
        total = math.fsum(probs)
    except OverflowError as err:
        # Safety net: each value is at most 1, so this needs an absurdly long input.
        raise ValueError("probabilities are too large to add up; use a valid distribution") from err
    if abs(total - 1.0) > PROBABILITY_TOLERANCE:
        raise ValueError(f"probabilities must sum to 1, got {total!r}")
    draw = random.Random(seed).random() * total
    cumulative = 0.0
    last_possible = max(i for i, p in enumerate(probs) if p > 0)
    for index, p in enumerate(probs):
        cumulative += p
        if p > 0 and draw < cumulative:
            return index
    return last_possible


def _finite_vector(values: Sequence[float], name: str) -> tuple[float, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ValueError(f"{name} must be a sequence of numbers")
    if len(values) == 0:
        raise ValueError(f"{name} must not be empty")
    result = []
    for value in values:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
            raise ValueError(f"{name} must contain only real numbers, got {value!r}")
        try:
            number = float(value)
        except OverflowError as err:
            # Not shown with repr(): a huge int can be too long to turn into text.
            raise ValueError(
                f"{name} contains a number too large to convert to a float "
                f"(the limit is about {sys.float_info.max:.3e}); use smaller values"
            ) from err
        if not math.isfinite(number):
            raise ValueError(f"{name} must contain only finite numbers, got {value!r}")
        result.append(number)
    return tuple(result)


def _scale(values: tuple[float, ...], name: str) -> tuple[float, ...]:
    largest = max(abs(v) for v in values)
    if largest == 0.0:
        raise ValueError(f"cosine is undefined for a zero vector ({name})")
    return tuple(v / largest for v in values)
