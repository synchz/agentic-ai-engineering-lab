"""D01: labeled merchant pairs, a group-level split, a fixed rule baseline and metrics.

The rule baseline is not a trained model. It has no weights and nothing is fitted: it applies
one fixed rule (equality after normalization) to every pair. It exists so the evaluation ideas
(split, held-out test, confusion counts, precision and recall) can be seen without any model.
"""

from __future__ import annotations

import json
import random
import sys
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PAIR_FIELDS = frozenset(
    {"pair_id", "group_id", "query_id", "query_text", "candidate_id", "candidate_text", "is_match"}
)
PAIRS_TOP_LEVEL_FIELDS = frozenset({"dataset_id", "provenance", "labeling_note", "pairs"})
PAIRS_PROVENANCE = "synthetic_hand_labeled"
MIN_GROUPS = 3


class FixtureError(ValueError):
    """A fixture file is missing, malformed or inconsistent. The message names the file."""


@dataclass(frozen=True, slots=True)
class MerchantPair:
    """One query and one candidate merchant name with a human-authored label.

    `is_match` is the truth for this exercise only: a person wrote it before any score was
    computed. It is never derived from a similarity score.
    """

    pair_id: str
    group_id: str
    query_id: str
    query_text: str
    candidate_id: str
    candidate_text: str
    is_match: bool

    def __post_init__(self) -> None:
        for name in ("pair_id", "group_id", "query_id", "candidate_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value or value != value.strip():
                raise ValueError(f"{name} must be a non-empty string without outer spaces")
        for name in ("query_text", "candidate_text"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-blank string")
            if not normalize_name(value):
                raise ValueError(f"{name} must contain at least one letter or digit")
        if not isinstance(self.is_match, bool):
            raise ValueError("is_match must be a bool")


@dataclass(frozen=True, slots=True)
class DatasetSplit:
    """Pairs divided by group into train, validation and test partitions."""

    seed: int
    train: tuple[MerchantPair, ...]
    validation: tuple[MerchantPair, ...]
    test: tuple[MerchantPair, ...]

    def partitions(self) -> tuple[tuple[str, tuple[MerchantPair, ...]], ...]:
        return (("train", self.train), ("validation", self.validation), ("test", self.test))

    def groups(self, name: str) -> tuple[str, ...]:
        """Sorted group ids of one partition."""
        pairs = dict(self.partitions())[name]
        return tuple(sorted({pair.group_id for pair in pairs}))


@dataclass(frozen=True, slots=True)
class ClassificationMetrics:
    """Confusion counts and the ratios built from them. None means undefined (0 / 0)."""

    tp: int
    fp: int
    tn: int
    fn: int
    precision: float | None
    recall: float | None
    accuracy: float

    @property
    def total(self) -> int:
        return self.tp + self.fp + self.tn + self.fn


def normalize_name(text: str) -> str:
    """Casefold, turn every character that is not a letter or digit into a space, and
    collapse runs of spaces.

    "Maple-Fern  BAKERY!" becomes "maple fern bakery". There is no fuzzy matching, spelling
    correction or abbreviation expansion: "NRTH" stays "nrth".
    """
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    kept = (ch if _is_word_char(ch) else " " for ch in text.casefold())
    return " ".join("".join(kept).split())


def _is_word_char(ch: str) -> bool:
    # Letters and digits in any script, plus combining marks such as Devanagari vowel signs.
    return ch.isalnum() or unicodedata.category(ch).startswith("M")


def predict_rule(query: str, candidate: str) -> bool:
    """Fixed rule: a match only if both names are equal after normalization.

    A name that normalizes to nothing never matches: no evidence is not a match.
    """
    left = normalize_name(query)
    right = normalize_name(candidate)
    return bool(left) and left == right


def classification_metrics(
    labels: Sequence[bool], predictions: Sequence[bool]
) -> ClassificationMetrics:
    """Count TP, FP, TN and FN and compute precision, recall and accuracy.

    precision = TP / (TP + FP), recall = TP / (TP + FN), accuracy = (TP + TN) / N.
    An empty precision or recall denominator gives None, never 0 or 1.
    """
    labels = _strict_bools(labels, "labels")
    predictions = _strict_bools(predictions, "predictions")
    if not labels:
        raise ValueError("cannot evaluate an empty set of labels")
    if len(labels) != len(predictions):
        raise ValueError(
            f"labels and predictions must have the same length, got {len(labels)} "
            f"and {len(predictions)}"
        )
    tp = sum(1 for label, pred in zip(labels, predictions, strict=True) if label and pred)
    fp = sum(1 for label, pred in zip(labels, predictions, strict=True) if not label and pred)
    tn = sum(1 for label, pred in zip(labels, predictions, strict=True) if not label and not pred)
    fn = sum(1 for label, pred in zip(labels, predictions, strict=True) if label and not pred)
    return ClassificationMetrics(
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn) if tp + fn else None,
        accuracy=(tp + tn) / len(labels),
    )


def format_ratio(value: float | None) -> str:
    """Render a ratio with three decimals, or "undefined" for None."""
    return "undefined" if value is None else f"{value:.3f}"


def split_pairs(pairs: Sequence[MerchantPair], *, seed: int) -> DatasetSplit:
    """Split pairs by group, never by row, into train, validation and test.

    Groups are sorted by id, shuffled with `random.Random(seed)` and allocated in that
    order: the first n // 3 groups go to test, the next n // 3 to validation, the rest to
    train. A whole group always lands in one partition, so the same query never appears on
    both sides. Each partition must hold at least one positive and one negative pair.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an int")
    pairs = tuple(pairs)
    validate_pairs(pairs)
    group_ids = sorted({pair.group_id for pair in pairs})
    if len(group_ids) < MIN_GROUPS:
        raise ValueError(
            f"need at least {MIN_GROUPS} groups to split, got {len(group_ids)}: {group_ids}"
        )
    _check_no_shared_identity(pairs)

    order = list(group_ids)
    random.Random(seed).shuffle(order)
    per_holdout = len(order) // 3
    test_groups = set(order[:per_holdout])
    validation_groups = set(order[per_holdout : 2 * per_holdout])

    def pick(groups: set[str] | None) -> tuple[MerchantPair, ...]:
        if groups is None:
            taken = test_groups | validation_groups
            return tuple(pair for pair in pairs if pair.group_id not in taken)
        return tuple(pair for pair in pairs if pair.group_id in groups)

    split = DatasetSplit(
        seed=seed, train=pick(None), validation=pick(validation_groups), test=pick(test_groups)
    )
    for name, part in split.partitions():
        labels = {pair.is_match for pair in part}
        if labels != {True, False}:
            raise ValueError(
                f"partition '{name}' must contain positive and negative pairs, "
                f"got groups {split.groups(name)}"
            )
    return split


def validate_pairs(pairs: Sequence[MerchantPair]) -> None:
    """Reject duplicate ids, conflicting rows and ids used in two roles."""
    if not pairs:
        raise ValueError("no pairs given")
    for pair in pairs:
        if not isinstance(pair, MerchantPair):
            raise ValueError("every item must be a MerchantPair")
    seen_pairs: set[str] = set()
    seen_links: set[tuple[str, str]] = set()
    queries: dict[str, tuple[str, str]] = {}
    candidates: dict[str, str] = {}
    for pair in pairs:
        if pair.pair_id in seen_pairs:
            raise ValueError(f"duplicate pair_id {pair.pair_id!r}")
        seen_pairs.add(pair.pair_id)
        link = (pair.query_id, pair.candidate_id)
        if link in seen_links:
            raise ValueError(
                f"pair {pair.pair_id!r} repeats query {pair.query_id!r} and candidate "
                f"{pair.candidate_id!r}; one label per query and candidate"
            )
        seen_links.add(link)
        known = queries.setdefault(pair.query_id, (pair.query_text, pair.group_id))
        if known != (pair.query_text, pair.group_id):
            raise ValueError(
                f"pair {pair.pair_id!r}: query {pair.query_id!r} has a different "
                "query_text or group_id than an earlier pair"
            )
        if candidates.setdefault(pair.candidate_id, pair.candidate_text) != pair.candidate_text:
            raise ValueError(
                f"pair {pair.pair_id!r}: candidate {pair.candidate_id!r} has a different "
                "candidate_text than an earlier pair"
            )
    both = sorted(set(queries) & set(candidates))
    if both:
        raise ValueError(f"ids used as both query_id and candidate_id: {both}")


def load_pairs(path: Path) -> tuple[MerchantPair, ...]:
    """Read and validate the labeled pairs fixture. Errors name the file, row and field."""
    data = read_json_object(path)
    _check_fields(data, PAIRS_TOP_LEVEL_FIELDS, f"{path}")
    if data["provenance"] != PAIRS_PROVENANCE:
        raise FixtureError(f"{path}: field 'provenance' must be {PAIRS_PROVENANCE!r}")
    rows = data["pairs"]
    if not isinstance(rows, list) or not rows:
        raise FixtureError(f"{path}: field 'pairs' must be a non-empty list")
    pairs = []
    for index, row in enumerate(rows):
        where = f"{path}: pairs[{index}]"
        if not isinstance(row, dict):
            raise FixtureError(f"{where}: must be an object")
        _check_fields(row, PAIR_FIELDS, where)
        if not isinstance(row["is_match"], bool):
            raise FixtureError(f"{where}: field 'is_match' must be true or false")
        try:
            pairs.append(MerchantPair(**row))
        except ValueError as err:
            raise FixtureError(f"{where}: {err}") from err
    try:
        validate_pairs(pairs)
    except ValueError as err:
        raise FixtureError(f"{path}: {err}") from err
    return tuple(pairs)


def read_json_object(path: Path) -> dict[str, Any]:
    """Read a UTF-8 JSON file whose top level is an object, wrapping every failure."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError as err:
        raise FixtureError(f"{path}: fixture file not found") from err
    except (OSError, UnicodeDecodeError) as err:
        raise FixtureError(f"{path}: cannot read fixture: {err}") from err
    try:
        data = loads_without_duplicate_keys(text)
    except json.JSONDecodeError as err:
        raise FixtureError(
            f"{path}: malformed JSON at line {err.lineno} column {err.colno}: {err.msg}"
        ) from err
    except DuplicateKeyError as err:
        raise FixtureError(f"{path}: {err}") from err
    except ValueError as err:  # for example IntegerTooLongError
        raise FixtureError(f"{path}: cannot parse JSON: {err}") from err
    except RecursionError as err:
        raise FixtureError(f"{path}: JSON is nested too deeply") from err
    if not isinstance(data, dict):
        raise FixtureError(f"{path}: top level must be a JSON object")
    return data


class DuplicateKeyError(ValueError):
    """A JSON object repeats a key. `location` is where the object sits in the document."""

    def __init__(self, location: str, key: str) -> None:
        super().__init__(
            f"{location}: duplicate key {key!r}; each key may appear only once in an object"
        )
        self.location = location
        self.key = key


class IntegerTooLongError(ValueError):
    """A JSON integer literal has more digits than Python will convert."""

    def __init__(self, limit: int) -> None:
        super().__init__(
            f"an integer has more than {limit} digits, which is too large to read; "
            "use smaller numbers"
        )
        self.limit = limit


class _ObjectWithDuplicates(dict[str, Any]):
    """A parsed JSON object that repeated at least one key; the first repeat is kept."""

    duplicate: str = ""


def loads_without_duplicate_keys(text: str) -> Any:
    """Parse JSON like json.loads, but reject an object that repeats a key at any depth.

    json.loads would silently keep the last value. The error names the location of the
    object, such as "top level" or "pairs[3]", and the repeated key. An integer literal
    longer than Python's digit limit raises IntegerTooLongError with a plain message.
    """
    data = json.loads(text, object_pairs_hook=_collect_object, parse_int=_parse_int)
    found = _first_duplicate(data)
    if found is not None:
        raise DuplicateKeyError(*found)
    return data


def _parse_int(literal: str) -> int:
    limit = sys.get_int_max_str_digits()
    if limit and len(literal.lstrip("-")) > limit:
        raise IntegerTooLongError(limit)
    return int(literal)


def _collect_object(items: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in items:
        if key in result:
            marked = _ObjectWithDuplicates(items)
            marked.duplicate = key
            return marked
        result[key] = value
    return result


def _first_duplicate(data: Any) -> tuple[str, str] | None:
    """Walk the parsed document in order and return (location, key) of the first repeat."""
    stack: list[tuple[Any, str]] = [(data, "")]
    while stack:
        item, location = stack.pop()
        if isinstance(item, _ObjectWithDuplicates):
            return location or "top level", item.duplicate
        if isinstance(item, dict):
            children = [(v, f"{location}.{k}" if location else k) for k, v in item.items()]
        elif isinstance(item, list):
            children = [(v, f"{location}[{i}]") for i, v in enumerate(item)]
        else:
            continue
        stack.extend(reversed(children))
    return None


def _check_fields(data: dict[str, Any], expected: frozenset[str], where: str) -> None:
    missing = sorted(expected - data.keys())
    unknown = sorted(data.keys() - expected)
    if missing:
        raise FixtureError(f"{where}: missing field(s) {missing}")
    if unknown:
        raise FixtureError(f"{where}: unknown field(s) {unknown}")


def _check_no_shared_identity(pairs: Sequence[MerchantPair]) -> None:
    """A normalized name may belong to one group only, otherwise it could leak across."""
    owner: dict[str, str] = {}
    for pair in pairs:
        for text in (pair.query_text, pair.candidate_text):
            name = normalize_name(text)
            group = owner.setdefault(name, pair.group_id)
            if group != pair.group_id:
                raise ValueError(
                    f"normalized name {name!r} appears in groups {group!r} and "
                    f"{pair.group_id!r}; merge the groups so it cannot leak across partitions"
                )


def _strict_bools(values: Sequence[bool], name: str) -> tuple[bool, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ValueError(f"{name} must be a sequence of bools")
    for value in values:
        if not isinstance(value, bool):
            raise ValueError(f"{name} must contain only True or False, got {value!r}")
    return tuple(values)
