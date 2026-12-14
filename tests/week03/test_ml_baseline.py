from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
from week03_support import make_pair, small_pairs

from agentic_ai_lab.models.ml_baseline import (
    DuplicateKeyError,
    FixtureError,
    classification_metrics,
    format_ratio,
    load_pairs,
    loads_without_duplicate_keys,
    normalize_name,
    predict_rule,
    read_json_object,
    split_pairs,
)

SEED = 20261221


def _write(path: Path, data: object) -> Path:
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _fixture_data(fixture_dir: Path) -> dict:
    return json.loads((fixture_dir / "merchant_pairs.json").read_text(encoding="utf-8"))


# normalize_name and predict_rule


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Maple Fern Bakery", "maple fern bakery"),
        ("maple-fern   BAKERY!", "maple fern bakery"),
        ("  JUNIPER HILL GROCERS. ", "juniper hill grocers"),
        ("Café & Co", "café co"),
        ("snake_case", "snake case"),
        ("नमस्ते", "नमस्ते"),
        ("!!!", ""),
        ("", ""),
    ],
)
def test_normalize_name(text: str, expected: str) -> None:
    assert normalize_name(text) == expected


def test_normalize_name_rejects_non_string() -> None:
    with pytest.raises(ValueError, match="string"):
        normalize_name(None)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("query", "candidate", "expected"),
    [
        ("Maple Fern Bakery", "maple-fern bakery", True),
        ("Juniper Hill Grocers", "JUNIPER HILL GROCERS.", True),
        ("NRTH STAR CYCLES", "Northstar Cycle Works", False),  # real alias, rule misses it
        ("Juniper Hill Grocers", "Juniper Hall Grocers", False),  # lookalike
        ("!!!", "???", False),  # no words is never a match
    ],
)
def test_predict_rule(query: str, candidate: str, expected: bool) -> None:
    assert predict_rule(query, candidate) is expected


# classification_metrics


def test_hand_worked_confusion_matrix() -> None:
    labels = [True, True, False, False, False]
    predictions = [True, False, False, False, True]
    m = classification_metrics(labels, predictions)
    assert (m.tp, m.fp, m.tn, m.fn, m.total) == (1, 1, 2, 1, 5)
    assert m.precision == pytest.approx(0.5)
    assert m.recall == pytest.approx(0.5)
    assert m.accuracy == pytest.approx(0.6)


def test_zero_denominators_are_undefined_not_zero_or_one() -> None:
    m = classification_metrics([False, False], [False, False])
    assert m.precision is None
    assert m.recall is None
    assert m.accuracy == 1.0
    assert format_ratio(m.precision) == "undefined"
    assert format_ratio(0.5) == "0.500"


def test_always_no_match_hides_poor_recall() -> None:
    labels = [True] + [False] * 9
    m = classification_metrics(labels, [False] * 10)
    assert m.accuracy == pytest.approx(0.9)
    assert m.recall == 0.0
    assert m.precision is None


@pytest.mark.parametrize(
    ("labels", "predictions", "message"),
    [
        ([], [], "empty"),
        ([True], [True, False], "same length"),
        ([1, 0], [True, False], "only True or False"),
        ([True, False], [True, "no"], "only True or False"),
        ("TF", "TF", "sequence of bools"),
    ],
)
def test_classification_metrics_rejects_bad_input(
    labels: object, predictions: object, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        classification_metrics(labels, predictions)  # type: ignore[arg-type]


# split_pairs


def test_split_on_committed_fixture(fixture_dir: Path) -> None:
    pairs = load_pairs(fixture_dir / "merchant_pairs.json")
    split = split_pairs(pairs, seed=SEED)
    assert split.groups("train") == ("g01-bakery", "g06-taxi")
    assert split.groups("validation") == ("g03-pharmacy", "g04-grocer")
    assert split.groups("test") == ("g02-cycles", "g05-cafe")
    ids = [p.pair_id for _, part in split.partitions() for p in part]
    assert sorted(ids) == sorted(p.pair_id for p in pairs)
    assert len(ids) == len(set(ids))
    for _, part in split.partitions():
        assert {p.is_match for p in part} == {True, False}


def test_split_has_no_group_query_or_name_leakage(fixture_dir: Path) -> None:
    pairs = load_pairs(fixture_dir / "merchant_pairs.json")
    split = split_pairs(pairs, seed=SEED)
    seen: dict[str, str] = {}
    for name, part in split.partitions():
        for pair in part:
            for key in (
                pair.group_id,
                pair.query_id,
                normalize_name(pair.query_text),
                normalize_name(pair.candidate_text),
            ):
                assert seen.setdefault(key, name) == name


def test_split_is_repeatable_and_depends_on_seed() -> None:
    pairs = small_pairs(groups=9)
    first = split_pairs(pairs, seed=1)
    assert split_pairs(pairs, seed=1) == first
    assert any(split_pairs(pairs, seed=s) != first for s in range(2, 10))


def test_split_does_not_depend_on_input_order() -> None:
    pairs = small_pairs(groups=6)
    a = split_pairs(pairs, seed=3)
    b = split_pairs(tuple(reversed(pairs)), seed=3)
    for name in ("train", "validation", "test"):
        assert a.groups(name) == b.groups(name)


def test_split_needs_three_groups() -> None:
    with pytest.raises(ValueError, match="at least 3 groups"):
        split_pairs(small_pairs(groups=2), seed=1)


def test_split_rejects_partition_without_both_labels() -> None:
    pairs = list(small_pairs(groups=3))
    # Group g0 keeps only its positive pair; whichever partition gets it lacks a negative.
    pairs = [p for p in pairs if p.pair_id != "p0b"]
    with pytest.raises(ValueError, match="positive and negative"):
        split_pairs(pairs, seed=1)


def test_split_rejects_name_shared_by_two_groups() -> None:
    pairs = list(small_pairs(groups=3))
    pairs.append(make_pair("px", "g1", "q1", "Shop 1", "cx", "Stall 0", False))
    with pytest.raises(ValueError, match="merge the groups"):
        split_pairs(pairs, seed=1)


@pytest.mark.parametrize("seed", [True, 1.5, "1", None])
def test_split_rejects_bad_seed(seed: object) -> None:
    with pytest.raises(ValueError, match="seed"):
        split_pairs(small_pairs(), seed=seed)  # type: ignore[arg-type]


def test_split_rejects_contradictory_metadata() -> None:
    pairs = list(small_pairs())
    pairs.append(make_pair("px", "g9", "q0", "Shop 0", "cx", "Kiosk 0", False))
    with pytest.raises(ValueError, match="different query_text or group_id"):
        split_pairs(pairs, seed=1)


def test_predictions_do_not_use_labels(fixture_dir: Path) -> None:
    pairs = load_pairs(fixture_dir / "merchant_pairs.json")
    test_part = split_pairs(pairs, seed=SEED).test
    flipped = [dataclasses.replace(p, is_match=not p.is_match) for p in test_part]
    original = [predict_rule(p.query_text, p.candidate_text) for p in test_part]
    assert [predict_rule(p.query_text, p.candidate_text) for p in flipped] == original


def test_committed_test_split_metrics(fixture_dir: Path) -> None:
    pairs = load_pairs(fixture_dir / "merchant_pairs.json")
    test_part = split_pairs(pairs, seed=SEED).test
    m = classification_metrics(
        [p.is_match for p in test_part],
        [predict_rule(p.query_text, p.candidate_text) for p in test_part],
    )
    assert (m.tp, m.fp, m.tn, m.fn) == (0, 0, 2, 2)
    assert m.precision is None


# load_pairs


def test_committed_fixture_shape(fixture_dir: Path) -> None:
    pairs = load_pairs(fixture_dir / "merchant_pairs.json")
    assert len(pairs) == 12
    assert sum(p.is_match for p in pairs) == 6
    assert len({p.group_id for p in pairs}) == 6
    assert len({p.query_id for p in pairs}) == 6
    rule_misses = [
        p for p in pairs if p.is_match and not predict_rule(p.query_text, p.candidate_text)
    ]
    assert len(rule_misses) >= 3


def test_load_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FixtureError, match="not found") as info:
        load_pairs(tmp_path / "nope.json")
    assert isinstance(info.value.__cause__, FileNotFoundError)


def test_load_malformed_json(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text('{"pairs": [', encoding="utf-8")
    with pytest.raises(FixtureError, match="malformed JSON at line 1"):
        load_pairs(path)


def test_load_top_level_must_be_object(tmp_path: Path) -> None:
    with pytest.raises(FixtureError, match="top level"):
        load_pairs(_write(tmp_path / "list.json", []))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d["pairs"][2].update(is_match="yes"), r"pairs\[2\]: field 'is_match'"),
        (lambda d: d["pairs"][0].pop("group_id"), r"pairs\[0\]: missing field\(s\) \['group_id'\]"),
        (lambda d: d["pairs"][1].update(score=0.9), r"pairs\[1\]: unknown field\(s\) \['score'\]"),
        (lambda d: d["pairs"][3].update(candidate_text="   "), r"pairs\[3\]: candidate_text"),
        (lambda d: d["pairs"][3].update(query_id=""), r"pairs\[3\]: query_id"),
        (lambda d: d["pairs"][1].update(pair_id="p01"), "duplicate pair_id 'p01'"),
        (lambda d: d["pairs"][1].update(query_text="Other"), "different query_text"),
        (lambda d: d["pairs"][1].update(group_id="g99"), "different query_text or group_id"),
        (lambda d: d["pairs"][1].update(candidate_id="c01"), "one label per query and candidate"),
        (lambda d: d["pairs"][3].update(candidate_id="c01"), "different candidate_text"),
        (lambda d: d["pairs"][1].update(candidate_id="q02"), "both query_id and candidate_id"),
        (lambda d: d.update(provenance="scraped"), "provenance"),
        (lambda d: d.update(pairs=[]), "non-empty list"),
        (lambda d: d.update(extra=1), "unknown field"),
    ],
)
def test_load_rejects_invalid_rows(
    tmp_path: Path, fixture_dir: Path, change: object, message: str
) -> None:
    data = _fixture_data(fixture_dir)
    change(data)  # type: ignore[operator]
    path = _write(tmp_path / "pairs.json", data)
    with pytest.raises(FixtureError, match=message) as info:
        load_pairs(path)
    assert str(path) in str(info.value)


def _edited_pairs_file(tmp_path: Path, fixture_dir: Path, old: str, new: str) -> Path:
    text = (fixture_dir / "merchant_pairs.json").read_text(encoding="utf-8")
    assert text.count(old) >= 1
    path = tmp_path / "pairs.json"
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        # json.loads alone would keep the last value of each repeated key without a word.
        ("{\n", '{\n  "pairs": [],\n', r"top level: duplicate key 'pairs'"),
        (
            '"pair_id": "p01",',
            '"pair_id": "p01",\n      "is_match": false,',
            r"pairs\[0\]: duplicate key 'is_match'",
        ),
        (
            '"pair_id": "p12",',
            '"pair_id": "p99",\n      "pair_id": "p12",',
            r"pairs\[11\]: duplicate key 'pair_id'",
        ),
    ],
)
def test_load_rejects_duplicate_keys(
    tmp_path: Path, fixture_dir: Path, old: str, new: str, message: str
) -> None:
    path = _edited_pairs_file(tmp_path, fixture_dir, old, new)
    json.loads(path.read_text(encoding="utf-8"))  # plain json accepts it
    with pytest.raises(FixtureError, match=message) as info:
        load_pairs(path)
    assert str(path) in str(info.value)
    assert isinstance(info.value.__cause__, DuplicateKeyError)


@pytest.mark.parametrize(
    ("text", "location", "key"),
    [
        ('{"a": 1, "a": 1}', "top level", "a"),
        ('{"p": [{"x": 1}, {"y": {"z": 1, "z": 2}}]}', "p[1].y", "z"),
        ('[{"a": 1}, {"b": 2, "b": 3}]', "[1]", "b"),
        ('{"a": {"k": 1, "k": 2}, "a": 3}', "top level", "a"),  # outermost repeat first
    ],
)
def test_duplicate_key_location(text: str, location: str, key: str) -> None:
    with pytest.raises(DuplicateKeyError) as info:
        loads_without_duplicate_keys(text)
    assert (info.value.location, info.value.key) == (location, key)


@pytest.mark.parametrize("name", ["merchant_pairs.json", "merchant_vectors.json"])
def test_committed_fixtures_have_no_duplicate_keys(fixture_dir: Path, name: str) -> None:
    text = (fixture_dir / name).read_text(encoding="utf-8")
    assert loads_without_duplicate_keys(text) == json.loads(text)
    assert read_json_object(fixture_dir / name) == json.loads(text)


def test_load_rejects_integer_with_too_many_digits(tmp_path: Path, fixture_dir: Path) -> None:
    # Python refuses to parse an int literal over 4300 digits with a plain ValueError.
    path = _edited_pairs_file(
        tmp_path, fixture_dir, '"is_match": true', '"is_match": 1' + "0" * 5000
    )
    with pytest.raises(FixtureError, match="cannot parse JSON") as info:
        load_pairs(path)
    message = str(info.value)
    assert message == (
        f"{path}: cannot parse JSON: an integer has more than 4300 digits, "
        "which is too large to read; use smaller numbers"
    )
    assert "set_int_max_str_digits" not in message


def test_negative_integer_with_too_many_digits_gives_plain_message() -> None:
    text = '{"n": -' + "9" * 5000 + "}"
    with pytest.raises(ValueError, match="more than 4300 digits") as info:
        loads_without_duplicate_keys(text)
    assert "set_int_max_str_digits" not in str(info.value)


def test_integer_at_the_digit_limit_still_parses() -> None:
    digits = "9" * 4300
    assert loads_without_duplicate_keys('{"n": ' + digits + "}") == {"n": int(digits)}


def test_merchant_pair_is_frozen() -> None:
    pair = small_pairs()[0]
    with pytest.raises(dataclasses.FrozenInstanceError):
        pair.is_match = False  # type: ignore[misc]
