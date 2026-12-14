from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
from week03_support import make_pair

from agentic_ai_lab.models.embedding_experiment import (
    VECTOR_PROVENANCE,
    VectorFixture,
    compare_rankings,
    load_vectors,
    rank_candidates,
)
from agentic_ai_lab.models.ml_baseline import FixtureError, MerchantPair, load_pairs


@pytest.fixture
def pairs(fixture_dir: Path) -> tuple[MerchantPair, ...]:
    return load_pairs(fixture_dir / "merchant_pairs.json")


@pytest.fixture
def vectors(fixture_dir: Path, pairs: tuple[MerchantPair, ...]) -> VectorFixture:
    return load_vectors(fixture_dir / "merchant_vectors.json", pairs)


def _tiny() -> tuple[tuple[MerchantPair, ...], VectorFixture]:
    """Hand-checkable case: one query, three candidates, one tie on each method."""
    pairs = (
        make_pair("p1", "g1", "q", "red kite cafe", "a", "red kite", True),
        make_pair("p2", "g1", "q", "red kite cafe", "b", "kite cafe", False),
        make_pair("p3", "g1", "q", "red kite cafe", "c", "blue mill", True),
    )
    vectors = VectorFixture(
        provenance=VECTOR_PROVENANCE,
        version="t",
        dimension=3,
        axes=("x", "y", "z"),
        vectors={
            "q": (1.0, 0.0, 0.0),
            "a": (0.0, 1.0, 0.0),
            "b": (1.0, 1.0, 0.0),
            "c": (2.0, 2.0, 0.0),
        },
    )
    return pairs, vectors


# rank_candidates


def test_lexical_ties_break_by_candidate_id() -> None:
    pairs, vectors = _tiny()
    ranked = rank_candidates("q", pairs, vectors, method="lexical", k=3)
    # a and b both share 2 of 3 words (2/3); c shares none.
    assert [r.candidate_id for r in ranked] == ["a", "b", "c"]
    assert [r.rank for r in ranked] == [1, 2, 3]
    assert ranked[0].score == pytest.approx(2 / 3)
    assert ranked[1].score == pytest.approx(2 / 3)
    assert ranked[2].score == 0.0
    assert {r.method for r in ranked} == {"lexical"}


def test_dense_ties_break_by_candidate_id() -> None:
    pairs, vectors = _tiny()
    ranked = rank_candidates("q", pairs, vectors, method="illustrative_dense", k=3)
    # b and c point the same way (cosine 0.7071); a is orthogonal (0).
    assert [r.candidate_id for r in ranked] == ["b", "c", "a"]
    assert ranked[0].score == ranked[1].score


def test_k_bounds_and_effective_k() -> None:
    pairs, vectors = _tiny()
    assert len(rank_candidates("q", pairs, vectors, method="lexical", k=1)) == 1
    assert len(rank_candidates("q", pairs, vectors, method="lexical", k=10)) == 3


@pytest.mark.parametrize("k", [0, -1, True, 1.0, "2", None])
def test_invalid_k(k: object) -> None:
    pairs, vectors = _tiny()
    with pytest.raises(ValueError, match="k must be a positive integer"):
        rank_candidates("q", pairs, vectors, method="lexical", k=k)  # type: ignore[arg-type]


@pytest.mark.parametrize("method", ["dense", "cosine", "", None])
def test_invalid_method(method: object) -> None:
    pairs, vectors = _tiny()
    with pytest.raises(ValueError, match="method must be one of"):
        rank_candidates("q", pairs, vectors, method=method, k=1)  # type: ignore[arg-type]


def test_unknown_query() -> None:
    pairs, vectors = _tiny()
    with pytest.raises(ValueError, match="unknown query_id 'zz'"):
        rank_candidates("zz", pairs, vectors, method="lexical", k=1)


def test_missing_vector_fails() -> None:
    pairs, vectors = _tiny()
    partial = dataclasses.replace(vectors, vectors={"q": (1.0, 0.0, 0.0)})
    with pytest.raises(ValueError, match="no vector for id 'a'"):
        rank_candidates("q", pairs, partial, method="illustrative_dense", k=1)


def test_scores_never_read_labels(pairs: tuple[MerchantPair, ...], vectors: VectorFixture) -> None:
    flipped = tuple(dataclasses.replace(p, is_match=not p.is_match) for p in pairs)
    for method in ("lexical", "illustrative_dense"):
        for query_id in sorted({p.query_id for p in pairs}):
            original = rank_candidates(query_id, pairs, vectors, method=method, k=3)
            other = rank_candidates(query_id, flipped, vectors, method=method, k=3)
            assert [(r.candidate_id, r.score) for r in original] == [
                (r.candidate_id, r.score) for r in other
            ]


# compare_rankings


def test_hand_calculated_metrics() -> None:
    pairs, vectors = _tiny()
    result = compare_rankings(pairs, vectors, k=2)
    (comparison,) = result.comparisons
    assert comparison.positive_ids == ("a", "c")
    assert comparison.pool_size == 3
    assert comparison.effective_k == 2
    lexical = comparison.lexical  # top 2: a (match), b (no match)
    assert lexical.hit is True
    assert lexical.precision == pytest.approx(0.5)
    assert lexical.recall == pytest.approx(0.5)
    assert lexical.false_positive_ids == ("b",)
    assert lexical.false_negative_ids == ("c",)
    dense = comparison.dense  # top 2: b (no match), c (match)
    assert dense.precision == pytest.approx(0.5)
    assert dense.false_negative_ids == ("a",)
    assert result.lexical.query_count == 1


def test_query_without_negative_is_rejected() -> None:
    pairs, vectors = _tiny()
    only_positive = tuple(p for p in pairs if p.is_match)
    with pytest.raises(ValueError, match="at least one positive and one negative"):
        compare_rankings(only_positive, vectors)


def test_committed_fixture_results(pairs: tuple[MerchantPair, ...], vectors: VectorFixture) -> None:
    result = compare_rankings(pairs, vectors)
    assert result.k == 3
    assert result.query_count == 6
    assert result.pair_count == 12
    for comparison in result.comparisons:
        assert comparison.effective_k == comparison.pool_size == 2
        # Same candidate pool for both methods.
        lexical_ids = {r.candidate_id for r in comparison.lexical.ranked}
        assert lexical_ids == {r.candidate_id for r in comparison.dense.ranked}

    top1 = compare_rankings(pairs, vectors, k=1)
    lexical_top = {c.query_id: c.lexical.ranked[0].candidate_id for c in top1.comparisons}
    dense_top = {c.query_id: c.dense.ranked[0].candidate_id for c in top1.comparisons}
    assert lexical_top == {
        "q01": "c01",
        "q02": "c04",
        "q03": "c06",
        "q04": "c07",
        "q05": "c10",
        "q06": "c12",
    }
    assert dense_top == {
        "q01": "c01",
        "q02": "c03",
        "q03": "c06",
        "q04": "c07",
        "q05": "c09",
        "q06": "c11",
    }
    assert top1.lexical.hit_rate == pytest.approx(2 / 6)
    assert top1.dense.hit_rate == pytest.approx(5 / 6)


def test_misleading_near_match_is_ranked_first(
    pairs: tuple[MerchantPair, ...], vectors: VectorFixture
) -> None:
    ranked = rank_candidates("q03", pairs, vectors, method="illustrative_dense", k=1)
    assert ranked[0].candidate_id == "c06"
    assert ranked[0].is_match is False
    assert ranked[0].score > 0.99


def test_relevant_alias_without_shared_words(
    pairs: tuple[MerchantPair, ...], vectors: VectorFixture
) -> None:
    lexical = rank_candidates("q06", pairs, vectors, method="lexical", k=2)
    dense = rank_candidates("q06", pairs, vectors, method="illustrative_dense", k=2)
    assert [(r.candidate_id, r.score) for r in lexical][1] == ("c11", 0.0)
    assert dense[0].candidate_id == "c11"


def test_output_is_stable_across_runs(
    pairs: tuple[MerchantPair, ...], vectors: VectorFixture
) -> None:
    assert compare_rankings(pairs, vectors) == compare_rankings(pairs, vectors)


# load_vectors


def _vector_data(fixture_dir: Path) -> dict:
    return json.loads((fixture_dir / "merchant_vectors.json").read_text(encoding="utf-8"))


def test_committed_vectors(vectors: VectorFixture) -> None:
    assert vectors.provenance == "hand_authored_illustrative_fixture"
    assert vectors.version == "merchant-vectors-v1"
    assert vectors.dimension == 5
    assert len(vectors.vectors) == 18
    with pytest.raises(TypeError):
        vectors.vectors["q01"] = (0.0,)  # type: ignore[index]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.update(provenance="model_output"), "provenance"),
        (lambda d: d.update(dimension=2), "dimension"),
        (lambda d: d.update(dimension=True), "dimension"),
        (lambda d: d.update(axes=["a", "a", "b", "c", "d"]), "axes"),
        (lambda d: d.update(version=""), "version"),
        (lambda d: d.pop("construction_note"), "missing field"),
        (lambda d: d.update(source="x"), "unknown field"),
        (lambda d: d["vectors"][0].update(values=[1, 2, 3]), r"vectors\[0\] \(q01\).*5 numbers"),
        (lambda d: d["vectors"][1].update(values=[0, 0, 0, 0, 0]), r"\(c01\).*all zeros"),
        (lambda d: d["vectors"][2].update(values=[1, True, 0, 0, 0]), "only numbers"),
        (lambda d: d["vectors"][2].update(values=[1, "0", 0, 0, 0]), "only numbers"),
        (lambda d: d["vectors"][2].update(values=[1, float("nan"), 0, 0, 0]), "finite"),
        (lambda d: d["vectors"][3].update(id="q01"), "duplicate id 'q01'"),
        (lambda d: d["vectors"][3].pop("note"), r"vectors\[3\]: must be an object"),
        (lambda d: d["vectors"].pop(), r"no vector for id\(s\) \['c12'\]"),
        (
            lambda d: d["vectors"].append({"id": "c99", "values": [1, 0, 0, 0, 0], "note": ""}),
            r"\['c99'\] are not used",
        ),
    ],
)
def test_load_vectors_rejects_invalid_fixture(
    tmp_path: Path,
    fixture_dir: Path,
    pairs: tuple[MerchantPair, ...],
    change: object,
    message: str,
) -> None:
    data = _vector_data(fixture_dir)
    change(data)  # type: ignore[operator]
    path = tmp_path / "vectors.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(FixtureError, match=message):
        load_vectors(path, pairs)


def test_load_vectors_missing_file(tmp_path: Path, pairs: tuple[MerchantPair, ...]) -> None:
    with pytest.raises(FixtureError, match="not found"):
        load_vectors(tmp_path / "missing.json", pairs)


def _edited_vectors_file(tmp_path: Path, fixture_dir: Path, old: str, new: str) -> Path:
    text = (fixture_dir / "merchant_vectors.json").read_text(encoding="utf-8")
    assert old in text
    path = tmp_path / "vectors.json"
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("{\n", '{\n  "dimension": 4,\n', r"top level: duplicate key 'dimension'"),
        (
            '{"id": "c01", "values"',
            '{"id": "c01", "values": [0, 0, 0, 0, 1], "values"',
            r"vectors\[1\]: duplicate key 'values'",
        ),
        (
            '{"id": "c12",',
            '{"id": "c99", "id": "c12",',
            r"vectors\[17\]: duplicate key 'id'",
        ),
    ],
)
def test_load_vectors_rejects_duplicate_keys(
    tmp_path: Path,
    fixture_dir: Path,
    pairs: tuple[MerchantPair, ...],
    old: str,
    new: str,
    message: str,
) -> None:
    path = _edited_vectors_file(tmp_path, fixture_dir, old, new)
    json.loads(path.read_text(encoding="utf-8"))  # plain json accepts it
    with pytest.raises(FixtureError, match=message):
        load_vectors(path, pairs)


@pytest.mark.parametrize("value", ["1" + "0" * 400, "-" + "9" * 309])
def test_load_vectors_rejects_integer_too_large_for_a_float(
    tmp_path: Path, fixture_dir: Path, pairs: tuple[MerchantPair, ...], value: str
) -> None:
    # A JSON integer literal is parsed as a Python int, which float() cannot always hold.
    path = _edited_vectors_file(
        tmp_path,
        fixture_dir,
        '{"id": "c01", "values": [0.9,',
        f'{{"id": "c01", "values": [{value},',
    )
    with pytest.raises(
        FixtureError, match=r"vectors\[1\] \(c01\): field 'values' contains a number too large"
    ) as info:
        load_vectors(path, pairs)
    assert isinstance(info.value.__cause__, OverflowError)


def test_load_vectors_malformed_json(tmp_path: Path, pairs: tuple[MerchantPair, ...]) -> None:
    path = tmp_path / "vectors.json"
    path.write_text("{", encoding="utf-8")
    with pytest.raises(FixtureError, match="malformed JSON"):
        load_vectors(path, pairs)
