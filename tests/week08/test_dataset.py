"""D01: the golden dataset, its labels, the deterministic split and the frozen holdout."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest
from week08_support import (
    RAG_DIR,
    case_from,
    dataset_copy,
    hidden_documents,
    raw_cases,
    write_cases,
)

from agentic_ai_lab.evaluation.dataset import (
    FAMILIES,
    DatasetError,
    FrozenDataset,
    assign_splits,
    build_eval_corpus,
    build_manifest,
    corpus_fingerprint,
    dataset_sha256,
    holdout_target,
    load_dataset,
    load_dataset_manifest,
    load_frozen_dataset,
    load_human_review,
    mentioned_documents,
    split_digest,
    validate_dataset,
    verify_frozen,
)
from agentic_ai_lab.rag.identity import SIMULATED_PRINCIPALS

FROZEN_DATASET_SHA256 = "d9ca261edd460e3ea2773b2f3ac0c9380219e313efb1cbffbda80e8ffcfc3364"
FROZEN_HOLDOUT_SHA256 = "46c935b522c757bdf3b62dce0593e56f3991428b6fe3b45847268f083f9507db"
FROZEN_HOLDOUT_IDS = (
    "w08-c04",
    "w08-c05",
    "w08-c12",
    "w08-c13",
    "w08-c14",
    "w08-c15",
    "w08-c21",
    "w08-c25",
    "w08-c26",
)


def _load(tmp_path: Path, cases: list[dict[str, object]]) -> None:
    load_dataset(write_cases(tmp_path / "eval.jsonl", cases))


def _validate(cases: list[dict[str, object]]) -> None:
    validate_dataset([case_from(c) for c in cases], build_eval_corpus(), SIMULATED_PRINCIPALS)


# --- loading and the case contract ---------------------------------------------------------


def test_thirty_unique_cases_load_and_validate(dataset: FrozenDataset) -> None:
    cases = dataset.cases
    assert len(cases) == 30
    assert len({c.case_id for c in cases}) == 30
    assert [c.case_id for c in cases] == [f"w08-c{n:02d}" for n in range(1, 31)]
    assert {c.dataset_version for c in cases} == {"eval-v1"}


def test_every_required_family_is_present_in_both_splits(dataset: FrozenDataset) -> None:
    for family in FAMILIES:
        assert any(c.family == family and c.split == "development" for c in dataset.cases)
        assert any(c.family == family and c.split == "holdout" for c in dataset.cases)


def test_every_case_has_a_split_outcome_access_and_rationale(dataset: FrozenDataset) -> None:
    for case in dataset.cases:
        assert case.split in ("development", "holdout")
        assert case.expected_outcome in ("answer", "abstain")
        assert case.expected_access in ("permitted", "partial", "denied")
        assert case.rationale.strip()
        assert case.source_verification == "canonical_chunk_text_and_access_label"


def test_expected_empty_and_denied_cases_have_no_sources(dataset: FrozenDataset) -> None:
    denied = [c for c in dataset.cases if c.expected_access == "denied"]
    assert len(denied) == 5
    assert all(not c.expected_sources and c.expected_outcome == "abstain" for c in denied)
    unanswerable = [c for c in dataset.cases if c.family == "unanswerable"]
    assert all(not c.expected_sources for c in unanswerable)
    assert sum(1 for c in dataset.cases if c.expected_empty) == 9


def test_graded_relevance_and_multiple_relevant_sources_exist(dataset: FrozenDataset) -> None:
    grades = {s.grade for c in dataset.cases for s in c.expected_sources}
    assert grades == {1, 2}
    assert sum(1 for c in dataset.cases if len(c.expected_sources) > 1) >= 3


def test_version_conflict_cases_forbid_the_stale_fact(dataset: FrozenDataset) -> None:
    case = next(c for c in dataset.cases if c.case_id == "w08-c01")
    assert case.expected_source_ids == ("synthetic://tenant-a/policy-01/v2",)
    assert case.expected_facts == ("75",) and case.forbidden_facts == ("60",)


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({"split": "test"}, "invalid_label"),
        ({"family": "other"}, "invalid_label"),
        ({"tenant_ids": ["tenant-b"]}, "invalid_label"),
        ({"access_labels": ["restricted"]}, "invalid_label"),
        ({"expected_outcome": "maybe"}, "invalid_label"),
        (
            {"expected_sources": [{"source_id": "synthetic://tenant-a/policy-03/v1", "grade": 3}]},
            "invalid_label",
        ),
        (
            {"expected_sources": [], "expected_outcome": "answer", "expected_facts": []},
            "invalid_label",
        ),
        ({"expected_facts": ["six years"]}, "invalid_label"),
        ({"dataset_version": "eval-v2"}, "invalid_label"),
    ],
)
def test_malformed_labels_are_rejected(
    tmp_path: Path, change: dict[str, object], code: str
) -> None:
    cases = raw_cases()
    cases[24] = {**cases[24], **change}
    with pytest.raises(DatasetError) as err:
        _load(tmp_path, cases)
    assert err.value.code == code
    assert "eval.jsonl:25" in str(err.value)


def test_a_denied_case_cannot_carry_sources(tmp_path: Path) -> None:
    cases = raw_cases()
    cases[8] = {
        **cases[8],
        "expected_sources": [{"source_id": "synthetic://tenant-a/policy-05/v1", "grade": 1}],
    }
    with pytest.raises(DatasetError) as err:
        _load(tmp_path, cases)
    assert err.value.code == "invalid_label"


def test_duplicate_ids_unordered_ids_and_bad_json_are_rejected(tmp_path: Path) -> None:
    cases = raw_cases()
    with pytest.raises(DatasetError) as err:
        _load(tmp_path, [*cases, cases[0]])
    assert err.value.code == "duplicate_case_id"
    with pytest.raises(DatasetError) as err:
        _load(tmp_path, [cases[1], cases[0], *cases[2:]])
    assert err.value.code == "unordered_case_ids"
    path = tmp_path / "bad.jsonl"
    path.write_text('{"case_id": "w08-c01", "case_id": "w08-c02"}\n', encoding="utf-8")
    with pytest.raises(DatasetError) as err:
        load_dataset(path)
    assert err.value.code == "malformed_line"
    path.write_text("\n", encoding="utf-8")
    with pytest.raises(DatasetError) as err:
        load_dataset(path)
    assert err.value.code == "malformed_line"
    with pytest.raises(DatasetError) as err:
        load_dataset(tmp_path / "missing.jsonl")
    assert err.value.code == "file_unreadable"


# --- labels against the corpus --------------------------------------------------------------


def test_fewer_than_thirty_cases_fail_validation() -> None:
    with pytest.raises(DatasetError) as err:
        _validate(raw_cases()[:29])
    assert err.value.code == "too_few_cases"


def test_a_missing_family_fails_validation() -> None:
    cases = raw_cases()
    cases = [c for c in cases if c["family"] != "version_conflict"] + [cases[1]] * 0
    with pytest.raises(DatasetError) as err:
        validate_dataset(
            [case_from(c) for c in cases], build_eval_corpus(), SIMULATED_PRINCIPALS, min_cases=1
        )
    assert err.value.code == "missing_family"


@pytest.mark.parametrize(
    ("index", "change", "code"),
    [
        (24, {"server_fixture_id": "auditor-x"}, "unknown_principal"),
        (
            24,
            {"expected_sources": [{"source_id": "synthetic://tenant-a/policy-99/v1", "grade": 2}]},
            "dangling_source",
        ),
        (
            24,
            {
                "expected_sources": [
                    {"source_id": "synthetic://tenant-a/policy-01/v1", "grade": 2}
                ],
                "expected_facts": [],
            },
            "dangling_source",
        ),
        (
            24,
            {
                "expected_sources": [
                    {"source_id": "synthetic://tenant-a/policy-04/v1", "grade": 2}
                ],
                "expected_facts": [],
            },
            "inaccessible_source",
        ),
        (
            24,
            {
                "expected_sources": [
                    {"source_id": "synthetic://tenant-b/policy-03/v1", "grade": 2}
                ],
                "expected_facts": [],
            },
            "inaccessible_source",
        ),
        (24, {"expected_facts": ["7"]}, "fact_not_in_source"),
        (24, {"forbidden_facts": ["6"], "expected_facts": []}, "stale_fact_in_source"),
        (8, {"rationale": "The answer is in synthetic://tenant-a/policy-04/v1."}, "label_leak"),
        (8, {"rationale": "See tenant-a/policy-04/v1/structural-400/0001."}, "label_leak"),
        (18, {"rationale": "Only tenant-b/policy-03 defines it."}, "label_leak"),
        (24, {"reused_from": "w07-c01"}, "reuse_mismatch"),
        (25, {"group_id": "g-other"}, "group_mismatch"),
    ],
)
def test_labels_are_checked_against_the_corpus_and_scope(
    index: int, change: dict[str, object], code: str
) -> None:
    cases = raw_cases()
    cases[index] = {**cases[index], **change}
    with pytest.raises(DatasetError) as err:
        _validate(cases)
    assert err.value.code == code
    assert "policy-04" not in str(err.value) and "tenant-b/policy-03" not in str(err.value)


def test_no_label_names_a_document_outside_its_principal_scope(dataset: FrozenDataset) -> None:
    for case in dataset.cases:
        hidden = hidden_documents(dataset.index, case.server_fixture_id)
        text = json.dumps(case.model_dump(mode="json"))
        assert not mentioned_documents(text) & hidden, case.case_id


def test_mentioned_documents_finds_every_identifier_form() -> None:
    text = "a synthetic://tenant-a/policy-04/v1 b tenant-b/policy-05 c tenant-a/policy-01/v2/x/0001"
    assert mentioned_documents(text) == {
        "tenant-a/policy-04",
        "tenant-b/policy-05",
        "tenant-a/policy-01",
    }


def test_every_week07_case_is_reused_and_matches_its_original(dataset: FrozenDataset) -> None:
    reused = sorted(c.reused_from for c in dataset.cases if c.reused_from)
    assert reused == [f"w07-c{n:02d}" for n in range(1, 21)]


# --- the split -----------------------------------------------------------------------------


def test_the_split_is_seventy_thirty_and_deterministic(dataset: FrozenDataset) -> None:
    assert holdout_target(30) == 9
    splits = assign_splits(dataset.cases)
    assert sum(1 for s in splits.values() if s == "holdout") == 9
    assert splits == assign_splits(tuple(reversed(dataset.cases)))
    assert all(splits[c.case_id] == c.split for c in dataset.cases)


def test_groups_never_cross_the_split(dataset: FrozenDataset) -> None:
    groups: dict[str, set[str]] = {}
    for case in dataset.cases:
        groups.setdefault(case.group_id, set()).add(case.split)
    assert all(len(splits) == 1 for splits in groups.values())
    queries: dict[str, set[str]] = {}
    for case in dataset.cases:
        queries.setdefault(case.query.casefold(), set()).add(case.split)
    assert all(len(splits) == 1 for splits in queries.values())


def test_moving_one_paraphrase_across_the_split_is_leakage() -> None:
    cases = raw_cases()
    assert cases[4]["group_id"] == "g-dispute-escalation" and cases[4]["split"] == "holdout"
    cases[4] = {**cases[4], "split": "development"}
    with pytest.raises(DatasetError) as err:
        _validate(cases)
    assert err.value.code == "split_leakage"


def test_a_persisted_split_that_differs_from_the_algorithm_is_rejected() -> None:
    cases = raw_cases()
    for i, case in enumerate(cases):
        if case["group_id"] == "g-cafe":
            cases[i] = {**case, "split": "holdout"}
    with pytest.raises(DatasetError) as err:
        _validate(cases)
    assert err.value.code == "split_mismatch"


# --- the freeze ----------------------------------------------------------------------------


def test_the_manifest_pins_the_digests(dataset: FrozenDataset) -> None:
    manifest = load_dataset_manifest()
    assert manifest.dataset_sha256 == dataset_sha256() == FROZEN_DATASET_SHA256
    assert (
        manifest.holdout_sha256 == split_digest(dataset.cases, "holdout") == FROZEN_HOLDOUT_SHA256
    )
    assert manifest.holdout_case_ids == FROZEN_HOLDOUT_IDS
    assert manifest.corpus_fingerprint == corpus_fingerprint(build_eval_corpus())
    assert manifest.freeze.labels_written_before_first_run is True
    assert manifest.freeze.frozen_before == "any baseline or candidate run"


def test_the_committed_manifest_equals_a_rebuild(dataset: FrozenDataset) -> None:
    rebuilt = build_manifest(
        dataset.cases, dataset_sha256(), corpus_fingerprint(dataset.index), date(2026, 12, 28)
    )
    assert rebuilt == load_dataset_manifest()
    text = json.dumps(rebuilt.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n"
    assert text == (RAG_DIR / "eval_v1_manifest.json").read_text(encoding="utf-8")


def test_the_manifest_names_no_source_at_all() -> None:
    text = (RAG_DIR / "eval_v1_manifest.json").read_text(encoding="utf-8")
    assert "synthetic://" not in text and not mentioned_documents(text)


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({"uncertainty": "high"}, "holdout_digest_mismatch"),
        ({"rationale": "edited after tuning"}, "holdout_digest_mismatch"),
        (
            {"expected_outcome": "abstain", "expected_facts": [], "forbidden_facts": []},
            "holdout_digest_mismatch",
        ),
        ({"split": "development"}, "holdout_membership_changed"),
    ],
)
def test_holdout_tampering_is_refused(
    dataset: FrozenDataset, change: dict[str, object], code: str
) -> None:
    target = next(c for c in dataset.cases if c.case_id == "w08-c25")
    edited = case_from({**target.model_dump(mode="json"), **change})
    cases = tuple(edited if c.case_id == target.case_id else c for c in dataset.cases)
    with pytest.raises(DatasetError) as err:
        verify_frozen(
            cases,
            dataset.manifest,
            dataset_digest=dataset.dataset_sha256,
            fingerprint=dataset.corpus_fingerprint,
        )
    assert err.value.code == code


def test_a_development_edit_changes_the_dataset_digest(tmp_path: Path) -> None:
    cases = raw_cases()
    cases[0] = {**cases[0], "uncertainty": "high"}
    path = write_cases(tmp_path / "eval_v1.jsonl", cases)
    with pytest.raises(DatasetError) as err:
        load_frozen_dataset(SIMULATED_PRINCIPALS, dataset_path=path)
    assert err.value.code == "dataset_digest_mismatch"


def test_a_changed_corpus_is_refused(dataset: FrozenDataset) -> None:
    with pytest.raises(DatasetError) as err:
        verify_frozen(
            dataset.cases,
            dataset.manifest,
            dataset_digest=dataset.dataset_sha256,
            fingerprint="0" * 64,
        )
    assert err.value.code == "corpus_mismatch"


def test_a_frozen_dataset_copy_with_edited_cases_cannot_run(dataset: FrozenDataset) -> None:
    edited = [
        c.model_copy(update={"uncertainty": "high"}) if c.split == "holdout" else c
        for c in dataset.cases
    ]
    copy = dataset_copy(dataset, edited)
    with pytest.raises(DatasetError):
        verify_frozen(
            copy.cases,
            copy.manifest,
            dataset_digest=copy.dataset_sha256,
            fingerprint=copy.corpus_fingerprint,
        )


# --- the human review ----------------------------------------------------------------------


def test_at_least_five_cases_are_human_reviewed(dataset: FrozenDataset) -> None:
    review = load_human_review(dataset.cases)
    assert len(review.items) >= 5
    assert review.judge == "NOT_RUN"
    assert review.independence.startswith("labels written from canonical text")
    assert any(i.agreement_with_dataset_label == "disagree" for i in review.items)
    assert all(i.uncertainty in ("low", "medium", "high") for i in review.items)
    assert "not an independent second annotation" in review.reviewer_note


def test_the_human_review_rejects_unknown_cases(dataset: FrozenDataset, tmp_path: Path) -> None:
    data = json.loads((RAG_DIR / "eval_human_review_v1.json").read_text(encoding="utf-8"))
    data["items"][0]["case_id"] = "w08-c99"
    path = tmp_path / "review.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(DatasetError) as err:
        load_human_review(dataset.cases, path)
    assert err.value.code == "human_review_invalid"
    data["items"] = data["items"][:4]
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(DatasetError):
        load_human_review(dataset.cases, path)
