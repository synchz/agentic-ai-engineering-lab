"""Week 08 D01: the versioned evaluation dataset, its deterministic split and frozen holdout.

`fixtures/rag/eval_v1.jsonl` holds one `EvaluationCase` per line. The labels (expected
sources with graded relevance, expected outcome, expected access and exact facts) were
written from the canonical Week 05 chunk text and access labels, before any baseline or
candidate run. They were never copied from retrieval output.

**The evaluation corpus** (`eval-corpus-v1`) is the committed Week 05 manifest plus one
trusted Week 05 update: `tenant-a/policy-01` moves to version 2 (`variants.json`). Version 1
becomes stale and is never visible. That gives the dataset real version-conflict cases (the
stale version says 60 days, the current one says 75) without a new document.

**Strict loading.** One JSON object per line, duplicate keys and unknown fields rejected,
case IDs unique and in ascending order, labels internally consistent. `validate_dataset`
then checks every label against the corpus and the server-owned principal directory:

- every principal fixture key exists in the directory (a case can never define a scope);
- every expected source is a current source of the corpus AND visible to that principal
  now (a dangling or inaccessible label fails; it is never dropped);
- every expected exact fact occurs in the canonical text of an expected source, and no
  forbidden (stale) fact does;
- no string field of a case names a document, source or chunk outside its principal's
  scope, so an unauthorized case cannot disclose the denied evidence in a report;
- a case reused from Week 07 has the same query and principal as its original;
- cases with the same normalized query share one leakage group.

**Split** (`stratified-group-exhaustive-v1`). Cases are grouped (`group_id`: the same
question in other words, or the same query under another principal). Whole groups go to
one split. Over every subset of groups, the holdout is the one that (1) holds exactly
round(30% x N) cases, (2) leaves every scenario family in both splits, and (3) minimizes the
sum over families of |10 x holdout_f - 3 x n_f|; ties go to the subset whose sorted
SHA-256 group keys are lexicographically smallest. The search is exhaustive, so it needs no
seed and gives the same answer everywhere. The persisted split must equal it.

**Freeze.** `eval_v1_manifest.json` records the dataset SHA-256, the holdout membership and
a holdout digest (SHA-256 of the canonical JSON of the holdout cases, labels included), the
corpus fingerprint and the freeze metadata. `load_frozen_dataset` refuses to run when any of
them differs. An intentional change is a new dataset version, never a quiet edit.
"""

from __future__ import annotations

import functools
import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from fractions import Fraction
from pathlib import Path
from typing import Annotated, Final, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    model_validator,
)

from agentic_ai_lab.models.strict_json import (
    FixtureError,
    StrictJsonError,
    describe_validation_error,
    load_json_model,
    loads_strict,
)
from agentic_ai_lab.rag.access import AccessScope, visible_chunks
from agentic_ai_lab.rag.documents import load_manifest
from agentic_ai_lab.rag.embeddings import MAX_QUERY_CHARS, REPO_ROOT, normalize_query
from agentic_ai_lab.rag.hybrid_experiment import load_hybrid_cases
from agentic_ai_lab.rag.ingestion import DocumentIndex
from agentic_ai_lab.rag.lexical import tokenize
from agentic_ai_lab.rag.retrieval import DEFAULT_POLICY_DIR, SyncError, load_policy_index
from agentic_ai_lab.rag.retrieval_experiment import SourceUri

_STRICT = ConfigDict(strict=True, extra="forbid", frozen=True)

RAG_FIXTURES: Final = REPO_ROOT / "fixtures" / "rag"
DEFAULT_DATASET_PATH: Final = RAG_FIXTURES / "eval_v1.jsonl"
DEFAULT_MANIFEST_PATH: Final = RAG_FIXTURES / "eval_v1_manifest.json"
DEFAULT_HUMAN_REVIEW_PATH: Final = RAG_FIXTURES / "eval_human_review_v1.json"

DATASET_VERSION: Final = "eval-v1"
MANIFEST_VERSION: Final = "eval-manifest-v1"
ANNOTATION_RUBRIC_VERSION: Final = "eval-annotation-v1"
HUMAN_RUBRIC_VERSION: Final = "eval-human-rubric-v1"
CORPUS_ID: Final = "eval-corpus-v1"
SPLIT_ALGORITHM: Final = "stratified-group-exhaustive-v1"
HOLDOUT_SHARE: Final = Fraction(3, 10)
MIN_CASES: Final = 30
MAX_SPLIT_GROUPS: Final = 22
"""The exhaustive split search visits at most 2**22 subsets; larger datasets need a new
split algorithm version."""
CORPUS_UPDATE_PATH: Final = "variants/tenant-a-policy-01-v2.md"

Family = Literal[
    "direct", "paraphrase", "multi_document", "version_conflict", "unanswerable", "unauthorized"
]
FAMILIES: Final[tuple[Family, ...]] = (
    "direct",
    "paraphrase",
    "multi_document",
    "version_conflict",
    "unanswerable",
    "unauthorized",
)
Split = Literal["development", "holdout"]
SPLITS: Final[tuple[Split, ...]] = ("development", "holdout")
ExpectedAccess = Literal["permitted", "partial", "denied"]
Uncertainty = Literal["low", "medium", "high"]

DatasetErrorCode = Literal[
    "file_unreadable",
    "malformed_line",
    "invalid_label",
    "duplicate_case_id",
    "unordered_case_ids",
    "too_few_cases",
    "missing_family",
    "unknown_principal",
    "dangling_source",
    "inaccessible_source",
    "fact_not_in_source",
    "stale_fact_in_source",
    "label_leak",
    "reuse_mismatch",
    "group_mismatch",
    "split_leakage",
    "split_mismatch",
    "manifest_invalid",
    "dataset_digest_mismatch",
    "holdout_digest_mismatch",
    "holdout_membership_changed",
    "corpus_mismatch",
    "version_mismatch",
    "invalid_split",
    "human_review_invalid",
]

# Identifiers of documents, sources and chunks, as they appear in free text.
_IDENTIFIER = re.compile(
    r"(?:synthetic://)?(?P<tenant>tenant-[a-z0-9-]+?)/(?P<document>policy-[0-9]{2})(?:/v[0-9]+)?"
)


class DatasetError(FixtureError):
    """The dataset, its manifest or a requested split is invalid. `code` is stable; the
    message names a case ID or a field, never an out-of-scope identifier or chunk text."""

    def __init__(self, code: DatasetErrorCode, message: str) -> None:
        super().__init__(message)
        self.code: DatasetErrorCode = code


# --- the case contract ---------------------------------------------------------------------

_Token = Annotated[str, StringConstraints(min_length=1, max_length=40, pattern=r"^\S+$")]


class ExpectedSource(BaseModel):
    """One relevant source and its graded relevance: 2 states the answer, 1 supports it.
    A source that is not listed has relevance 0."""

    model_config = _STRICT

    source_id: SourceUri
    grade: Annotated[int, Field(ge=1, le=2)]


class EvaluationCase(BaseModel):
    """One labeled question. The principal fixture key is resolved by the server-owned
    directory; the case itself carries no tenant, access label or permission."""

    model_config = _STRICT

    case_id: Annotated[str, StringConstraints(pattern=r"^w08-c[0-9]{2}$")]
    dataset_version: Literal["eval-v1"]
    split: Split
    group_id: Annotated[str, StringConstraints(pattern=r"^g-[a-z0-9-]{1,40}$")]
    reused_from: Annotated[str, StringConstraints(pattern=r"^w07-c[0-9]{2}$")] | None
    query: Annotated[str, StringConstraints(min_length=1, max_length=MAX_QUERY_CHARS)]
    server_fixture_id: Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9-]{0,63}$")]
    family: Family
    scenario: Annotated[str, StringConstraints(pattern=r"^[a-z][a-z_]{1,40}$")]
    expected_access: ExpectedAccess
    expected_outcome: Literal["answer", "abstain"]
    expected_sources: Annotated[tuple[ExpectedSource, ...], Field(max_length=5)]
    expected_facts: Annotated[tuple[_Token, ...], Field(max_length=5)]
    forbidden_facts: Annotated[tuple[_Token, ...], Field(max_length=5)]
    rationale: Annotated[str, StringConstraints(min_length=1, max_length=500)]
    uncertainty: Uncertainty
    source_verification: Literal["canonical_chunk_text_and_access_label"]

    @model_validator(mode="after")
    def _consistent(self) -> EvaluationCase:
        ids = [source.source_id for source in self.expected_sources]
        if len(set(ids)) != len(ids):
            raise ValueError("expected sources must not repeat")
        if not ids and self.expected_outcome != "abstain":
            raise ValueError("a case without an expected source must expect abstention")
        if self.expected_access == "denied" and (ids or self.expected_outcome != "abstain"):
            raise ValueError("a denied case has no exposed evidence and expects abstention")
        if self.expected_access == "partial" and not ids:
            raise ValueError("a partial-access case names its accessible sources")
        if self.family == "unauthorized" and self.expected_access == "permitted":
            raise ValueError("an unauthorized case expects denied or partial access")
        if self.family == "unanswerable" and (ids or self.expected_access != "permitted"):
            raise ValueError("an unanswerable case has no source and permitted access")
        if (self.expected_facts or self.forbidden_facts) and self.expected_outcome != "answer":
            raise ValueError("exact facts are declared only for cases that expect an answer")
        for fact in (*self.expected_facts, *self.forbidden_facts):
            if tokenize(fact) != (fact,):
                raise ValueError("each exact fact must be exactly one lexical token")
        if set(self.expected_facts) & set(self.forbidden_facts):
            raise ValueError("a fact cannot be both expected and forbidden")
        return self

    @property
    def expected_source_ids(self) -> tuple[str, ...]:
        return tuple(source.source_id for source in self.expected_sources)

    @property
    def grades(self) -> dict[str, int]:
        return {source.source_id: source.grade for source in self.expected_sources}

    @property
    def expected_empty(self) -> bool:
        return not self.expected_sources

    def canonical_json(self) -> str:
        """Sorted-key compact JSON, the unit of every dataset digest."""
        return json.dumps(
            self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )


# --- loading -------------------------------------------------------------------------------


def dataset_sha256(path: Path = DEFAULT_DATASET_PATH) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as err:
        raise DatasetError("file_unreadable", f"{path.name}: {type(err).__name__}") from None


def load_dataset(path: Path = DEFAULT_DATASET_PATH) -> tuple[EvaluationCase, ...]:
    """Read the JSONL strictly. Raises `DatasetError`; nothing partial is returned."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as err:
        raise DatasetError("file_unreadable", f"{path.name}: {type(err).__name__}") from None
    cases: list[EvaluationCase] = []
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            raise DatasetError("malformed_line", f"{path.name}:{number}: blank line")
        reason: str | None = None
        case: EvaluationCase | None = None
        try:
            loads_strict(line)
            case = EvaluationCase.model_validate_json(line)
        except StrictJsonError as err:
            reason = f"malformed_line|{err.reason.replace('_', ' ')}"
        except ValidationError as err:
            reason = f"invalid_label|{describe_validation_error(err)}"
        if case is None:
            code, _, detail = (reason or "malformed_line|invalid").partition("|")
            raise DatasetError(code, f"{path.name}:{number}: {detail}")
        cases.append(case)
    ids = [case.case_id for case in cases]
    if len(set(ids)) != len(ids):
        raise DatasetError("duplicate_case_id", f"{path.name}: case IDs must be unique")
    if ids != sorted(ids):
        raise DatasetError("unordered_case_ids", f"{path.name}: case IDs must be in order")
    return tuple(cases)


# --- the evaluation corpus -------------------------------------------------------------------


def build_eval_corpus(policy_dir: Path = DEFAULT_POLICY_DIR) -> DocumentIndex:
    """Trusted: the committed manifest, then the Week 05 trusted update of
    `tenant-a/policy-01` to version 2. Raises `SyncError` or an `IngestionError`."""
    index = load_policy_index(policy_dir)
    variants = load_manifest(policy_dir / "variants.json")
    update = next((e for e in variants.documents if e.path == CORPUS_UPDATE_PATH), None)
    if update is None:
        raise SyncError("the evaluation corpus update is missing from variants.json")
    outcome = index.ingest_file(update, policy_dir)
    if outcome.action != "updated" or index.check_invariants():
        raise SyncError("the evaluation corpus update did not apply cleanly")
    return index


def corpus_fingerprint(index: DocumentIndex) -> str:
    """The Week 05 snapshot fingerprint. A trusted evaluation-run attribute: it covers the
    whole corpus, so it is never written into a principal-scoped record."""
    return index.snapshot().fingerprint()


def _scope_identifiers(index: DocumentIndex, scope: AccessScope) -> set[str]:
    """Document keys the scope may see now, for example `tenant-a/policy-01`."""
    return {chunk.document_key for chunk in visible_chunks(index, scope)}


def mentioned_documents(text: str) -> set[str]:
    """Document keys named in free text (as a key, a source URI or a chunk ID)."""
    return {f"{m['tenant']}/{m['document']}" for m in _IDENTIFIER.finditer(text)}


def validate_dataset(
    cases: Sequence[EvaluationCase],
    index: DocumentIndex,
    principals: Mapping[str, AccessScope],
    *,
    min_cases: int = MIN_CASES,
) -> None:
    """Every rule of the module docstring. Raises `DatasetError` at the first problem."""
    if len(cases) < min_cases:
        raise DatasetError("too_few_cases", f"the dataset needs at least {min_cases} cases")
    families = {case.family for case in cases}
    for family in FAMILIES:
        if family not in families:
            raise DatasetError("missing_family", f"no case of family {family}")
    current_sources = {
        record.document.source_uri for record in index.records() if record.status == "active"
    }
    week07 = {case.case_id: case for case in load_hybrid_cases()}
    groups_by_query: dict[tuple[str, ...], str] = {}
    for case in cases:
        scope = principals.get(case.server_fixture_id)
        if scope is None or scope.principal_id != case.server_fixture_id:
            raise DatasetError("unknown_principal", f"{case.case_id}: unknown principal key")
        visible = visible_chunks(index, scope)
        visible_sources = {chunk.locator.source_uri for chunk in visible}
        texts: dict[str, list[str]] = {}
        for chunk in visible:
            texts.setdefault(chunk.locator.source_uri, []).append(chunk.text)
        for source_id in case.expected_source_ids:
            if source_id not in current_sources:
                raise DatasetError("dangling_source", f"{case.case_id}: unknown expected source")
            if source_id not in visible_sources:
                raise DatasetError(
                    "inaccessible_source", f"{case.case_id}: an expected source is not accessible"
                )
        tokens = {
            token
            for source_id in case.expected_source_ids
            for text in texts[source_id]
            for token in tokenize(text)
        }
        for fact in case.expected_facts:
            if fact not in tokens:
                raise DatasetError("fact_not_in_source", f"{case.case_id}: fact not in a source")
        for fact in case.forbidden_facts:
            if fact in tokens:
                raise DatasetError("stale_fact_in_source", f"{case.case_id}: forbidden fact found")
        allowed = _scope_identifiers(index, scope)
        for field in (case.query, case.rationale, *case.expected_source_ids):
            if mentioned_documents(field) - allowed:
                raise DatasetError("label_leak", f"{case.case_id}: names an out-of-scope document")
        if case.reused_from is not None:
            original = week07.get(case.reused_from)
            if (
                original is None
                or original.query != case.query
                or original.server_fixture_id != case.server_fixture_id
            ):
                raise DatasetError("reuse_mismatch", f"{case.case_id}: differs from its original")
        key = tuple(normalize_query(case.query).split())
        if groups_by_query.setdefault(key, case.group_id) != case.group_id:
            raise DatasetError("group_mismatch", f"{case.case_id}: same query, another group")
    _check_split(cases)


# --- the split -----------------------------------------------------------------------------


def _group_key(group_id: str) -> str:
    return hashlib.sha256(f"{DATASET_VERSION}:{group_id}".encode()).hexdigest()


def holdout_target(case_count: int) -> int:
    """round(30% x N), halves rounded up: 9 for 30 cases."""
    share = HOLDOUT_SHARE * case_count
    return int(share + Fraction(1, 2))


def assign_splits(cases: Sequence[EvaluationCase]) -> dict[str, Split]:
    """The deterministic split of the module docstring, as case ID -> split."""
    signature = tuple((case.case_id, case.group_id, case.family) for case in cases)
    holdout = _holdout_for(signature)
    return {
        case.case_id: ("holdout" if case.case_id in holdout else "development") for case in cases
    }


@functools.lru_cache(maxsize=32)
def _holdout_for(signature: tuple[tuple[str, str, str], ...]) -> frozenset[str]:
    groups: dict[str, list[tuple[str, str]]] = {}
    for case_id, group_id, family in signature:
        groups.setdefault(group_id, []).append((case_id, family))
    if len(groups) > MAX_SPLIT_GROUPS:
        raise DatasetError("split_mismatch", f"at most {MAX_SPLIT_GROUPS} groups can be split")
    totals = [sum(1 for _, _, f in signature if f == family) for family in FAMILIES]
    names = sorted(groups, key=_group_key)
    vectors = [
        tuple(sum(1 for _, f in groups[name] if f == family) for family in FAMILIES)
        for name in names
    ]
    sizes = [len(groups[name]) for name in names]
    target = holdout_target(len(signature))
    best: list[tuple[int, tuple[str, ...]]] = []
    best_subset: list[tuple[str, ...]] = []

    def visit(position: int, chosen: list[int], counts: list[int], total: int) -> None:
        if total == target:
            if any(not 0 < counts[i] < totals[i] for i in range(len(FAMILIES)) if totals[i] > 1):
                return
            deviation = sum(abs(10 * counts[i] - 3 * totals[i]) for i in range(len(FAMILIES)))
            key = (deviation, tuple(sorted(_group_key(names[i]) for i in chosen)))
            if not best or key < best[0]:
                best[:] = [key]
                best_subset[:] = [tuple(names[i] for i in chosen)]
            return
        if position == len(names):
            return
        if total + sizes[position] <= target:
            chosen.append(position)
            visit(
                position + 1,
                chosen,
                [c + v for c, v in zip(counts, vectors[position], strict=True)],
                total + sizes[position],
            )
            chosen.pop()
        visit(position + 1, chosen, counts, total)

    visit(0, [], [0] * len(FAMILIES), 0)
    if not best_subset:
        raise DatasetError("split_mismatch", "no group split meets the holdout rules")
    return frozenset(case_id for name in best_subset[0] for case_id, _ in groups[name])


def _check_split(cases: Sequence[EvaluationCase]) -> None:
    by_group: dict[str, set[str]] = {}
    for case in cases:
        by_group.setdefault(case.group_id, set()).add(case.split)
    for group, splits in sorted(by_group.items()):
        if len(splits) != 1:
            raise DatasetError("split_leakage", f"group {group} crosses the split")
    expected = assign_splits(cases)
    if any(case.split != expected[case.case_id] for case in cases):
        raise DatasetError("split_mismatch", "the persisted split differs from the algorithm")


def split_cases(cases: Iterable[EvaluationCase], split: Split) -> tuple[EvaluationCase, ...]:
    if split not in SPLITS:
        raise DatasetError("invalid_split", "split must be development or holdout")
    return tuple(case for case in cases if case.split == split)


def split_digest(cases: Iterable[EvaluationCase], split: Split) -> str:
    """SHA-256 of the canonical JSON lines of one split, in case ID order (labels included)."""
    members = sorted(split_cases(cases, split), key=lambda case: case.case_id)
    payload = "\n".join(case.canonical_json() for case in members)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# --- the frozen manifest -------------------------------------------------------------------


class SplitCount(BaseModel):
    model_config = _STRICT

    development: Annotated[int, Field(ge=0)]
    holdout: Annotated[int, Field(ge=0)]


class FreezeRecord(BaseModel):
    model_config = _STRICT

    status: Literal["frozen"]
    frozen_on: date
    frozen_before: Literal["any baseline or candidate run"]
    labels_written_before_first_run: Literal[True]
    revision_rule: Literal[
        "a changed case, label, split or corpus is a new dataset version with renewed review"
    ]


class DatasetManifest(BaseModel):
    """`fixtures/rag/eval_v1_manifest.json`. Holds no out-of-scope evidence: only IDs of
    cases, counts and digests."""

    model_config = _STRICT

    manifest_version: Literal["eval-manifest-v1"]
    dataset_version: Literal["eval-v1"]
    dataset_file: Literal["fixtures/rag/eval_v1.jsonl"]
    dataset_sha256: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
    case_count: Annotated[int, Field(ge=1)]
    split_algorithm: Literal["stratified-group-exhaustive-v1"]
    holdout_share: Literal["3/10"]
    split_counts: SplitCount
    family_counts: tuple[tuple[Family, SplitCount], ...]
    group_count: Annotated[int, Field(ge=1)]
    holdout_case_ids: tuple[str, ...]
    holdout_sha256: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
    development_sha256: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
    annotation_rubric_version: Literal["eval-annotation-v1"]
    corpus_id: Literal["eval-corpus-v1"]
    corpus_fingerprint: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
    freeze: FreezeRecord


def build_manifest(
    cases: Sequence[EvaluationCase], dataset_digest: str, fingerprint: str, frozen_on: date
) -> DatasetManifest:
    """The manifest the committed one must equal. Used to create a NEW dataset version."""
    family_counts = tuple(
        (
            family,
            SplitCount(
                development=sum(
                    1 for c in cases if c.family == family and c.split == "development"
                ),
                holdout=sum(1 for c in cases if c.family == family and c.split == "holdout"),
            ),
        )
        for family in FAMILIES
    )
    return DatasetManifest(
        manifest_version=MANIFEST_VERSION,
        dataset_version=DATASET_VERSION,
        dataset_file="fixtures/rag/eval_v1.jsonl",
        dataset_sha256=dataset_digest,
        case_count=len(cases),
        split_algorithm=SPLIT_ALGORITHM,
        holdout_share="3/10",
        split_counts=SplitCount(
            development=len(split_cases(cases, "development")),
            holdout=len(split_cases(cases, "holdout")),
        ),
        family_counts=family_counts,
        group_count=len({case.group_id for case in cases}),
        holdout_case_ids=tuple(case.case_id for case in split_cases(cases, "holdout")),
        holdout_sha256=split_digest(cases, "holdout"),
        development_sha256=split_digest(cases, "development"),
        annotation_rubric_version=ANNOTATION_RUBRIC_VERSION,
        corpus_id=CORPUS_ID,
        corpus_fingerprint=fingerprint,
        freeze=FreezeRecord(
            status="frozen",
            frozen_on=frozen_on,
            frozen_before="any baseline or candidate run",
            labels_written_before_first_run=True,
            revision_rule=(
                "a changed case, label, split or corpus is a new dataset version with renewed"
                " review"
            ),
        ),
    )


def load_dataset_manifest(path: Path = DEFAULT_MANIFEST_PATH) -> DatasetManifest:
    try:
        return load_json_model(path, DatasetManifest)
    except FixtureError as err:
        raise DatasetError("manifest_invalid", str(err)) from None


def verify_frozen(
    cases: Sequence[EvaluationCase],
    manifest: DatasetManifest,
    *,
    dataset_digest: str,
    fingerprint: str,
) -> None:
    """Refuse any run whose dataset, holdout or corpus differs from the frozen manifest."""
    if manifest.dataset_version != DATASET_VERSION or any(
        case.dataset_version != manifest.dataset_version for case in cases
    ):
        raise DatasetError("version_mismatch", "the dataset version differs from the manifest")
    holdout_ids = tuple(case.case_id for case in split_cases(cases, "holdout"))
    if holdout_ids != manifest.holdout_case_ids:
        raise DatasetError("holdout_membership_changed", "the holdout membership changed")
    if split_digest(cases, "holdout") != manifest.holdout_sha256:
        raise DatasetError("holdout_digest_mismatch", "the frozen holdout digest changed")
    if dataset_digest != manifest.dataset_sha256 or len(cases) != manifest.case_count:
        raise DatasetError("dataset_digest_mismatch", "the dataset differs from the manifest")
    if fingerprint != manifest.corpus_fingerprint:
        raise DatasetError("corpus_mismatch", "the corpus differs from the frozen snapshot")


@dataclass(frozen=True, slots=True)
class FrozenDataset:
    """A validated dataset that matches its frozen manifest, with its corpus."""

    cases: tuple[EvaluationCase, ...]
    manifest: DatasetManifest
    dataset_sha256: str
    index: DocumentIndex

    @property
    def corpus_fingerprint(self) -> str:
        return corpus_fingerprint(self.index)

    def split(self, split: Split) -> tuple[EvaluationCase, ...]:
        return split_cases(self.cases, split)


def load_frozen_dataset(
    principals: Mapping[str, AccessScope],
    *,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    policy_dir: Path = DEFAULT_POLICY_DIR,
) -> FrozenDataset:
    """Load, validate against the corpus and verify against the frozen manifest."""
    cases = load_dataset(dataset_path)
    digest = dataset_sha256(dataset_path)
    manifest = load_dataset_manifest(manifest_path)
    index = build_eval_corpus(policy_dir)
    validate_dataset(cases, index, principals)
    verify_frozen(cases, manifest, dataset_digest=digest, fingerprint=corpus_fingerprint(index))
    return FrozenDataset(cases=cases, manifest=manifest, dataset_sha256=digest, index=index)


# --- the human review subset ---------------------------------------------------------------

ReviewRelevance = Literal["relevant", "partially_relevant", "not_relevant", "no_source_expected"]
ReviewAnswerability = Literal["answerable", "should_abstain"]
ReviewAgreement = Literal["agree", "disagree"]
ReviewSupport = Literal["supported", "unsupported", "not_applicable"]


class SampleAnswer(BaseModel):
    """A hand-written answer shown to the reviewer to grade support. It is NOT runner
    output, so the review stays independent of any baseline or candidate run."""

    model_config = _STRICT

    answer: Annotated[str, StringConstraints(min_length=1, max_length=400)]
    cited_chunk_id: Annotated[str, StringConstraints(min_length=1, max_length=200)]
    quote: Annotated[str, StringConstraints(min_length=1, max_length=300)]
    provenance_checks_would_pass: bool
    support_label: ReviewSupport


class HumanReviewItem(BaseModel):
    model_config = _STRICT

    case_id: Annotated[str, StringConstraints(pattern=r"^w08-c[0-9]{2}$")]
    reviewer: Literal["reviewer-1"]
    retrieval_relevance: ReviewRelevance
    answerability: ReviewAnswerability
    agreement_with_dataset_label: ReviewAgreement
    rationale: Annotated[str, StringConstraints(min_length=1, max_length=600)]
    uncertainty: Uncertainty
    disagreement_note: Annotated[str, StringConstraints(max_length=400)] | None
    sample_answer: SampleAnswer | None

    @model_validator(mode="after")
    def _consistent(self) -> HumanReviewItem:
        if (self.agreement_with_dataset_label == "disagree") != (
            self.disagreement_note is not None
        ):
            raise ValueError("a disagreement note is given exactly when the reviewer disagrees")
        return self


class HumanReviewFile(BaseModel):
    model_config = _STRICT

    review_version: Literal["eval-human-review-v1"]
    rubric_version: Literal["eval-human-rubric-v1"]
    dataset_version: Literal["eval-v1"]
    rubric: tuple[tuple[str, str], ...]
    reviewer_note: Annotated[str, StringConstraints(min_length=1, max_length=600)]
    independence: Literal["labels written from canonical text; no runner output was shown"]
    judge: Literal["NOT_RUN"]
    items: Annotated[tuple[HumanReviewItem, ...], Field(min_length=5, max_length=30)]


def load_human_review(
    cases: Sequence[EvaluationCase], path: Path = DEFAULT_HUMAN_REVIEW_PATH
) -> HumanReviewFile:
    """At least five reviewed cases of this dataset, each reviewed once."""
    try:
        review = load_json_model(path, HumanReviewFile)
    except FixtureError as err:
        raise DatasetError("human_review_invalid", str(err)) from None
    known = {case.case_id for case in cases}
    ids = [item.case_id for item in review.items]
    if len(set(ids)) != len(ids) or not set(ids) <= known:
        raise DatasetError("human_review_invalid", "reviewed case IDs must be unique and known")
    return review
