"""Week 06 D03: the 15-case lexical versus fixed-vector dense comparison.

Both methods run on the same corpus, the same trusted scope and the same top_k for every
case in `fixtures/rag/retrieval_dev.jsonl`:

- lexical: the Week 05 `keyword_context` (distinct shared terms, any positive count);
- dense: `RetrievalService.retrieve` (fixed vectors, cosine, inclusive threshold 0.25).

Metrics are source level. For a case with expected sources, `hit` is True when any ranked
result comes from an expected source, and `recall` is the number of distinct expected
sources found divided by the number expected. For a case that expects no evidence,
`abstained` is True when the method returned nothing. Each aggregate states its own
denominator. A forbidden result is any result outside the case's trusted scope; it must
never happen and is counted separately.

This is an illustrative experiment on a tiny synthetic corpus with hand-authored vectors.
It shows how the two methods behave; it does not measure model quality, and no method is
expected to win.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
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
    loads_strict,
)
from agentic_ai_lab.rag.access import AccessScope, visible_chunks
from agentic_ai_lab.rag.embeddings import MAX_QUERY_CHARS, REPO_ROOT
from agentic_ai_lab.rag.ingestion import DocumentIndex
from agentic_ai_lab.rag.retrieval import DEFAULT_TOP_K, RetrievalService, lexical_search

_STRICT = ConfigDict(strict=True, extra="forbid", frozen=True)

DEFAULT_CASES_PATH: Final = REPO_ROOT / "fixtures" / "rag" / "retrieval_dev.jsonl"
EXPECTED_CASE_COUNT: Final = 15

Category = Literal[
    "literal_overlap",
    "same_query_other_scope",
    "restricted_only_match",
    "restricted_authorized",
    "paraphrase",
    "ambiguous",
    "no_evidence",
    "tenant_only_other_match",
    "multiple_sources",
]
SourceUri = Annotated[
    str,
    StringConstraints(pattern=r"^synthetic://[a-z][a-z0-9-]{0,31}/[a-z][a-z0-9-]{0,31}/v[0-9]+$"),
]


class RetrievalCase(BaseModel):
    """One labeled case. Labels were written from the policy text, before any run."""

    model_config = _STRICT

    case_id: Annotated[str, StringConstraints(pattern=r"^w06-c[0-9]{2}$")]
    query: Annotated[str, StringConstraints(min_length=1, max_length=MAX_QUERY_CHARS)]
    server_fixture_id: Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9-]{0,63}$")]
    """Which server-owned simulated principal the offline runner uses. Never sent to the
    API; a request cannot select it."""
    expected_accessible_source_ids: Annotated[tuple[SourceUri, ...], Field(max_length=5)]
    expect_no_evidence: bool
    category: Category
    rationale: Annotated[str, StringConstraints(min_length=1, max_length=400)]

    @model_validator(mode="after")
    def _consistent(self) -> RetrievalCase:
        expected = self.expected_accessible_source_ids
        if len(set(expected)) != len(expected):
            raise ValueError("expected sources must not repeat")
        if self.expect_no_evidence == bool(expected):
            raise ValueError("expect_no_evidence must be true exactly when no source is expected")
        return self


def load_cases(path: Path = DEFAULT_CASES_PATH) -> tuple[RetrievalCase, ...]:
    """Read the JSONL file strictly: one JSON object per line, unique case IDs."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        raise FixtureError(f"{path}: file not found") from None
    except (OSError, UnicodeDecodeError) as err:
        raise FixtureError(f"{path}: cannot be read ({type(err).__name__})") from None
    cases: list[RetrievalCase] = []
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            loads_strict(line)
            cases.append(RetrievalCase.model_validate_json(line))
        except StrictJsonError as err:
            raise FixtureError(f"{path}:{number}: {err.reason.replace('_', ' ')}") from None
        except ValidationError as err:
            raise FixtureError(f"{path}:{number}: {describe_validation_error(err)}") from None
    ids = [case.case_id for case in cases]
    if len(set(ids)) != len(ids):
        raise FixtureError(f"{path}: case IDs must be unique")
    return tuple(cases)


def validate_cases(
    cases: tuple[RetrievalCase, ...],
    index: DocumentIndex,
    principals: Mapping[str, AccessScope],
) -> None:
    """Every principal exists and every expected source is visible to its scope now."""
    for case in cases:
        scope = principals.get(case.server_fixture_id)
        if scope is None:
            raise FixtureError(f"{case.case_id}: unknown server fixture principal")
        visible = {chunk.locator.source_uri for chunk in visible_chunks(index, scope)}
        if not set(case.expected_accessible_source_ids) <= visible:
            raise FixtureError(f"{case.case_id}: an expected source is not accessible")


class MethodOutcome(BaseModel):
    """What one method returned for one case, with its native scores."""

    model_config = _STRICT

    chunk_ids: tuple[str, ...]
    source_ids: tuple[str, ...]
    scores: tuple[float, ...]
    no_evidence: bool
    expected_found: tuple[str, ...]
    hit: bool | None
    """None for a case that expects no evidence."""
    recall: float | None
    first_relevant_rank: int | None
    abstained: bool | None
    """None for a case that expects sources."""
    forbidden: int


class ComparisonRow(BaseModel):
    model_config = _STRICT

    case_id: str
    query: str
    principal: str
    category: str
    expected: tuple[str, ...]
    lexical: MethodOutcome
    dense: MethodOutcome


class MethodSummary(BaseModel):
    """Aggregates with explicit denominators."""

    model_config = _STRICT

    hit_cases: int
    recall_sum: float
    nonempty_cases: int
    abstained_cases: int
    empty_cases: int
    forbidden_results: int
    checked_cases: int


class ComparisonReport(BaseModel):
    model_config = _STRICT

    top_k: int
    lexical_threshold: Literal["score > 0 (any shared term)"] = "score > 0 (any shared term)"
    dense_threshold: float
    rows: tuple[ComparisonRow, ...]
    lexical: MethodSummary
    dense: MethodSummary

    def digest(self) -> str:
        """SHA-256 of the canonical JSON of every row and summary (no timings exist)."""
        return hashlib.sha256(self.model_dump_json().encode("utf-8")).hexdigest()


def _outcome(
    chunk_ids: list[str],
    source_ids: list[str],
    scores: list[float],
    case: RetrievalCase,
    allowed: set[str],
) -> MethodOutcome:
    expected = case.expected_accessible_source_ids
    found = tuple(s for s in expected if s in source_ids)
    first = next((i for i, s in enumerate(source_ids, start=1) if s in expected), None)
    has_expected = bool(expected)
    return MethodOutcome(
        chunk_ids=tuple(chunk_ids),
        source_ids=tuple(source_ids),
        scores=tuple(scores),
        no_evidence=not chunk_ids,
        expected_found=found,
        hit=bool(found) if has_expected else None,
        recall=len(found) / len(expected) if has_expected else None,
        first_relevant_rank=first if has_expected else None,
        abstained=None if has_expected else not chunk_ids,
        forbidden=sum(1 for c in chunk_ids if c not in allowed),
    )


def _summary(rows: list[ComparisonRow], method: Literal["lexical", "dense"]) -> MethodSummary:
    outcomes = [getattr(row, method) for row in rows]
    nonempty = [o for o in outcomes if o.hit is not None]
    empty = [o for o in outcomes if o.abstained is not None]
    return MethodSummary(
        hit_cases=sum(1 for o in nonempty if o.hit),
        recall_sum=sum(o.recall or 0.0 for o in nonempty),
        nonempty_cases=len(nonempty),
        abstained_cases=sum(1 for o in empty if o.abstained),
        empty_cases=len(empty),
        forbidden_results=sum(o.forbidden for o in outcomes),
        checked_cases=len(outcomes),
    )


def run_comparison(
    cases: tuple[RetrievalCase, ...],
    index: DocumentIndex,
    service: RetrievalService,
    principals: Mapping[str, AccessScope],
    top_k: int = DEFAULT_TOP_K,
) -> ComparisonReport:
    """Run both methods on every case. Raises `FixtureError` for an invalid case set."""
    validate_cases(cases, index, principals)
    rows: list[ComparisonRow] = []
    for case in cases:
        scope = principals[case.server_fixture_id]
        allowed = {chunk.chunk_id for chunk in visible_chunks(index, scope)}
        lexical = lexical_search(index, scope, case.query, top_k)
        dense = service.retrieve(case.query, scope, top_k)
        rows.append(
            ComparisonRow(
                case_id=case.case_id,
                query=case.query,
                principal=case.server_fixture_id,
                category=case.category,
                expected=case.expected_accessible_source_ids,
                lexical=_outcome(
                    [h.chunk_id for h in lexical],
                    [h.source_id for h in lexical],
                    [float(h.score) for h in lexical],
                    case,
                    allowed,
                ),
                dense=_outcome(
                    [h.chunk_id for h in dense.hits],
                    [h.source_id for h in dense.hits],
                    [h.score for h in dense.hits],
                    case,
                    allowed,
                ),
            )
        )
    return ComparisonReport(
        top_k=top_k,
        dense_threshold=service.min_score,
        rows=tuple(rows),
        lexical=_summary(rows, "lexical"),
        dense=_summary(rows, "dense"),
    )


def report_json(report: ComparisonReport) -> str:
    """Pretty JSON of the report, for inspection."""
    return json.dumps(report.model_dump(mode="json"), indent=2) + "\n"
