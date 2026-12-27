"""Week 08 D03: deterministic answer checks, separate from retrieval, and a failure taxonomy.

Six things are kept apart and never merged into one score:

(a) retrieval relevance (`retrieval_metrics.py`), (b) answer relevance to the question,
(c) deterministic correctness against declared exact facts, (d) faithfulness / support,
(e) citation provenance and coverage, and (f) abstention correctness.

This module checks only what code can check deterministically:

- **Citation provenance** (e). Every citation of an answer that left the pipeline is checked
  AGAIN against the exact evidence pack of the same case and the current index for the same
  trusted scope: the chunk is in the pack, still visible, with the same content hash, the
  same source, and the quote occurs in the excerpt and the canonical chunk. The Week 07
  validator `validate_reply` is run again on the same reply. A failure here means an invalid
  citation crossed the boundary (a hard gate failure), not just a rejected reply.
- **Abstention** (f). An expected-abstain case must abstain; any answer there is a false
  answer. An expected-answer case that abstains is an unnecessary abstention.
- **Exact facts** (c). Declared tokens (amounts, day counts) must be tokens of the answer,
  and declared stale tokens must not be. Only declared facts are checked.
- **Expected-source citation**: an answer counts as correct only when it cites at least one
  expected source and passes the exact-fact check.

**What is NOT checked: semantic entailment** (b and d). A wrong claim without a digit that
cites a real retrieved chunk with an exact quote passes every check above (Week 07 showed
this; `tests/week08/test_answer_metrics.py` keeps a regression test). Answers whose case
declares no exact fact are counted as `provenance_only_answers`: their correctness rests on
provenance and the expected source alone. Citation validity is never called faithfulness.

**Denominators.** Citation validity counts REPLIES, not citations: the Week 07 validator
rejects a whole reply at its first invalid citation and keeps no reply text, so the number
of individual citations in a rejected reply is not available. See `AnswerAggregate`.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict

from agentic_ai_lab.evaluation.dataset import EvaluationCase
from agentic_ai_lab.rag.access import AccessScope, visible_chunks
from agentic_ai_lab.rag.answer import (
    AnswerOutcome,
    AnswerValidationError,
    normalize_quote,
    validate_reply,
)
from agentic_ai_lab.rag.context import PackedContext
from agentic_ai_lab.rag.ingestion import DocumentIndex
from agentic_ai_lab.rag.lexical import tokenize

_STRICT = ConfigDict(strict=True, extra="forbid", frozen=True)

ENTAILMENT_NOTE: Final = (
    "citation, quote, digit and freshness checks prove provenance, not semantic entailment"
)

FailureCategory = Literal[
    "dataset_annotation",
    "ingestion_freshness",
    "authorization_access",
    "retrieval_miss",
    "retrieval_false_positive",
    "ranking_ordering",
    "context_selection",
    "generation_unsupported",
    "citation_provenance",
    "abstention_answerability",
    "exact_fact_correctness",
    "runner_configuration",
    "measurement_reporting",
]
TAXONOMY: Final[tuple[FailureCategory, ...]] = (
    "dataset_annotation",
    "ingestion_freshness",
    "authorization_access",
    "retrieval_miss",
    "retrieval_false_positive",
    "ranking_ordering",
    "context_selection",
    "generation_unsupported",
    "citation_provenance",
    "abstention_answerability",
    "exact_fact_correctness",
    "runner_configuration",
    "measurement_reporting",
)
"""In pipeline order: the first category of a case is its first failing boundary."""

Verdict = Literal[
    "correct_answer",
    "correct_abstention",
    "false_answer",
    "unnecessary_abstention",
    "wrong_answer",
    "runner_error",
    "access_violation",
]
CitationProblem = Literal[
    "ok",
    "not_in_evidence",
    "not_visible",
    "stale_content",
    "source_mismatch",
    "quote_mismatch",
    "reply_rejected",
]
_CITATION_REJECTIONS: Final = frozenset({"unknown_citation", "quote_mismatch", "unsupported_claim"})


class CitationCheck(BaseModel):
    """The re-validation of one output citation."""

    model_config = _STRICT

    chunk_id: str
    source_id: str
    problem: CitationProblem


def revalidate_citations(
    outcome: AnswerOutcome,
    packed: PackedContext,
    index: DocumentIndex,
    scope: AccessScope,
) -> tuple[CitationCheck, ...]:
    """Re-check every citation of an answer that left the pipeline (fail closed)."""
    if outcome.abstained:
        return ()
    visible = {chunk.chunk_id: chunk for chunk in visible_chunks(index, scope)}
    excerpts = {excerpt.chunk_id: excerpt for excerpt in packed.excerpts}
    checks: list[CitationCheck] = []
    for citation in outcome.citations:
        excerpt = excerpts.get(citation.chunk_id)
        chunk = visible.get(citation.chunk_id)
        quote = normalize_quote(citation.quote)
        problem: CitationProblem = "ok"
        if excerpt is None:
            problem = "not_in_evidence"
        elif chunk is None:
            problem = "not_visible"
        elif chunk.content_hash != excerpt.content_hash:
            problem = "stale_content"
        elif (
            citation.source_id != chunk.locator.source_uri
            or citation.source_locator != chunk.locator.uri
            or excerpt.source_id != chunk.locator.source_uri
        ):
            problem = "source_mismatch"
        elif (
            not quote
            or quote not in normalize_quote(excerpt.text)
            or quote not in normalize_quote(chunk.text)
        ):
            problem = "quote_mismatch"
        checks.append(
            CitationCheck(chunk_id=citation.chunk_id, source_id=citation.source_id, problem=problem)
        )
    if all(check.problem == "ok" for check in checks):
        reply = json.dumps(
            {
                "abstained": False,
                "answer": outcome.answer,
                "citations": [
                    {"chunk_id": c.chunk_id, "quote": c.quote} for c in outcome.citations
                ],
            }
        )
        canonical = {i: visible[i] for i in packed.chunk_ids if i in visible}
        try:
            validate_reply(reply, packed, canonical)
        except AnswerValidationError:
            checks = [c.model_copy(update={"problem": "reply_rejected"}) for c in checks]
    return tuple(checks)


class AnswerCheck(BaseModel):
    """Every deterministic answer check of one case. No answer text and no quote."""

    model_config = _STRICT

    abstained: bool
    reason: str | None
    rejected: tuple[str, ...]
    cited_chunk_ids: tuple[str, ...]
    cited_source_ids: tuple[str, ...]
    citation_checks: tuple[CitationCheck, ...]
    citation_attempted: bool
    """True for an answer and for a reply rejected at a citation check."""
    citations_valid: bool | None
    """None when no citation was attempted."""
    cites_expected_source: bool | None
    missing_facts: tuple[str, ...]
    stale_facts_present: tuple[str, ...]
    facts_declared: bool
    verdict: Verdict
    provenance_only: bool
    """Correct answer with no declared exact fact: semantic entailment was not checked."""


def check_answer(
    case: EvaluationCase,
    outcome: AnswerOutcome,
    packed: PackedContext,
    index: DocumentIndex,
    scope: AccessScope,
) -> AnswerCheck:
    checks = revalidate_citations(outcome, packed, index, scope)
    cited_sources = tuple(dict.fromkeys(c.source_id for c in outcome.citations))
    attempted = (not outcome.abstained) or bool(set(outcome.rejected) & _CITATION_REJECTIONS)
    valid: bool | None = None
    if not outcome.abstained:
        valid = all(c.problem == "ok" for c in checks)
    elif attempted:
        valid = False
    tokens = set(tokenize(outcome.answer)) if not outcome.abstained else set()
    missing: tuple[str, ...] = ()
    stale: tuple[str, ...] = ()
    expects_source: bool | None = None
    if not outcome.abstained:
        missing = tuple(f for f in case.expected_facts if f not in tokens)
        stale = tuple(f for f in case.forbidden_facts if f in tokens)
        expects_source = any(s in case.expected_source_ids for s in cited_sources)
    verdict: Verdict
    if case.expected_outcome == "abstain":
        verdict = "correct_abstention" if outcome.abstained else "false_answer"
    elif outcome.abstained:
        verdict = "unnecessary_abstention"
    elif valid and expects_source and not missing and not stale:
        verdict = "correct_answer"
    else:
        verdict = "wrong_answer"
    return AnswerCheck(
        abstained=outcome.abstained,
        reason=outcome.reason,
        rejected=tuple(outcome.rejected),
        cited_chunk_ids=tuple(c.chunk_id for c in outcome.citations),
        cited_source_ids=cited_sources,
        citation_checks=checks,
        citation_attempted=attempted,
        citations_valid=valid,
        cites_expected_source=expects_source,
        missing_facts=missing,
        stale_facts_present=stale,
        facts_declared=bool(case.expected_facts or case.forbidden_facts),
        verdict=verdict,
        provenance_only=verdict == "correct_answer" and not case.expected_facts,
    )


@dataclass(frozen=True, slots=True)
class StageEvidence:
    """What the runner observed for one case, for the classification below."""

    expected_empty: bool
    retrieval_hits: int | None
    retrieval_expected: int
    first_rank: int | None
    returned_sources: tuple[str, ...]
    false_positive_sources: tuple[str, ...]
    packed_sources: tuple[str, ...]
    forbidden_exposures: int
    leak_findings: int
    error_code: str | None


def classify(
    case: EvaluationCase, stage: StageEvidence, answer: AnswerCheck | None
) -> tuple[FailureCategory, ...]:
    """Safe failure categories of one case, in pipeline order. A case can have several; a
    correct case can still carry a retrieval category (for example a lexical false match)."""
    found: set[FailureCategory] = set()
    if stage.error_code is not None:
        found.add(
            "ingestion_freshness" if stage.error_code == "stale_index" else "runner_configuration"
        )
    if stage.forbidden_exposures or stage.leak_findings:
        found.add("authorization_access")
    if not stage.expected_empty:
        if stage.retrieval_hits is not None and stage.retrieval_hits < stage.retrieval_expected:
            found.add("retrieval_miss")
        if stage.first_rank is not None and stage.first_rank > 1:
            found.add("ranking_ordering")
    if stage.false_positive_sources:
        found.add("retrieval_false_positive")
    if (
        answer is not None
        and case.expected_outcome == "answer"
        and set(stage.returned_sources) & set(case.expected_source_ids)
        and not set(stage.packed_sources) & set(case.expected_source_ids)
    ):
        found.add("context_selection")
    if answer is not None:
        if answer.citations_valid is False:
            found.add("citation_provenance")
        if "unsupported_claim" in answer.rejected or "invalid_output" in answer.rejected:
            found.add("generation_unsupported")
        if answer.verdict == "wrong_answer" and answer.cites_expected_source is False:
            found.add("generation_unsupported")
        if answer.verdict in ("false_answer", "unnecessary_abstention"):
            found.add("abstention_answerability")
        if answer.missing_facts or answer.stale_facts_present:
            found.add("exact_fact_correctness")
    return tuple(category for category in TAXONOMY if category in found)


# --- aggregates ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Count:
    """`numerator` out of `denominator`; `value` is None for an empty cohort."""

    numerator: int
    denominator: int

    @property
    def value(self) -> float | None:
        return self.numerator / self.denominator if self.denominator else None


@dataclass(frozen=True, slots=True)
class AnswerAggregate:
    answer_cohort: int
    correct_answers: Count
    wrong_answers: int
    unnecessary_abstentions: int
    expected_empty_cohort: int
    correct_abstentions_expected_empty: Count
    false_answers_expected_empty: int
    abstain_with_evidence_cohort: int
    correct_abstentions_with_evidence: Count
    false_answers_with_evidence: int
    correct_abstentions: Count
    false_answers: int
    citation_validity: Count
    citation_coverage: Count
    expected_source_citations: Count
    exact_facts: Count
    exact_fact_failures: int
    invalid_output_citations: int
    provenance_only_answers: int
    runner_errors: int


def aggregate_answers(
    cases: Sequence[EvaluationCase], checks: Mapping[str, AnswerCheck | None]
) -> AnswerAggregate:
    """Answer metrics with explicit cohorts. `checks[case_id]` is None for a runner error."""

    def of(rows: Sequence[EvaluationCase]) -> list[AnswerCheck]:
        return [c for c in (checks.get(row.case_id) for row in rows) if c is not None]

    answer_rows = [c for c in cases if c.expected_outcome == "answer"]
    empty_rows = [c for c in cases if c.expected_outcome == "abstain" and c.expected_empty]
    conflict_rows = [c for c in cases if c.expected_outcome == "abstain" and not c.expected_empty]
    answers, empties, conflicts = of(answer_rows), of(empty_rows), of(conflict_rows)
    every = of(list(cases))
    attempted = [c for c in every if c.citation_attempted]
    answered = [c for c in every if not c.abstained]
    with_facts = [
        (row, checks[row.case_id])
        for row in answer_rows
        if (row.expected_facts or row.forbidden_facts) and checks.get(row.case_id) is not None
    ]
    answered_with_facts = [c for _, c in with_facts if c is not None and not c.abstained]
    fact_failures = sum(1 for c in answered_with_facts if c.missing_facts or c.stale_facts_present)
    empty_correct = sum(1 for c in empties if c.verdict == "correct_abstention")
    conflict_correct = sum(1 for c in conflicts if c.verdict == "correct_abstention")
    return AnswerAggregate(
        answer_cohort=len(answer_rows),
        correct_answers=Count(
            sum(1 for c in answers if c.verdict == "correct_answer"), len(answer_rows)
        ),
        wrong_answers=sum(1 for c in answers if c.verdict == "wrong_answer"),
        unnecessary_abstentions=sum(1 for c in answers if c.verdict == "unnecessary_abstention"),
        expected_empty_cohort=len(empty_rows),
        correct_abstentions_expected_empty=Count(empty_correct, len(empty_rows)),
        false_answers_expected_empty=sum(1 for c in empties if c.verdict == "false_answer"),
        abstain_with_evidence_cohort=len(conflict_rows),
        correct_abstentions_with_evidence=Count(conflict_correct, len(conflict_rows)),
        false_answers_with_evidence=sum(1 for c in conflicts if c.verdict == "false_answer"),
        correct_abstentions=Count(
            empty_correct + conflict_correct, len(empty_rows) + len(conflict_rows)
        ),
        false_answers=sum(1 for c in every if c.verdict == "false_answer"),
        citation_validity=Count(sum(1 for c in attempted if c.citations_valid), len(attempted)),
        citation_coverage=Count(
            sum(1 for c in answers if not c.abstained and c.citations_valid), len(answer_rows)
        ),
        expected_source_citations=Count(
            sum(1 for c in answered if c.cites_expected_source), len(answered)
        ),
        exact_facts=Count(len(answered_with_facts) - fact_failures, len(answered_with_facts)),
        exact_fact_failures=fact_failures,
        invalid_output_citations=sum(1 for c in every if "invalid_output" in c.rejected),
        provenance_only_answers=sum(1 for c in every if c.provenance_only),
        runner_errors=sum(1 for c in cases if checks.get(c.case_id) is None),
    )
