"""D02: ten paired prompt cases and a transparent, scripted comparison.

Each case fixes its evidence, and each prompt variant names one hand-written mock scenario
plus the outcome expected for it, written before running. `compare_prompts` runs every
pair through the real `explain` pipeline and records what the validators decided.

This is not a benchmark. The mock replies were written by hand to show what the validators
do with each kind of reply; they say nothing about how any real model responds to either
prompt. The comparison reports both variants for every case, whether or not they match the
expectation, and makes no accuracy, latency or cost claim.
"""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from agentic_ai_lab.models.mock_provider import MockProvider, MockScenario, ScenarioId, scenario
from agentic_ai_lab.models.prompts import PROMPT_VARIANTS, PromptVariant
from agentic_ai_lab.models.provider import UsageSummary, summarize_usage
from agentic_ai_lab.models.retry import Sleep
from agentic_ai_lab.models.strict_json import FixtureError, load_json_model
from agentic_ai_lab.models.structured import (
    EvidenceFact,
    EvidenceId,
    ExplainPolicy,
    ExplanationFailure,
    ExplanationOutcome,
    ReasonCode,
    ShortText,
    context_for,
    explain,
)

_STRICT = ConfigDict(strict=True, extra="forbid", frozen=True)

CASE_COUNT: Final = 10
COMPARISON_LABEL: Final = "scripted mock outcomes; not a measurement of model quality"

Disposition = Literal[
    "accepted",
    "no_call",
    "empty",
    "too_large",
    "invalid_json",
    "duplicate_key",
    "schema_invalid",
    "unknown_evidence",
    "refusal",
    "incomplete",
    "tool_rejected",
    "budget_exhausted",
    "technical_failure",
]
FinalStatus = Literal["validated", "abstained", "failed"]
HumanLabel = Literal["supported", "unsupported_claim", "not_applicable"]


class VariantPlan(BaseModel):
    """One side of a pair: its scripted scenario and the outcome expected before running."""

    model_config = _STRICT

    scenario: ScenarioId | None
    expected_first: Disposition
    expected_final: FinalStatus
    expected_reason: ReasonCode | None
    human_label: HumanLabel


class PromptCase(BaseModel):
    """One paired case. Both variants explain exactly the same evidence."""

    model_config = _STRICT

    id: Annotated[str, StringConstraints(pattern=r"^P[0-9]{2}$")]
    challenge: ShortText
    evidence_ids: Annotated[tuple[EvidenceId, ...], Field(max_length=20)]
    task: ShortText
    intended_check: ShortText
    rationale: ShortText
    variants: dict[PromptVariant, VariantPlan]

    @model_validator(mode="after")
    def _both_variants(self) -> PromptCase:
        if set(self.variants) != set(PROMPT_VARIANTS):
            raise ValueError("each case needs exactly the two prompt variants")
        return self


class PromptCaseFile(BaseModel):
    model_config = _STRICT

    version: Literal["prompt-cases-v1"]
    provenance: Literal["hand_authored_scripted_mock"]
    note: ShortText
    cases: Annotated[tuple[PromptCase, ...], Field(min_length=CASE_COUNT, max_length=CASE_COUNT)]


def load_prompt_cases(
    path: Path,
    *,
    facts: Mapping[str, EvidenceFact],
    scenarios: Mapping[str, MockScenario],
) -> tuple[PromptCase, ...]:
    """Load exactly ten unique cases whose evidence and scenarios all exist."""
    parsed = load_json_model(path, PromptCaseFile)
    ids = [case.id for case in parsed.cases]
    if len(set(ids)) != len(ids):
        raise FixtureError(f"{path}: case ids must be unique")
    for case in parsed.cases:
        if any(evidence_id not in facts for evidence_id in case.evidence_ids):
            raise FixtureError(f"{path}: case {case.id} names unknown evidence")
        for plan in case.variants.values():
            if plan.scenario is not None and plan.scenario not in scenarios:
                raise FixtureError(f"{path}: case {case.id} names an unknown scenario")
            if plan.scenario is None and case.evidence_ids:
                raise FixtureError(f"{path}: case {case.id} needs a scenario")
    return parsed.cases


class PromptObservation(BaseModel):
    """What happened to one variant of one case, next to what was expected."""

    model_config = _STRICT

    case_id: str
    variant: PromptVariant
    prompt_version: str
    evidence_ids: tuple[str, ...]
    scenario: str | None
    expected_first: Disposition
    observed_first: Disposition
    expected_final: FinalStatus
    observed_final: FinalStatus
    expected_reason: ReasonCode | None
    observed_reason: str | None
    attempts: int
    repair_count: int
    tool_count: int
    usage: UsageSummary
    human_label: HumanLabel
    matches_expectation: bool


class VariantSummary(BaseModel):
    """Counts for one prompt variant. `denominator` is always the number of cases."""

    model_config = _STRICT

    variant: PromptVariant
    denominator: int
    validated: int
    abstained: int
    failed: int
    first_attempt_accepted: int
    repairs: int
    provider_calls: int
    no_call_cases: int
    unknown_usage_cases: int
    known_input_tokens: int
    known_output_tokens: int
    matches_expectation: int
    unsupported_claims_validated: int
    reasons: dict[str, int]


class PromptComparison(BaseModel):
    """Twenty labeled observations (ten pairs) and per-variant counts."""

    model_config = _STRICT

    label: str
    observations: tuple[PromptObservation, ...]
    summaries: tuple[VariantSummary, ...]


def _first_disposition(outcome: ExplanationOutcome) -> Disposition:
    if outcome.attempts == 0:
        return "no_call"
    if outcome.rejected:
        return outcome.rejected[0]
    if outcome.status == "validated":
        return "accepted"
    assert outcome.reason_code is not None
    return outcome.reason_code.value  # type: ignore[return-value]


async def _observe(
    case: PromptCase,
    variant: PromptVariant,
    *,
    facts: Mapping[str, EvidenceFact],
    scenarios: Mapping[str, MockScenario],
    sleep: Sleep,
) -> PromptObservation:
    plan = case.variants[variant]
    context = context_for(dict(facts), case.evidence_ids)
    # A case without a scenario must never reach the provider; this script would fail loudly.
    script = (
        scenarios[plan.scenario]
        if plan.scenario
        else scenario("no-call", [{"kind": "error", "code": "bad_response"}], "never called")
    )
    provider = MockProvider(script)
    policy = ExplainPolicy(variant=variant)
    try:
        outcome = await explain(context, provider, policy, sleep=sleep)
    except ExplanationFailure as failure:
        observed_first: Disposition = "technical_failure"
        observed_final: FinalStatus = "failed"
        observed_reason: str | None = failure.code
        attempts, repairs, tools, usage = (
            failure.attempts,
            failure.repair_count,
            failure.tool_count,
            failure.usage,
        )
        prompt_version = variant
    else:
        observed_first = _first_disposition(outcome)
        observed_final = outcome.status
        observed_reason = outcome.reason_code.value if outcome.reason_code else None
        attempts, repairs, tools, usage = (
            outcome.attempts,
            outcome.repair_count,
            outcome.tool_count,
            outcome.usage,
        )
        prompt_version = outcome.prompt_version
    expected_reason = plan.expected_reason.value if plan.expected_reason else None
    return PromptObservation(
        case_id=case.id,
        variant=variant,
        prompt_version=prompt_version,
        evidence_ids=case.evidence_ids,
        scenario=plan.scenario,
        expected_first=plan.expected_first,
        observed_first=observed_first,
        expected_final=plan.expected_final,
        observed_final=observed_final,
        expected_reason=plan.expected_reason,
        observed_reason=observed_reason,
        attempts=attempts,
        repair_count=repairs,
        tool_count=tools,
        usage=usage,
        human_label=plan.human_label,
        matches_expectation=(
            plan.expected_first == observed_first
            and plan.expected_final == observed_final
            and expected_reason == observed_reason
        ),
    )


def _summary(variant: PromptVariant, rows: Sequence[PromptObservation]) -> VariantSummary:
    combined = summarize_usage([])
    for row in rows:
        combined = _add(combined, row.usage)
    reasons = Counter(row.observed_reason for row in rows if row.observed_reason)
    return VariantSummary(
        variant=variant,
        denominator=len(rows),
        validated=sum(row.observed_final == "validated" for row in rows),
        abstained=sum(row.observed_final == "abstained" for row in rows),
        failed=sum(row.observed_final == "failed" for row in rows),
        first_attempt_accepted=sum(row.observed_first == "accepted" for row in rows),
        repairs=sum(row.repair_count for row in rows),
        provider_calls=sum(row.attempts for row in rows),
        no_call_cases=sum(row.attempts == 0 for row in rows),
        unknown_usage_cases=sum(not row.usage.usage_complete for row in rows),
        known_input_tokens=combined.input_tokens or 0,
        known_output_tokens=combined.output_tokens or 0,
        matches_expectation=sum(row.matches_expectation for row in rows),
        unsupported_claims_validated=sum(
            row.human_label == "unsupported_claim" and row.observed_final == "validated"
            for row in rows
        ),
        reasons=dict(sorted(reasons.items())),
    )


def _add(total: UsageSummary, more: UsageSummary) -> UsageSummary:
    return UsageSummary(
        source=total.source if more.source == "none" else more.source,
        provider_calls=total.provider_calls + more.provider_calls,
        input_tokens=(total.input_tokens or 0) + (more.input_tokens or 0),
        output_tokens=(total.output_tokens or 0) + (more.output_tokens or 0),
        usage_complete=total.usage_complete and more.usage_complete,
    )


async def _no_sleep(seconds: float) -> None:
    return None


async def compare_prompts(
    cases: Sequence[PromptCase],
    *,
    facts: Mapping[str, EvidenceFact],
    scenarios: Mapping[str, MockScenario],
    sleep: Sleep = _no_sleep,
) -> PromptComparison:
    """Run both variants of every case, each on a fresh mock instance, in a fixed order."""
    observations: list[PromptObservation] = []
    for case in cases:
        for variant in PROMPT_VARIANTS:
            observations.append(
                await _observe(case, variant, facts=facts, scenarios=scenarios, sleep=sleep)
            )
    summaries = tuple(
        _summary(variant, [row for row in observations if row.variant == variant])
        for variant in PROMPT_VARIANTS
    )
    return PromptComparison(
        label=COMPARISON_LABEL, observations=tuple(observations), summaries=summaries
    )


def run_comparison(
    cases: Sequence[PromptCase],
    *,
    facts: Mapping[str, EvidenceFact],
    scenarios: Mapping[str, MockScenario],
) -> PromptComparison:
    """Synchronous wrapper for scripts."""
    return asyncio.run(compare_prompts(cases, facts=facts, scenarios=scenarios))
