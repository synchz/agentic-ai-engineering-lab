"""D05: POST /explain, a local, mock-only explanation endpoint.

The caller sends only the ID of a committed synthetic case. The application looks up the
case's facts (computed by deterministic code, never by a model), builds a fresh scripted
`MockProvider` for this one request, runs `structured.explain` and returns the outcome in the
existing success envelope. No real provider, model, prompt, tool or key can be chosen over
HTTP, no transaction data is read or written, and the merchant upstream is never called.

This route has no authentication because it serves synthetic data from a mock. It is a
local teaching endpoint, not a production authorization example: do not expose it publicly
or feed it real data. The Week 02 protected routes keep their `X-API-Key` check unchanged.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Final, Literal

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from agentic_ai_lab.api.errors import ApiError
from agentic_ai_lab.api.schemas import (
    EXPLAIN_CASE_ID_PATTERN,
    ErrorEnvelope,
    ExplainData,
    ExplainRequest,
    ExplanationData,
    FactData,
    SuccessEnvelope,
    UsageData,
)
from agentic_ai_lab.models.mock_provider import (
    MockProvider,
    MockScenario,
    ScenarioId,
    load_scenarios,
)
from agentic_ai_lab.models.provider import Provider, ProviderErrorCode
from agentic_ai_lab.models.retry import Clock, Sleep
from agentic_ai_lab.models.strict_json import FixtureError, load_json_model
from agentic_ai_lab.models.structured import (
    EvidenceFact,
    EvidenceId,
    ExplainPolicy,
    ExplanationFailure,
    ExplanationOutcome,
    ShortText,
    context_for,
    explain,
    load_ledger_facts,
)

logger = logging.getLogger(__name__)

REPO_ROOT: Final = Path(__file__).resolve().parents[3]
DEFAULT_FIXTURE_DIR: Final = REPO_ROOT / "fixtures" / "synthetic" / "week04"

_STRICT = ConfigDict(strict=True, extra="forbid", frozen=True)


class ExplainCase(BaseModel):
    """One committed case: which facts to explain and which mock scenario answers."""

    model_config = _STRICT

    id: Annotated[str, StringConstraints(pattern=EXPLAIN_CASE_ID_PATTERN)]
    evidence_ids: Annotated[tuple[EvidenceId, ...], Field(max_length=20)]
    scenario: ScenarioId
    description: ShortText


class ExplainCaseFile(BaseModel):
    model_config = _STRICT

    version: Literal["explain-cases-v1"]
    provenance: Literal["hand_authored_scripted_mock"]
    cases: Annotated[tuple[ExplainCase, ...], Field(min_length=1, max_length=64)]


# Technical failures: fixed status, code and message per provider error code.
_FAILURES: Final[dict[str, tuple[int, str, str]]] = {
    "rate_limited": (503, "llm_unavailable", "the explanation provider is unavailable"),
    "overloaded": (503, "llm_unavailable", "the explanation provider is unavailable"),
    "unavailable": (503, "llm_unavailable", "the explanation provider is unavailable"),
    "timeout": (504, "llm_timeout", "the explanation provider did not answer in time"),
    "bad_response": (502, "llm_bad_response", "the explanation provider answered badly"),
    "unsupported": (502, "llm_bad_response", "the explanation provider answered badly"),
    "not_configured": (503, "llm_not_configured", "the explanation provider is not configured"),
    "auth": (502, "llm_provider_error", "the explanation provider failed"),
    "invalid_request": (502, "llm_provider_error", "the explanation provider failed"),
}


def failure_to_api_error(code: ProviderErrorCode) -> ApiError:
    status, error_code, message = _FAILURES.get(
        code, (502, "llm_provider_error", "the explanation provider failed")
    )
    return ApiError(status, error_code, message)


ProviderFactory = Callable[[ExplainCase, MockScenario], Provider]


def _mock_factory(case: ExplainCase, scenario: MockScenario) -> Provider:
    return MockProvider(scenario)


@dataclass(frozen=True, slots=True, kw_only=True)
class ExplainService:
    """Resolves a case ID to facts and a fresh provider, then runs `explain`.

    A new provider is created for every request, so concurrent or repeated requests never
    share scripted state. `sleep` and `clock` are injectable so tests never wait.
    """

    facts: Mapping[str, EvidenceFact]
    cases: Mapping[str, ExplainCase]
    scenarios: Mapping[str, MockScenario]
    policy: ExplainPolicy = field(default_factory=ExplainPolicy)
    provider_factory: ProviderFactory = _mock_factory
    sleep: Sleep = asyncio.sleep
    clock: Clock = time.monotonic

    @classmethod
    def from_fixtures(
        cls, fixture_dir: Path = DEFAULT_FIXTURE_DIR, **options: Any
    ) -> ExplainService:
        """Load the committed Week 04 fixtures. Raises `FixtureError` if any is invalid."""
        facts = load_ledger_facts(fixture_dir / "ledger_facts.json")
        scenarios = load_scenarios(fixture_dir / "provider_responses.json")
        cases = load_explain_cases(
            fixture_dir / "explain_cases.json", facts=facts, scenarios=scenarios
        )
        return cls(facts=facts, cases=cases, scenarios=scenarios, **options)

    async def explain_case(self, case_id: str) -> ExplainData:
        case = self.cases.get(case_id)
        if case is None:
            raise ApiError(404, "case_not_found", "no synthetic case has this ID")
        context = context_for(dict(self.facts), case.evidence_ids)
        provider = self.provider_factory(case, self.scenarios[case.scenario])
        try:
            outcome = await explain(
                context, provider, self.policy, sleep=self.sleep, clock=self.clock
            )
        except ExplanationFailure as failure:
            # Only fixed codes and counts are logged; never provider text or request data.
            logger.info(
                "explain failed: case=%s code=%s attempts=%d",
                case.id,
                failure.code,
                failure.attempts,
            )
            raise failure_to_api_error(failure.code) from None
        return to_explain_data(case.id, outcome)


def to_explain_data(case_id: str, outcome: ExplanationOutcome) -> ExplainData:
    explanation = outcome.explanation
    return ExplainData(
        status=outcome.status,
        case_id=case_id,
        facts=[FactData(id=fact.id, text=fact.text) for fact in outcome.facts],
        explanation=(
            ExplanationData(
                summary=explanation.summary,
                findings=list(explanation.findings),
                evidence_ids=list(explanation.evidence_ids),
                caveats=list(explanation.caveats),
            )
            if explanation is not None
            else None
        ),
        reason=outcome.reason_code.value if outcome.reason_code else None,
        provider_kind=outcome.provider_kind,
        model=outcome.model,
        prompt_version=outcome.prompt_version,
        usage=UsageData(**outcome.usage.model_dump()),
        attempts=outcome.attempts,
        repair_count=outcome.repair_count,
        tool_count=outcome.tool_count,
    )


def load_explain_cases(
    path: Path,
    *,
    facts: Mapping[str, EvidenceFact],
    scenarios: Mapping[str, MockScenario],
) -> dict[str, ExplainCase]:
    """Load `explain_cases.json`; every evidence ID and scenario must exist."""
    parsed = load_json_model(path, ExplainCaseFile)
    cases: dict[str, ExplainCase] = {}
    for case in parsed.cases:
        if case.id in cases:
            raise FixtureError(f"{path}: duplicate case id {case.id!r}")
        if any(evidence_id not in facts for evidence_id in case.evidence_ids):
            raise FixtureError(f"{path}: case {case.id} names unknown evidence")
        if case.scenario not in scenarios:
            raise FixtureError(f"{path}: case {case.id} names an unknown scenario")
        cases[case.id] = case
    return cases


def get_explain_service(request: Request) -> ExplainService:
    service: ExplainService | None = getattr(request.app.state, "explain_service", None)
    if service is None:
        raise ApiError(503, "llm_not_configured", "the explanation provider is not configured")
    return service


def _errors(*codes: int) -> dict[int | str, dict[str, Any]]:
    return {code: {"model": ErrorEnvelope} for code in codes}


llm_router = APIRouter()


@llm_router.post(
    "/explain",
    response_model=SuccessEnvelope[ExplainData],
    responses=_errors(404, 422, 500, 502, 503, 504),
    summary="Explain a committed synthetic case with the offline mock provider",
)
async def explain_endpoint(
    body: ExplainRequest,
    service: Annotated[ExplainService, Depends(get_explain_service)],
) -> SuccessEnvelope[ExplainData]:
    """Local and mock-only. 200 with `abstained` is not a validated explanation."""
    return SuccessEnvelope(data=await service.explain_case(body.case_id))
