"""D01: a deterministic, scripted mock provider.

A scenario is an explicit, ordered list of steps written by hand. Call number N returns step
N, whatever the request says: the mock does not read the prompt, does not imitate a model
and never invents a reply. When a scenario runs out of steps, the next call raises
`MockScriptExhaustedError` instead of falling back to anything.

State (the step counter and a small call log) belongs to one `MockProvider` instance, so
two instances on the same scenario never share progress. The call log keeps only counts and
the prompt version, never message text. Usage numbers in scenarios are written by hand and
labeled `source="mock"`: they are not token measurements.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from agentic_ai_lab.models.provider import (
    MOCK_MODEL_ID,
    ProviderError,
    ProviderErrorCode,
    ProviderRequest,
    ProviderResult,
    ResultBlock,
    StopReason,
    ToolResultBlock,
    Usage,
)
from agentic_ai_lab.models.stream import StreamEvent
from agentic_ai_lab.models.strict_json import FixtureError, load_json_model

_STRICT = ConfigDict(strict=True, extra="forbid", frozen=True)

SCENARIO_PROVENANCE: Final = "hand_authored_scripted_mock"
ScenarioId = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")]


def _require_mock_usage(usage: Usage) -> None:
    if usage.source != "mock":
        raise ValueError("scripted usage must be labeled source 'mock'")


class ResultStep(BaseModel):
    """Return this finished result."""

    model_config = _STRICT

    kind: Literal["result"]
    content: Annotated[tuple[ResultBlock, ...], Field(max_length=8)]
    stop_reason: StopReason
    usage: Usage

    @model_validator(mode="after")
    def _mock_usage(self) -> ResultStep:
        _require_mock_usage(self.usage)
        return self


class ErrorStep(BaseModel):
    """Raise this provider error."""

    model_config = _STRICT

    kind: Literal["error"]
    code: ProviderErrorCode
    retryable: bool | None = None
    retry_after_s: float | None = None

    @model_validator(mode="after")
    def _valid_error(self) -> ErrorStep:
        self.to_error()  # the same rules as ProviderError, checked at load time
        return self

    def to_error(self) -> ProviderError:
        return ProviderError(self.code, retryable=self.retryable, retry_after_s=self.retry_after_s)


class StreamStep(BaseModel):
    """Yield these stream events in order. The events are not checked here on purpose:
    malformed sequences are scripted to show how `collect_stream` rejects them."""

    model_config = _STRICT

    kind: Literal["stream"]
    events: Annotated[tuple[StreamEvent, ...], Field(max_length=256)]

    @model_validator(mode="after")
    def _mock_usage(self) -> StreamStep:
        for event in self.events:
            usage = getattr(event, "usage", None)
            if usage is not None:
                _require_mock_usage(usage)
        return self


Step = Annotated[ResultStep | ErrorStep | StreamStep, Field(discriminator="kind")]


class MockScenario(BaseModel):
    """A named, explicit sequence of scripted steps."""

    model_config = _STRICT

    id: ScenarioId
    description: Annotated[str, StringConstraints(min_length=1, max_length=300)]
    steps: Annotated[tuple[Step, ...], Field(min_length=1, max_length=16)]


class ScenarioFile(BaseModel):
    model_config = _STRICT

    version: Literal["provider-responses-v1"]
    provenance: Literal["hand_authored_scripted_mock"]
    scenarios: Annotated[tuple[MockScenario, ...], Field(min_length=1)]


class MockScriptError(RuntimeError):
    """The test or demo used a scenario the wrong way. A programming error, not an outage."""


class MockScriptExhaustedError(MockScriptError):
    """The scenario has no step left for this call. Never replaced by a fallback reply."""

    def __init__(self, scenario_id: str, call_number: int) -> None:
        super().__init__(f"mock scenario {scenario_id!r} has no step for call {call_number}")
        self.scenario_id = scenario_id
        self.call_number = call_number


@dataclass(frozen=True, slots=True)
class CallRecord:
    """What the mock remembers about one call: counts only, no message text."""

    method: Literal["generate", "stream"]
    prompt_version: str
    message_count: int
    tool_results: int
    tools_offered: int


class MockProvider:
    """Plays one scenario's steps in order, one step per call.

    The request is validated by its own type and must name this provider's model; the
    content of the request never changes which step comes next.
    """

    def __init__(self, scenario: MockScenario, *, model: str = MOCK_MODEL_ID) -> None:
        self._scenario = scenario
        self._model = model
        self._next = 0
        self._calls: list[CallRecord] = []
        self.streams_closed = 0

    @property
    def kind(self) -> str:
        return "mock"

    @property
    def model(self) -> str:
        return self._model

    @property
    def scenario_id(self) -> str:
        return self._scenario.id

    @property
    def calls(self) -> tuple[CallRecord, ...]:
        return tuple(self._calls)

    @property
    def call_count(self) -> int:
        return len(self._calls)

    @property
    def remaining_steps(self) -> int:
        return len(self._scenario.steps) - self._next

    def _take(self, method: Literal["generate", "stream"], request: ProviderRequest) -> Step:
        if not isinstance(request, ProviderRequest):
            raise TypeError("request must be a ProviderRequest")
        self._calls.append(
            CallRecord(
                method=method,
                prompt_version=request.prompt_version,
                message_count=len(request.messages),
                tool_results=sum(
                    isinstance(block, ToolResultBlock)
                    for message in request.messages
                    for block in message.content
                ),
                tools_offered=len(request.tools),
            )
        )
        if self._next >= len(self._scenario.steps):
            raise MockScriptExhaustedError(self._scenario.id, len(self._calls))
        step = self._scenario.steps[self._next]
        self._next += 1
        if request.model != self._model:
            raise ProviderError("invalid_request")
        return step

    async def generate(self, request: ProviderRequest) -> ProviderResult:
        step = self._take("generate", request)
        if isinstance(step, ErrorStep):
            raise step.to_error()
        if isinstance(step, StreamStep):
            raise MockScriptError(f"call {len(self._calls)} is scripted as a stream")
        return ProviderResult(
            content=step.content,
            stop_reason=step.stop_reason,
            usage=step.usage,
            model=self._model,
            request_id=f"mock-{len(self._calls)}",
        )

    def stream(self, request: ProviderRequest) -> AsyncIterator[StreamEvent]:
        """Take the next step now (so the call is counted) and replay it lazily."""
        step = self._take("stream", request)
        if isinstance(step, ResultStep):
            raise MockScriptError(f"call {len(self._calls)} is scripted as a result")
        return self._replay(step)

    async def _replay(self, step: ErrorStep | StreamStep) -> AsyncIterator[StreamEvent]:
        try:
            if isinstance(step, ErrorStep):
                raise step.to_error()
            for event in step.events:
                yield event
        finally:
            self.streams_closed += 1


def load_scenarios(path: Path) -> dict[str, MockScenario]:
    """Load `provider_responses.json`. Raises `FixtureError` with a one-line reason."""
    parsed = load_json_model(path, ScenarioFile)
    scenarios: dict[str, MockScenario] = {}
    for scenario in parsed.scenarios:
        if scenario.id in scenarios:
            raise FixtureError(f"{path}: duplicate scenario id {scenario.id!r}")
        scenarios[scenario.id] = scenario
    return scenarios


def scenario(
    scenario_id: str, steps: Sequence[Mapping[str, object]], description: str = "test scenario"
) -> MockScenario:
    """Build a scenario from plain dictionaries, with the same validation as the fixture."""
    document = {"id": scenario_id, "description": description, "steps": list(steps)}
    return MockScenario.model_validate_json(json.dumps(document))
