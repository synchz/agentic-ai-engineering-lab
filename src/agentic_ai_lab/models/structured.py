"""D03: the application's validation boundary for a generated explanation.

Three separate checks decide whether a reply may be shown:

1. **JSON syntax**: the text is exactly one JSON object, with no repeated keys and nothing
   around it (no prose, no markdown fences). Nothing is extracted or guessed.
2. **Schema**: the object matches the strict `Explanation` model, with no extra, missing,
   null or wrongly typed fields.
3. **Evidence membership**: every cited evidence ID is, character for character, one of the
   IDs the application supplied for this request.

Passing all three is what `validated` means here, and nothing more. A known ID is a
necessary reference, not proof that the sentences are true: a reply can cite `E-002` and
still claim something `E-002` does not say. Facts and totals always come from deterministic
application code, and they stay available when the explanation fails.
"""

from __future__ import annotations

import asyncio
import functools
import json
import time
from collections.abc import Collection, Sequence
from enum import StrEnum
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

from agentic_ai_lab.models.prompts import (
    LOOKUP_TOOL_NAME,
    PromptVariant,
    build_prompt,
    build_repair_prompt,
)
from agentic_ai_lab.models.provider import (
    MAX_OUTPUT_TOKENS,
    Message,
    Provider,
    ProviderError,
    ProviderErrorCode,
    ProviderRequest,
    ProviderResult,
    ToolResultBlock,
    ToolUseBlock,
    Usage,
    UsageSummary,
    summarize_usage,
)
from agentic_ai_lab.models.retry import (
    BudgetExhaustedError,
    CallBudget,
    Clock,
    RetryPolicy,
    Sleep,
    call_with_retry,
)
from agentic_ai_lab.models.strict_json import (
    FixtureError,
    StrictJsonError,
    load_json_model,
    loads_strict,
)

_STRICT = ConfigDict(strict=True, extra="forbid", frozen=True)

MAX_EVIDENCE_FACTS: Final = 20
MAX_TEXT_CHARS: Final = 2048
MAX_RESULT_BYTES: Final = 32 * 1024
MAX_FINDINGS: Final = 10
MAX_CAVEATS: Final = 10

EvidenceId = Annotated[str, StringConstraints(pattern=r"^E-[0-9]{3}$")]
"""Evidence IDs look like `E-001`, so they can never be confused with transaction IDs."""
ShortText = Annotated[
    str, StringConstraints(min_length=1, max_length=MAX_TEXT_CHARS, pattern=r"\S")
]
CitedId = Annotated[str, StringConstraints(min_length=1, max_length=64, pattern=r"\S")]


class EvidenceFact(BaseModel):
    """One verified fact, produced by application code before any provider call.

    Its text is untrusted as instruction: it is shown to the model as data only.
    """

    model_config = _STRICT

    id: EvidenceId
    text: ShortText


class EvidenceContext(BaseModel):
    """The ordered, fixed evidence for one explanation. IDs are unique.

    The allowlist of IDs is exactly this context; nothing a model writes can extend it.
    An empty context is valid and leads to abstention without any provider call.
    """

    model_config = _STRICT

    facts: Annotated[tuple[EvidenceFact, ...], Field(max_length=MAX_EVIDENCE_FACTS)]

    @model_validator(mode="after")
    def _unique_ids(self) -> EvidenceContext:
        ids = [fact.id for fact in self.facts]
        if len(set(ids)) != len(ids):
            raise ValueError("evidence IDs must be unique")
        return self

    @property
    def ids(self) -> frozenset[str]:
        return frozenset(fact.id for fact in self.facts)


class Explanation(BaseModel):
    """The only shape of generated explanation the application accepts.

    `evidence_ids` covers the whole explanation; it does not link a single finding to a
    single fact, so it cannot show that any one sentence is supported.
    """

    model_config = _STRICT

    summary: ShortText
    findings: Annotated[list[ShortText], Field(min_length=1, max_length=MAX_FINDINGS)]
    evidence_ids: Annotated[list[CitedId], Field(min_length=1, max_length=MAX_EVIDENCE_FACTS)]
    caveats: Annotated[list[ShortText], Field(max_length=MAX_CAVEATS)]

    @model_validator(mode="after")
    def _unique_ids(self) -> Explanation:
        if len(set(self.evidence_ids)) != len(self.evidence_ids):
            raise ValueError("evidence_ids must not repeat")
        return self


ValidationCategory = Literal[
    "empty", "too_large", "invalid_json", "duplicate_key", "schema_invalid", "unknown_evidence"
]

VALIDATION_MESSAGES: Final[dict[str, str]] = {
    "empty": "the reply contained no text",
    "too_large": "the reply is larger than allowed",
    "invalid_json": "the reply is not exactly one JSON object",
    "duplicate_key": "the reply repeats a JSON key",
    "schema_invalid": "the reply does not match the explanation schema",
    "unknown_evidence": "the reply cites evidence that was not supplied",
}


class ExplanationValidationError(ValueError):
    """A reply failed one check. The message is fixed; the offending text is never kept."""

    def __init__(self, category: ValidationCategory) -> None:
        super().__init__(VALIDATION_MESSAGES[category])
        self.category: ValidationCategory = category


def validate_explanation(text: str, *, allowed_ids: Collection[str]) -> Explanation:
    """Check syntax, schema and evidence membership, in that order.

    ID comparison is exact and case sensitive: `e-001` does not match `E-001`. An unknown ID
    is never dropped to make the rest valid.
    """
    if not isinstance(text, str) or not text.strip():
        raise ExplanationValidationError("empty")
    if len(text.encode("utf-8")) > MAX_RESULT_BYTES:
        raise ExplanationValidationError("too_large")
    # Errors are raised outside the `except` blocks, so the public exception has no
    # `__context__`: a Pydantic or JSON error there would quote the raw reply.
    failure: ValidationCategory | None = None
    document: object = None
    try:
        document = loads_strict(text)
    except StrictJsonError as err:
        failure = "duplicate_key" if err.reason == "duplicate_key" else "invalid_json"
    if failure is not None:
        raise ExplanationValidationError(failure)
    if not isinstance(document, dict):
        raise ExplanationValidationError("schema_invalid")
    explanation: Explanation | None = None
    try:
        explanation = Explanation.model_validate_json(text)
    except ValidationError:
        pass
    if explanation is None:
        raise ExplanationValidationError("schema_invalid")
    allowed = frozenset(allowed_ids)
    if any(evidence_id not in allowed for evidence_id in explanation.evidence_ids):
        raise ExplanationValidationError("unknown_evidence")
    return explanation


class ReasonCode(StrEnum):
    """Why an explanation was not validated. Stable values, safe to show."""

    NO_EVIDENCE = "no_evidence"
    REFUSAL = "refusal"
    INCOMPLETE = "incomplete"
    INVALID_OUTPUT = "invalid_output"
    UNKNOWN_EVIDENCE = "unknown_evidence"
    TOOL_REJECTED = "tool_rejected"
    BUDGET_EXHAUSTED = "budget_exhausted"


class ExplanationOutcome(BaseModel):
    """The result of one `explain` call that did not hit a technical failure.

    Only `validated` carries an `Explanation`. `abstained` carries a reason code and never
    any generated text. Both always carry the application's facts. `attempts` counts every
    provider invocation, including failed ones; `rejected` lists the validation category of
    each rejected complete reply, in order.
    """

    model_config = _STRICT

    status: Literal["validated", "abstained"]
    explanation: Explanation | None
    facts: tuple[EvidenceFact, ...]
    reason_code: ReasonCode | None
    prompt_version: str
    provider_kind: str
    model: str
    usage: UsageSummary
    attempts: Annotated[int, Field(ge=0)]
    repair_count: Annotated[int, Field(ge=0, le=1)]
    tool_count: Annotated[int, Field(ge=0, le=1)]
    rejected: tuple[ValidationCategory, ...] = ()

    @model_validator(mode="after")
    def _status_matches_content(self) -> ExplanationOutcome:
        if self.status == "validated" and (self.explanation is None or self.reason_code):
            raise ValueError("a validated outcome has an explanation and no reason")
        if self.status == "abstained" and (self.explanation is not None or not self.reason_code):
            raise ValueError("an abstained outcome has a reason and no explanation")
        return self


class ExplanationFailure(Exception):
    """A technical failure (outage, timeout, bad response...). Facts are unaffected.

    The message is the fixed provider error message. Counts are kept for reporting.
    """

    def __init__(
        self,
        code: ProviderErrorCode,
        *,
        attempts: int,
        usage: UsageSummary,
        repair_count: int,
        tool_count: int,
    ) -> None:
        super().__init__(str(ProviderError(code)))
        self.code: ProviderErrorCode = code
        self.attempts = attempts
        self.usage = usage
        self.repair_count = repair_count
        self.tool_count = tool_count


class ToolRejectedError(ValueError):
    """A tool request was not allowed. Nothing was dispatched."""


def lookup_evidence(context: EvidenceContext, evidence_id: str) -> EvidenceFact:
    """The one allowlisted tool: read one fact of this request's own context, by exact ID.

    It reads no file, database or network, and changes nothing.
    """
    for fact in context.facts:
        if fact.id == evidence_id:
            return fact
    raise ToolRejectedError("unknown evidence ID")


def accepted_tool_request(result: ProviderResult, context: EvidenceContext) -> ToolUseBlock:
    """Return the tool request only if it is exactly one valid `lookup_evidence` call.

    Rejected: any other block next to it, more than one request, another tool name, missing
    or extra arguments, a non-string ID or an ID outside this context.
    """
    if len(result.content) != 1 or not isinstance(result.content[0], ToolUseBlock):
        raise ToolRejectedError("exactly one tool_use block is allowed")
    block = result.content[0]
    if block.name != LOOKUP_TOOL_NAME:
        raise ToolRejectedError("unknown tool")
    if set(block.arguments) != {"evidence_id"} or not isinstance(
        block.arguments["evidence_id"], str
    ):
        raise ToolRejectedError("invalid tool arguments")
    lookup_evidence(context, block.arguments["evidence_id"])
    return block


class ExplainPolicy(BaseModel):
    """Bounds for one explanation: prompt variant, retry policy, one repair, one tool."""

    model_config = _STRICT

    variant: PromptVariant = "evidence-only-v1"
    retry: RetryPolicy = RetryPolicy()
    max_repairs: Annotated[int, Field(ge=0, le=1)] = 1
    allow_tool: bool = True
    max_tokens: Annotated[int, Field(ge=1, le=MAX_OUTPUT_TOKENS)] = MAX_OUTPUT_TOKENS


def _reason_for(category: ValidationCategory) -> ReasonCode:
    if category == "unknown_evidence":
        return ReasonCode.UNKNOWN_EVIDENCE
    return ReasonCode.INVALID_OUTPUT


def _with_tool_result(
    request: ProviderRequest, block: ToolUseBlock, fact: EvidenceFact
) -> ProviderRequest:
    """Append the assistant's tool request and the matching tool result, in order."""
    data = json.dumps({"id": fact.id, "text": fact.text}, ensure_ascii=False)
    return ProviderRequest(
        system=request.system,
        messages=(
            *request.messages,
            Message(role="assistant", content=(block,)),
            Message(role="user", content=(ToolResultBlock(tool_use_id=block.id, data=data),)),
        ),
        model=request.model,
        max_tokens=request.max_tokens,
        prompt_version=request.prompt_version,
        tools=request.tools,
    )


class _Run:
    """Mutable bookkeeping for one `explain` call. Never exposed."""

    def __init__(self, context: EvidenceContext, provider: Provider, policy: ExplainPolicy) -> None:
        self.context = context
        self.provider = provider
        self.policy = policy
        self.usages: list[Usage | None] = []
        self.repair_count = 0
        self.tool_count = 0
        self.rejected: list[ValidationCategory] = []

    def outcome(
        self,
        prompt_version: str,
        *,
        explanation: Explanation | None = None,
        reason: ReasonCode | None = None,
    ) -> ExplanationOutcome:
        return ExplanationOutcome(
            status="validated" if explanation is not None else "abstained",
            explanation=explanation,
            facts=self.context.facts,
            reason_code=reason,
            prompt_version=prompt_version,
            provider_kind=self.provider.kind,
            model=self.provider.model,
            usage=summarize_usage(self.usages),
            attempts=len(self.usages),
            repair_count=self.repair_count,
            tool_count=self.tool_count,
            rejected=tuple(self.rejected),
        )

    def failure(self, code: ProviderErrorCode) -> ExplanationFailure:
        return ExplanationFailure(
            code,
            attempts=len(self.usages),
            usage=summarize_usage(self.usages),
            repair_count=self.repair_count,
            tool_count=self.tool_count,
        )


async def explain(
    context: EvidenceContext,
    provider: Provider,
    policy: ExplainPolicy | None = None,
    *,
    sleep: Sleep = asyncio.sleep,
    clock: Clock = time.monotonic,
) -> ExplanationOutcome:
    """Ask the provider for an explanation of `context` and validate it.

    Order of decisions for every reply: the stop reason first (refusal, incomplete and
    unsupported are final, whatever the text looks like), then a tool request, then the
    three validation checks. At most one tool call and one repair are allowed, and every
    provider call (retries, tool follow-up, repair) spends one shared budget.

    Raises `ExplanationFailure` for technical failures and lets `asyncio.CancelledError`
    propagate. Cancellation, refusal, truncation and outages never trigger a repair.
    """
    policy = policy or ExplainPolicy()
    run = _Run(context, provider, policy)
    if not context.facts:
        return run.outcome(policy.variant, reason=ReasonCode.NO_EVIDENCE)

    budget = CallBudget.start(policy.retry, clock)
    request = build_prompt(
        context.facts, variant=policy.variant, model=provider.model, max_tokens=policy.max_tokens
    )
    tool_allowed = policy.allow_tool
    retry_safe = True

    while True:
        calls_before = budget.calls
        try:
            result = await call_with_retry(
                functools.partial(provider.generate, request),
                policy=policy.retry,
                budget=budget,
                retry_safe=retry_safe,
                sleep=sleep,
                clock=clock,
            )
        except BudgetExhaustedError:
            run.usages.extend([None] * (budget.calls - calls_before))
            return run.outcome(request.prompt_version, reason=ReasonCode.BUDGET_EXHAUSTED)
        except ProviderError as error:
            run.usages.extend([None] * (budget.calls - calls_before))
            raise run.failure(error.code) from None
        # Failed attempts before the success have unknown usage; the success reports its own.
        run.usages.extend([None] * (budget.calls - calls_before - 1))
        run.usages.append(result.usage)

        match result.stop_reason:
            case "refusal":
                return run.outcome(request.prompt_version, reason=ReasonCode.REFUSAL)
            case "incomplete":
                return run.outcome(request.prompt_version, reason=ReasonCode.INCOMPLETE)
            case "unsupported":
                raise run.failure("unsupported")
            case "tool_use":
                if not tool_allowed:
                    return run.outcome(request.prompt_version, reason=ReasonCode.TOOL_REJECTED)
                try:
                    block = accepted_tool_request(result, context)
                except ToolRejectedError:
                    return run.outcome(request.prompt_version, reason=ReasonCode.TOOL_REJECTED)
                fact = lookup_evidence(context, str(block.arguments["evidence_id"]))
                run.tool_count += 1
                request = _with_tool_result(request, block, fact)
                tool_allowed = False
                retry_safe = False  # never replay a call automatically after a tool ran
                continue
            case "complete":
                try:
                    explanation = validate_explanation(result.text, allowed_ids=context.ids)
                except ExplanationValidationError as err:
                    run.rejected.append(err.category)
                    if run.repair_count >= policy.max_repairs:
                        return run.outcome(request.prompt_version, reason=_reason_for(err.category))
                    run.repair_count += 1
                    request = build_repair_prompt(
                        context.facts,
                        reason=err.category,
                        model=provider.model,
                        max_tokens=policy.max_tokens,
                    )
                    tool_allowed = False
                    retry_safe = run.tool_count == 0
                    continue
                return run.outcome(request.prompt_version, explanation=explanation)
            case _:  # pragma: no cover - StopReason is a closed set
                raise run.failure("unsupported")


class LedgerFact(BaseModel):
    """One record of `ledger_facts.json`. `value` is the checked number, when there is one."""

    model_config = _STRICT

    id: EvidenceId
    kind: Annotated[str, StringConstraints(pattern=r"^[a-z_]{1,40}$")]
    value: Annotated[str, StringConstraints(min_length=1, max_length=40)] | None
    text: ShortText


class LedgerFactsFile(BaseModel):
    model_config = _STRICT

    version: Literal["ledger-facts-v1"]
    provenance: Literal["synthetic_lab_fixture"]
    source: ShortText
    facts: Annotated[tuple[LedgerFact, ...], Field(min_length=1, max_length=MAX_EVIDENCE_FACTS)]


def load_ledger_facts(path: Path) -> dict[str, EvidenceFact]:
    """Load the committed synthetic facts, keyed by ID in file order."""
    parsed = load_json_model(path, LedgerFactsFile)
    facts: dict[str, EvidenceFact] = {}
    for record in parsed.facts:
        if record.id in facts:
            raise FixtureError(f"{path}: duplicate evidence id {record.id!r}")
        facts[record.id] = EvidenceFact(id=record.id, text=record.text)
    return facts


def context_for(facts: dict[str, EvidenceFact], ids: Sequence[str]) -> EvidenceContext:
    """Build a context from known fact IDs, in the given order. Unknown IDs are an error."""
    missing = [evidence_id for evidence_id in ids if evidence_id not in facts]
    if missing:
        raise KeyError("unknown evidence id")
    return EvidenceContext(facts=tuple(facts[evidence_id] for evidence_id in ids))
