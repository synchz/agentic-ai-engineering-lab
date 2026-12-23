"""Strict request models and the typed response envelope.

Every successful response is {"ok": true, "data": ...}. Every error response, including
request validation errors, is {"ok": false, "error": {"code", "message", "details"}}.
"""

from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

IMPORT_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"
TRANSACTION_ID_MAX_LENGTH = 128
# An imported transaction id must fit in one URL path segment of
# GET /transactions/{transaction_id}, so only letters, digits, "-" and "_" are allowed.
TRANSACTION_ID_PATTERN = r"^[A-Za-z0-9_-]+$"
MERCHANT_NAME_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9 &.'-]{0,99}$"

_STRICT = ConfigDict(strict=True, extra="forbid", frozen=True)


class ImportRequest(BaseModel):
    """A synthetic CSV payload sent as text. File paths are never accepted."""

    model_config = _STRICT

    import_id: Annotated[
        str,
        Field(
            pattern=IMPORT_ID_PATTERN,
            description="Client chosen idempotency key, 1 to 64 characters.",
        ),
    ]
    csv_text: Annotated[
        str,
        Field(description="CSV text with the Week 01 header and one transaction per row."),
    ]


class HealthData(BaseModel):
    model_config = _STRICT

    status: Literal["ok"]


class ImportData(BaseModel):
    model_config = _STRICT

    import_id: str
    fingerprint: Annotated[str, Field(description="sha256 hex digest of the canonical payload")]
    transaction_count: int
    transaction_ids: list[str]


class TransactionData(BaseModel):
    model_config = _STRICT

    transaction_id: str
    import_id: str
    account_id: str
    posted_date: date
    amount: Annotated[str, Field(description="Exact decimal amount as text, never a float")]
    currency: str
    merchant: str
    reference: str | None
    source_row: int


class MerchantData(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    name: Annotated[str, Field(min_length=1, max_length=100)]
    category: Annotated[str, Field(min_length=1, max_length=100)]
    country: Annotated[str, Field(pattern=r"^[A-Z]{2}$")]


class SuccessEnvelope[DataT](BaseModel):
    model_config = _STRICT

    ok: Literal[True] = True
    data: DataT


class ErrorDetail(BaseModel):
    """One problem. row is the 1-based CSV data row when the problem belongs to a row."""

    model_config = _STRICT

    row: int | None = None
    field: str | None = None
    reason: str


class ErrorBody(BaseModel):
    model_config = _STRICT

    code: str
    message: str
    details: list[ErrorDetail] = Field(default_factory=list)


class ErrorEnvelope(BaseModel):
    model_config = _STRICT

    ok: Literal[False] = False
    error: ErrorBody


# Week 04: POST /explain. The request names a committed synthetic case and nothing else.

EXPLAIN_CASE_ID_PATTERN = r"^[a-z0-9][a-z0-9-]{0,39}$"


class ExplainRequest(BaseModel):
    """Only a case ID. Facts, prompts, tools, providers, models and keys are never accepted."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        json_schema_extra={"examples": [{"case_id": "valid"}, {"case_id": "refusal"}]},
    )

    case_id: Annotated[
        str,
        Field(
            pattern=EXPLAIN_CASE_ID_PATTERN,
            description="ID of a committed synthetic case, such as 'valid' or 'outage'.",
        ),
    ]


class FactData(BaseModel):
    """A fact computed by application code. Always authoritative, never generated."""

    model_config = _STRICT

    id: str
    text: str


class ExplanationData(BaseModel):
    """A generated explanation that passed schema and evidence membership checks only."""

    model_config = _STRICT

    summary: str
    findings: list[str]
    evidence_ids: list[str]
    caveats: list[str]


class UsageData(BaseModel):
    """Token usage summed over every provider call. Mock counts are hand-written labels."""

    model_config = _STRICT

    source: Literal["mock", "provider", "mixed", "none"]
    provider_calls: int
    input_tokens: int | None
    output_tokens: int | None
    usage_complete: bool


class ExplainData(BaseModel):
    """The outcome of one explanation request.

    `validated` means the reply matched the schema and cited only supplied evidence IDs. It
    does not mean the sentences are true. `abstained` never carries generated text.
    """

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        json_schema_extra={
            "examples": [
                {
                    "status": "validated",
                    "case_id": "valid",
                    "facts": [
                        {
                            "id": "E-001",
                            "text": "The synthetic import accepted 7 transaction records "
                            "and rejected 5 rows.",
                        }
                    ],
                    "explanation": {
                        "summary": "The imported records are available for review.",
                        "findings": ["The categorization fact is available."],
                        "evidence_ids": ["E-001", "E-002"],
                        "caveats": [],
                    },
                    "reason": None,
                    "validation_scope": "schema_and_evidence_membership",
                    "provider_kind": "mock",
                    "model": "mock-v1",
                    "prompt_version": "evidence-only-v1",
                    "usage": {
                        "source": "mock",
                        "provider_calls": 1,
                        "input_tokens": 120,
                        "output_tokens": 40,
                        "usage_complete": True,
                    },
                    "attempts": 1,
                    "repair_count": 0,
                    "tool_count": 0,
                }
            ]
        },
    )

    status: Literal["validated", "abstained"]
    case_id: str
    facts: list[FactData]
    explanation: ExplanationData | None
    reason: str | None
    validation_scope: Literal["schema_and_evidence_membership"] = "schema_and_evidence_membership"
    provider_kind: str
    model: str
    prompt_version: str
    usage: UsageData
    attempts: int
    repair_count: int
    tool_count: int
