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
