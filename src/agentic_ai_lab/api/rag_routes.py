"""Week 06 D03: POST /retrieve, local scoped dense retrieval over synthetic policies.

The request carries only `query` and `top_k`. The principal is fixed when the server is
built (`create_app(..., retrieve_principal="teller-a")`) and mapped to an `AccessScope` by
the server-owned `SIMULATED_PRINCIPALS` directory. Tenant IDs, access labels, grants, the
threshold and the embedding model can never be set by the body (extra fields are rejected),
by a query string or by a header.

This is a local teaching route with a SIMULATED identity, not production authentication. It
serves synthetic data only and must not be exposed publicly. The response holds chunk and
source IDs, cosine scores and safe metadata: never chunk text, vectors or anything about
documents outside the scope. There is no generation in Week 06.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator

from agentic_ai_lab.api.errors import ApiError
from agentic_ai_lab.api.schemas import ErrorEnvelope, SuccessEnvelope
from agentic_ai_lab.rag.access import MAX_TOP_K, AccessScope
from agentic_ai_lab.rag.embeddings import MAX_QUERY_CHARS, InvalidQueryError
from agentic_ai_lab.rag.identity import (
    RequestContext,
    ScopeDeniedError,
    resolve_request_context,
)
from agentic_ai_lab.rag.retrieval import (
    DEFAULT_TOP_K,
    RetrievalResult,
    RetrievalService,
    RetrievalUnavailableError,
    build_fixture_service,
)

logger = logging.getLogger(__name__)


def unavailable() -> ApiError:
    """One generic 503 for every unavailable reason (stale, not synced, backend error)."""
    return ApiError(503, "retrieval_unavailable", "the retrieval index is not available")


def denied() -> ApiError:
    """One generic 403 for a missing or unknown server principal."""
    return ApiError(403, "retrieval_scope_denied", "no trusted retrieval scope is configured")


class RetrieveRequest(BaseModel):
    """A query and an optional top_k. Nothing else is accepted."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        json_schema_extra={
            "examples": [{"query": "card dispute window calendar days", "top_k": 3}]
        },
    )

    query: Annotated[
        str,
        Field(
            min_length=1,
            max_length=MAX_QUERY_CHARS,
            description="Non-blank text, at most 500 characters.",
        ),
    ]
    top_k: Annotated[int, Field(ge=1, le=MAX_TOP_K, description="1 to 10, default 3.")] = (
        DEFAULT_TOP_K
    )

    @field_validator("query")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query must not be blank")
        return value


def get_retrieval_service(request: Request) -> RetrievalService:
    service: RetrievalService | None = getattr(request.app.state, "retrieval_service", None)
    if service is None:
        raise unavailable()
    return service


def get_request_context(request: Request) -> RequestContext:
    """The trusted context from server state only; the request itself is never read."""
    directory: Mapping[str, AccessScope] | None = getattr(
        request.app.state, "principal_directory", None
    )
    principal_id: str | None = getattr(request.app.state, "retrieve_principal", None)
    if directory is None:
        raise denied()
    try:
        return resolve_request_context(principal_id, directory)
    except ScopeDeniedError:
        logger.info("retrieve denied: no trusted scope for the configured principal")
        raise denied() from None


def load_retrieval_service() -> RetrievalService | None:
    """The default offline service, or None (and a log line) when the fixtures are broken."""
    try:
        return build_fixture_service()
    except Exception as err:
        logger.error(
            "retrieval fixtures could not be loaded (%s); /retrieve is unavailable",
            type(err).__name__,
        )
        return None


def _errors(*codes: int) -> dict[int | str, dict[str, Any]]:
    return {code: {"model": ErrorEnvelope} for code in codes}


rag_router = APIRouter()


@rag_router.post(
    "/retrieve",
    response_model=SuccessEnvelope[RetrievalResult],
    responses=_errors(403, 422, 500, 503),
    summary="Scoped dense retrieval over synthetic policies (local simulated principal)",
)
def retrieve_endpoint(
    body: RetrieveRequest,
    service: Annotated[RetrievalService, Depends(get_retrieval_service)],
    context: Annotated[RequestContext, Depends(get_request_context)],
) -> SuccessEnvelope[RetrievalResult]:
    """IDs, cosine scores and metadata only. `no_evidence` is a successful empty result."""
    try:
        result = service.retrieve(body.query, context.scope, body.top_k)
    except InvalidQueryError as err:
        raise ApiError(422, "validation_error", "request validation failed") from err
    except RetrievalUnavailableError as err:
        logger.warning("retrieve unavailable: reason=%s", err.reason)
        raise unavailable() from None
    return SuccessEnvelope(data=result)
