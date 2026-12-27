"""Week 06 D03: POST /retrieve, and Week 07 D06: POST /answer, over synthetic policies.

The request carries only `query` and `top_k`. The principal is fixed when the server is
built (`create_app(..., retrieve_principal="teller-a")`) and mapped to an `AccessScope` by
the server-owned `SIMULATED_PRINCIPALS` directory. Tenant IDs, access labels, grants, the
threshold and the embedding model can never be set by the body (extra fields are rejected),
by a query string or by a header.

This is a local teaching route with a SIMULATED identity, not production authentication. It
serves synthetic data only and must not be exposed publicly. The response holds chunk and
source IDs, cosine scores and safe metadata: never chunk text, vectors or anything about
documents outside the scope. There is no generation in Week 06.

Week 07 adds the opt-in `POST /answer` (a separate router, registered only when enabled).
It takes only `query` and a bounded `top_k`, uses the same server-side principal, runs
hybrid retrieval, the SIMULATED fixture reranker, character-budget context packing and the
Week 04 scripted mock provider, and returns an answer with validated citations or an
explicit abstention. Unavailable retrieval, reranking, packing or stale evidence map to the
generic 503; provider failures use the Week 04 mapping; invalid model output is a 200
abstention with a reason code. `/retrieve` is unchanged.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator

from agentic_ai_lab.api.errors import ApiError
from agentic_ai_lab.api.llm_routes import failure_to_api_error
from agentic_ai_lab.api.schemas import ErrorEnvelope, SuccessEnvelope
from agentic_ai_lab.rag.access import MAX_TOP_K, AccessScope
from agentic_ai_lab.rag.answer import (
    AnswerFailure,
    AnswerRun,
    AnswerScripts,
    Citation,
    GroundedAnswerService,
    RetrievalTrace,
    StaleEvidenceError,
)
from agentic_ai_lab.rag.context import ContextError
from agentic_ai_lab.rag.embeddings import MAX_QUERY_CHARS, InvalidQueryError
from agentic_ai_lab.rag.hybrid import HybridRetriever, HybridUnavailableError
from agentic_ai_lab.rag.identity import (
    RequestContext,
    ScopeDeniedError,
    resolve_request_context,
)
from agentic_ai_lab.rag.reranking import FixtureReranker, MMRVectorError, RerankError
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


# --- Week 07: POST /answer --------------------------------------------------------------

MAX_ANSWER_TOP_K = 5


class AnswerRequest(BaseModel):
    """A question and an optional top_k. Nothing else is accepted: no principal, tenant,
    label, allowlist, model, provider, prompt, evidence or citation can be sent."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        json_schema_extra={"examples": [{"query": "card dispute window calendar days"}]},
    )

    query: Annotated[
        str,
        Field(
            min_length=1,
            max_length=MAX_QUERY_CHARS,
            description="Non-blank text, at most 500 characters.",
        ),
    ]
    top_k: Annotated[
        int, Field(ge=1, le=MAX_ANSWER_TOP_K, description="Evidence chunks, 1 to 5, default 3.")
    ] = DEFAULT_TOP_K

    @field_validator("query")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query must not be blank")
        return value


class AnswerContextData(BaseModel):
    """The packed evidence of this request, as IDs and counts only."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    excerpt_chunk_ids: list[str]
    character_budget: int
    characters_used: int
    budget_unit: Literal["characters"]
    truncated_excerpts: int


class AnswerGenerationData(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    mode: Literal["scripted_mock", "provider"]
    provider_kind: str
    model: str
    prompt_version: str
    schema_version: str
    scenario: str | None
    attempts: int


class AnswerData(BaseModel):
    """`abstained=false` only when every citation resolved to retrieved, authorized,
    current evidence with an exact quote. An abstention has no answer and no citations."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    abstained: bool
    answer: str
    citations: list[Citation]
    reason: str | None
    retrieval: RetrievalTrace
    context: AnswerContextData
    generation: AnswerGenerationData


def to_answer_data(run: AnswerRun) -> AnswerData:
    outcome = run.outcome
    packed = run.context
    return AnswerData(
        abstained=outcome.abstained,
        answer=outcome.answer,
        citations=list(outcome.citations),
        reason=outcome.reason,
        retrieval=run.retrieval,
        context=AnswerContextData(
            excerpt_chunk_ids=list(packed.chunk_ids),
            character_budget=packed.character_budget,
            characters_used=packed.characters_used,
            budget_unit=packed.budget_unit,
            truncated_excerpts=packed.truncated_excerpts,
        ),
        generation=AnswerGenerationData(
            mode="scripted_mock" if outcome.provider_kind == "mock" else "provider",
            provider_kind=outcome.provider_kind,
            model=outcome.model,
            prompt_version=outcome.prompt_version,
            schema_version=outcome.schema_version,
            scenario=outcome.scenario,
            attempts=outcome.attempts,
        ),
    )


def get_answer_service(request: Request) -> GroundedAnswerService:
    service: GroundedAnswerService | None = getattr(request.app.state, "answer_service", None)
    if service is None:
        raise unavailable()
    return service


def load_answer_service() -> GroundedAnswerService | None:
    """The default offline answer service (Week 06 retrieval, BM25, the simulated reranker
    and the scripted mock answers), or None (and a log line) when a fixture is broken."""
    try:
        return GroundedAnswerService(
            retriever=HybridRetriever(build_fixture_service()),
            scripts=AnswerScripts.from_fixture(),
            reranker=FixtureReranker.from_fixture(),
        )
    except Exception as err:
        logger.error(
            "answer fixtures could not be loaded (%s); /answer is unavailable",
            type(err).__name__,
        )
        return None


answer_router = APIRouter()


@answer_router.post(
    "/answer",
    response_model=SuccessEnvelope[AnswerData],
    responses=_errors(403, 422, 500, 502, 503, 504),
    summary="Grounded answer over synthetic policies (scripted mock, simulated reranker)",
)
async def answer_endpoint(
    body: AnswerRequest,
    service: Annotated[GroundedAnswerService, Depends(get_answer_service)],
    context: Annotated[RequestContext, Depends(get_request_context)],
) -> SuccessEnvelope[AnswerData]:
    """Local and mock-only. 200 with `abstained=true` is a safe outcome, not an answer."""
    config = service.config.model_copy(update={"top_k": body.top_k})
    try:
        run = await service.answer(body.query, context, config)
    except InvalidQueryError as err:
        raise ApiError(422, "validation_error", "request validation failed") from err
    except (
        HybridUnavailableError,
        RerankError,
        MMRVectorError,
        ContextError,
        StaleEvidenceError,
    ) as err:
        logger.warning("answer unavailable: stage=%s", type(err).__name__)
        raise unavailable() from None
    except AnswerFailure as failure:
        logger.info("answer provider failure: code=%s", failure.code)
        raise failure_to_api_error(failure.code) from None
    return SuccessEnvelope(data=to_answer_data(run))
