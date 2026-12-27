"""Application factory and the module level app used by uvicorn.

Importing this module reads environment variables only. The database file is created, the
HTTP client is opened and the Week 04, Week 06 and Week 07 fixtures are read in the lifespan
handler, never at import time.
"""

import logging
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI

from agentic_ai_lab import __version__
from agentic_ai_lab.api.errors import install_error_handlers
from agentic_ai_lab.api.llm_routes import ExplainService, llm_router
from agentic_ai_lab.api.rag_routes import (
    answer_router,
    load_answer_service,
    load_retrieval_service,
    rag_router,
)
from agentic_ai_lab.api.repository import SqliteTransactionRepository
from agentic_ai_lab.api.routes import router
from agentic_ai_lab.api.settings import Settings
from agentic_ai_lab.api.upstream import MerchantClient
from agentic_ai_lab.models.strict_json import FixtureError
from agentic_ai_lab.rag.access import AccessScope
from agentic_ai_lab.rag.answer import GroundedAnswerService
from agentic_ai_lab.rag.identity import DEFAULT_PRINCIPAL, SIMULATED_PRINCIPALS
from agentic_ai_lab.rag.retrieval import RetrievalService

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings,
    *,
    merchant_transport: httpx.AsyncBaseTransport | None = None,
    enable_explain: bool = False,
    explain_service: ExplainService | None = None,
    enable_retrieve: bool = False,
    retrieval_service: RetrievalService | None = None,
    retrieve_principal: str | None = DEFAULT_PRINCIPAL,
    principal_directory: Mapping[str, AccessScope] | None = None,
    enable_answer: bool = False,
    answer_service: GroundedAnswerService | None = None,
) -> FastAPI:
    """Build the API. merchant_transport lets tests and the demo replace the network.

    Week 04: `enable_explain=True` (or passing `explain_service`) adds the local, mock-only
    `POST /explain` route. It is off by default so Week 02 callers get exactly the Week 02
    API and OpenAPI document. Without an injected service, the committed fixtures are loaded
    in the lifespan handler; if they are invalid, `/explain` answers 503 and every other
    route keeps working.

    Week 06: `enable_retrieve=True` (or passing `retrieval_service`) adds the local
    `POST /retrieve` route, also off by default. The caller's scope is never read from a
    request: `retrieve_principal` names one server-side principal (a local simulation, not
    real authentication) and `principal_directory` (default `SIMULATED_PRINCIPALS`) maps it
    to permitted tenants and access labels. An unknown or None principal gets 403. Without
    an injected service, the Week 05 policies and the fixed vectors are loaded and synced in
    the lifespan handler; if that fails, `/retrieve` answers 503 and every other route keeps
    working.

    Week 07: `enable_answer=True` (or passing `answer_service`) adds the local `POST /answer`
    route, also off by default, so the default API and OpenAPI document are unchanged. It
    uses the same server-side `retrieve_principal` and `principal_directory` as
    `/retrieve`; the request can never choose them. Without an injected service, the Week 05
    policies, the fixed vectors, the simulated reranker scores and the scripted mock answers
    are loaded in the lifespan handler; if that fails, `/answer` answers 503 and every other
    route keeps working. `/retrieve` is registered only when it is enabled itself.
    """
    explain_enabled = enable_explain or explain_service is not None
    retrieve_enabled = enable_retrieve or retrieval_service is not None
    answer_enabled = enable_answer or answer_service is not None
    directory = SIMULATED_PRINCIPALS if principal_directory is None else principal_directory

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        repository = SqliteTransactionRepository(settings.db_path)
        repository.initialize()
        async with MerchantClient(
            settings.merchant_service_url,
            connect_timeout_s=settings.upstream_connect_timeout_s,
            read_timeout_s=settings.upstream_read_timeout_s,
            max_attempts=settings.upstream_max_attempts,
            retry_delay_s=settings.upstream_retry_delay_s,
            transport=merchant_transport,
        ) as merchant_client:
            app.state.settings = settings
            app.state.repository = repository
            app.state.merchant_client = merchant_client
            if explain_enabled:
                app.state.explain_service = explain_service or _load_explain_service()
            if retrieve_enabled:
                app.state.retrieve_principal = retrieve_principal
                app.state.principal_directory = directory
                app.state.retrieval_service = retrieval_service or load_retrieval_service()
            if answer_enabled:
                app.state.retrieve_principal = retrieve_principal
                app.state.principal_directory = directory
                app.state.answer_service = answer_service or load_answer_service()
            yield

    app = FastAPI(
        title="Agentic AI Lab: transactions and explain API",
        version=__version__,
        description=(
            "Local API over synthetic transactions (Week 02), with an optional mock-only "
            "POST /explain route (Week 04) when enabled. Every error uses the error envelope."
        ),
        lifespan=lifespan,
    )
    install_error_handlers(app)
    app.include_router(router)
    if explain_enabled:
        app.include_router(llm_router)
    if retrieve_enabled:
        app.include_router(rag_router)
    if answer_enabled:
        app.include_router(answer_router)
    return app


def _load_explain_service() -> ExplainService | None:
    try:
        return ExplainService.from_fixtures()
    except FixtureError:
        logger.error("explain fixtures could not be loaded; /explain is disabled")
        return None


app = create_app(Settings.from_env(), enable_explain=True)
