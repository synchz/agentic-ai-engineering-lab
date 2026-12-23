"""Application factory and the module level app used by uvicorn.

Importing this module reads environment variables only. The database file is created, the
HTTP client is opened and the Week 04 fixtures are read in the lifespan handler, never at
import time.
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI

from agentic_ai_lab import __version__
from agentic_ai_lab.api.errors import install_error_handlers
from agentic_ai_lab.api.llm_routes import ExplainService, llm_router
from agentic_ai_lab.api.repository import SqliteTransactionRepository
from agentic_ai_lab.api.routes import router
from agentic_ai_lab.api.settings import Settings
from agentic_ai_lab.api.upstream import MerchantClient
from agentic_ai_lab.models.strict_json import FixtureError

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings,
    *,
    merchant_transport: httpx.AsyncBaseTransport | None = None,
    enable_explain: bool = False,
    explain_service: ExplainService | None = None,
) -> FastAPI:
    """Build the API. merchant_transport lets tests and the demo replace the network.

    Week 04: `enable_explain=True` (or passing `explain_service`) adds the local, mock-only
    `POST /explain` route. It is off by default so Week 02 callers get exactly the Week 02
    API and OpenAPI document. Without an injected service, the committed fixtures are loaded
    in the lifespan handler; if they are invalid, `/explain` answers 503 and every other
    route keeps working.
    """
    explain_enabled = enable_explain or explain_service is not None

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
    return app


def _load_explain_service() -> ExplainService | None:
    try:
        return ExplainService.from_fixtures()
    except FixtureError:
        logger.error("explain fixtures could not be loaded; /explain is disabled")
        return None


app = create_app(Settings.from_env(), enable_explain=True)
