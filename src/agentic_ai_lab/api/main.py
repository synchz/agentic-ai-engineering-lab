"""Application factory and the module level app used by uvicorn.

Importing this module reads environment variables only. The database file is created and
the HTTP client is opened in the lifespan handler, never at import time.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI

from agentic_ai_lab import __version__
from agentic_ai_lab.api.errors import install_error_handlers
from agentic_ai_lab.api.repository import SqliteTransactionRepository
from agentic_ai_lab.api.routes import router
from agentic_ai_lab.api.settings import Settings
from agentic_ai_lab.api.upstream import MerchantClient


def create_app(
    settings: Settings, *, merchant_transport: httpx.AsyncBaseTransport | None = None
) -> FastAPI:
    """Build the API. merchant_transport lets tests and the demo replace the network."""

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
            yield

    app = FastAPI(
        title="Agentic AI Lab: Week 02 transactions API",
        version=__version__,
        description="Local API over synthetic transactions. Every error uses the error envelope.",
        lifespan=lifespan,
    )
    install_error_handlers(app)
    app.include_router(router)
    return app


app = create_app(Settings.from_env())
