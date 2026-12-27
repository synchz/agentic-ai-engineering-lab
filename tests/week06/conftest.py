from __future__ import annotations

import socket
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from week06_support import API_KEY, POLICY_DIR, embedder

from agentic_ai_lab.api.main import create_app
from agentic_ai_lab.api.settings import Settings
from agentic_ai_lab.rag.embeddings import FixedVectorEmbedder
from agentic_ai_lab.rag.ingestion import DocumentIndex
from agentic_ai_lab.rag.retrieval import RetrievalService, load_policy_index
from agentic_ai_lab.rag.vector_store import InMemoryVectorStore


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Every Week 06 test fails if Python code tries to open a network connection.

    Connecting is blocked rather than creating sockets, because the asyncio event loop
    creates a local socket pair for its own wake-ups.
    """

    def blocked(*args: object, **kwargs: object) -> None:
        raise AssertionError("network access attempted in a Week 06 test")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    yield


@pytest.fixture(scope="session")
def fixed() -> FixedVectorEmbedder:
    return embedder()


@pytest.fixture
def index() -> DocumentIndex:
    return load_policy_index(POLICY_DIR)


@pytest.fixture
def service(index: DocumentIndex, fixed: FixedVectorEmbedder) -> RetrievalService:
    built = RetrievalService(index, InMemoryVectorStore(fixed.spec), fixed)
    built.sync()
    return built


@pytest.fixture
def make_client(tmp_path: Path) -> Iterator[Callable[..., TestClient]]:
    clients: list[TestClient] = []

    def factory(**app_options: Any) -> TestClient:
        def merchant(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200, json={"name": "Corner Grocer", "category": "groceries", "country": "GB"}
            )

        settings = Settings(
            db_path=tmp_path / f"lab-{len(clients)}.sqlite3",
            api_key=API_KEY,
            merchant_service_url="http://merchants.test",
            upstream_retry_delay_s=0.0,
        )
        app = create_app(settings, merchant_transport=httpx.MockTransport(merchant), **app_options)
        client = TestClient(app, raise_server_exceptions=False)
        client.__enter__()
        clients.append(client)
        return client

    yield factory
    for client in clients:
        client.__exit__(None, None, None)
