from __future__ import annotations

import socket
from collections.abc import Iterator

import pytest
from week06_support import POLICY_DIR, embedder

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
