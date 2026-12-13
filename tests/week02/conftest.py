from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from week02_support import make_settings, merchant_ok

from agentic_ai_lab.api.main import create_app

ClientFactory = Callable[..., TestClient]


@pytest.fixture
def make_client(tmp_path: Path) -> Iterator[ClientFactory]:
    """Build TestClients with the lifespan started. Extra keyword arguments go to Settings."""
    clients: list[TestClient] = []

    def factory(
        handler: Callable[[httpx.Request], httpx.Response] = merchant_ok, **overrides: object
    ) -> TestClient:
        settings = make_settings(tmp_path, **overrides)
        app = create_app(settings, merchant_transport=httpx.MockTransport(handler))
        client = TestClient(app)
        client.__enter__()
        clients.append(client)
        return client

    yield factory
    for client in clients:
        client.__exit__(None, None, None)


@pytest.fixture
def client(make_client: ClientFactory) -> TestClient:
    return make_client()
