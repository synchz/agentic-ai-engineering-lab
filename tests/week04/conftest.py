from __future__ import annotations

import socket
from collections.abc import Iterator
from pathlib import Path

import pytest
from week04_support import FIXTURE_DIR


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Every Week 04 test fails if anything tries to open a network connection.

    Connecting is blocked rather than creating sockets, because the asyncio event loop
    creates a local socket pair for its own wake-ups.
    """

    def blocked(*args: object, **kwargs: object) -> None:
        raise AssertionError("network access attempted in a Week 04 test")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    yield


@pytest.fixture
def fixture_dir() -> Path:
    """The committed Week 04 fixtures folder."""
    return FIXTURE_DIR
