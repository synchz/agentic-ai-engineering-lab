from __future__ import annotations

import socket
from collections.abc import Iterator
from pathlib import Path

import pytest
from week05_support import POLICY_DIR


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Every Week 05 test fails if anything tries to open a network connection."""

    def blocked(*args: object, **kwargs: object) -> None:
        raise AssertionError("network access attempted in a Week 05 test")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)
    yield


@pytest.fixture
def policy_dir() -> Path:
    """The committed Week 05 policy fixtures folder."""
    return POLICY_DIR
