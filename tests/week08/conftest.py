from __future__ import annotations

import socket
from collections.abc import Iterator

import pytest

from agentic_ai_lab.evaluation.dataset import FrozenDataset, load_frozen_dataset
from agentic_ai_lab.evaluation.rag_runner import (
    BASELINE_CONFIG,
    CANDIDATE_CONFIG,
    EvaluationHarness,
    EvaluationRun,
    build_harness,
)
from agentic_ai_lab.rag.identity import SIMULATED_PRINCIPALS


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Every Week 08 test fails if Python code tries to open a network connection.

    Connecting is blocked rather than creating sockets, because the asyncio event loop
    creates a local socket pair for its own wake-ups. No provider key is visible either.
    """

    def blocked(*args: object, **kwargs: object) -> None:
        raise AssertionError("network access attempted in a Week 08 test")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    yield


@pytest.fixture(scope="session")
def dataset() -> FrozenDataset:
    return load_frozen_dataset(SIMULATED_PRINCIPALS)


@pytest.fixture(scope="session")
def harness(dataset: FrozenDataset) -> EvaluationHarness:
    return build_harness(SIMULATED_PRINCIPALS, dataset)


@pytest.fixture(scope="session")
def holdout_runs(harness: EvaluationHarness) -> tuple[EvaluationRun, EvaluationRun]:
    baseline, _ = harness.run("holdout", BASELINE_CONFIG)
    candidate, _ = harness.run("holdout", CANDIDATE_CONFIG)
    return baseline, candidate


@pytest.fixture(scope="session")
def dev_runs(harness: EvaluationHarness) -> tuple[EvaluationRun, EvaluationRun]:
    baseline, _ = harness.run("development", BASELINE_CONFIG)
    candidate, _ = harness.run("development", CANDIDATE_CONFIG)
    return baseline, candidate
