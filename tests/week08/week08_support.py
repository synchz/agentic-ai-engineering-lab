"""Shared helpers for the Week 08 tests. Every document and case is synthetic and fictional."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from agentic_ai_lab.evaluation.dataset import (
    DEFAULT_DATASET_PATH,
    EvaluationCase,
    FrozenDataset,
)
from agentic_ai_lab.evaluation.rag_runner import EvaluationHarness
from agentic_ai_lab.models.mock_provider import MockProvider, MockScenario, scenario
from agentic_ai_lab.models.provider import Provider
from agentic_ai_lab.rag.access import visible_chunks
from agentic_ai_lab.rag.answer import GroundedAnswerService
from agentic_ai_lab.rag.identity import SIMULATED_PRINCIPALS
from agentic_ai_lab.rag.ingestion import DocumentIndex

REPO_ROOT = Path(__file__).resolve().parents[2]
RAG_DIR = REPO_ROOT / "fixtures" / "rag"
TELLER_A = SIMULATED_PRINCIPALS["teller-a"]
PAYMENTS_A = SIMULATED_PRINCIPALS["payments-a"]
TELLER_B = SIMULATED_PRINCIPALS["teller-b"]


def cid(tenant: str, policy: str, ordinal: int, version: int = 1) -> str:
    return f"tenant-{tenant}/policy-{policy}/v{version}/structural-400/{ordinal:04d}"


def raw_cases(path: Path = DEFAULT_DATASET_PATH) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write_cases(path: Path, cases: Sequence[Mapping[str, Any]]) -> Path:
    text = "".join(json.dumps(case, ensure_ascii=False) + "\n" for case in cases)
    path.write_text(text, encoding="utf-8")
    return path


def case_from(data: Mapping[str, Any]) -> EvaluationCase:
    return EvaluationCase.model_validate_json(json.dumps(data))


def hidden_chunk_ids(index: DocumentIndex, principal: str) -> set[str]:
    visible = {c.chunk_id for c in visible_chunks(index, SIMULATED_PRINCIPALS[principal])}
    return {c.chunk_id for r in index.records() for c in r.chunks} - visible


def hidden_documents(index: DocumentIndex, principal: str) -> set[str]:
    visible = {c.document_key for c in visible_chunks(index, SIMULATED_PRINCIPALS[principal])}
    return {r.document.key for r in index.records()} - visible


def reply(answer: str, citations: Sequence[tuple[str, str]]) -> dict[str, Any]:
    return {
        "abstained": False,
        "answer": answer,
        "citations": [{"chunk_id": c, "quote": q} for c, q in citations],
    }


def scripted(document: Mapping[str, Any]) -> MockScenario:
    step = {
        "kind": "result",
        "content": [{"type": "text", "text": json.dumps(document)}],
        "stop_reason": "complete",
        "usage": {"input_tokens": None, "output_tokens": None, "source": "mock"},
    }
    return scenario("test-week08", [step])


def with_provider(harness: EvaluationHarness, factory: Any) -> EvaluationHarness:
    """The same harness and retriever, with another provider factory."""
    service = harness.service
    return EvaluationHarness(
        dataset=harness.dataset,
        service=GroundedAnswerService(
            retriever=service.retriever,
            scripts=service.scripts,
            reranker=service.reranker,
            provider_factory=factory,
        ),
        principals=harness.principals,
        gate=harness.gate,
        gate_sha256=harness.gate_sha256,
        digests=harness.digests,
    )


def always(document: Mapping[str, Any]) -> Any:
    """A provider factory that always plays one fixed reply."""
    fixed = scripted(document)

    def factory(_: MockScenario) -> Provider:
        return MockProvider(fixed)

    return factory


def dataset_copy(dataset: FrozenDataset, cases: Sequence[EvaluationCase]) -> FrozenDataset:
    return FrozenDataset(
        cases=tuple(cases),
        manifest=dataset.manifest,
        dataset_sha256=dataset.dataset_sha256,
        index=dataset.index,
    )
