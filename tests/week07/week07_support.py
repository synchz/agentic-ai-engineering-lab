"""Shared helpers for the Week 07 tests. Every document is synthetic and fictional."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Coroutine, Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

from agentic_ai_lab.models.mock_provider import MockProvider, MockScenario, scenario
from agentic_ai_lab.models.provider import Provider
from agentic_ai_lab.rag.access import AccessScope
from agentic_ai_lab.rag.answer import AnswerScripts, GroundedAnswerService, PipelineConfig
from agentic_ai_lab.rag.documents import (
    ManifestEntry,
    PolicyManifest,
    load_manifest,
    make_source_uri,
    sha256_digest,
)
from agentic_ai_lab.rag.embeddings import FixedVectorEmbedder
from agentic_ai_lab.rag.hybrid import HybridRetriever
from agentic_ai_lab.rag.identity import SIMULATED_PRINCIPALS, RequestContext
from agentic_ai_lab.rag.ingestion import DocumentIndex
from agentic_ai_lab.rag.reranking import FixtureReranker
from agentic_ai_lab.rag.retrieval import RetrievalService
from agentic_ai_lab.rag.vector_store import InMemoryVectorStore

REPO_ROOT = Path(__file__).resolve().parents[2]
POLICY_DIR = REPO_ROOT / "fixtures" / "synthetic" / "policies"
RAG_DIR = REPO_ROOT / "fixtures" / "rag"
API_KEY = "week07-test-key-not-secret"

TELLER_A = SIMULATED_PRINCIPALS["teller-a"]
PAYMENTS_A = SIMULATED_PRINCIPALS["payments-a"]
TELLER_B = SIMULATED_PRINCIPALS["teller-b"]
TELLER_C = AccessScope(
    principal_id="teller-c", tenant_ids=("tenant-c",), access_labels=("internal",)
)
"""A test-only scope for the test-only tenant-c copy; never part of the server directory."""
AUDIT_AC = AccessScope(
    principal_id="audit-ac", tenant_ids=("tenant-a", "tenant-c"), access_labels=("internal",)
)
"""A test-only scope that sees both twin tenants, to test ties and duplicate text."""

DISPUTE_QUERY = "card dispute window calendar days"
WIRE_QUERY = "wire transfer daily limit dual approval"
STAFF_QUERY = "Which tasks need two staff members?"
MORTGAGE_QUERY = "What is the mortgage interest rate for first-time buyers?"
CONFLICT_QUERY = "Within how many calendar days must a dispute be reported?"


def cid(tenant: str, policy: str, ordinal: int) -> str:
    """The structural-400 chunk ID, for example `cid("a", "01", 2)`."""
    return f"tenant-{tenant}/policy-{policy}/v1/structural-400/{ordinal:04d}"


def run[T](coroutine: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(coroutine)


def context(scope: AccessScope) -> RequestContext:
    return RequestContext(principal_id=scope.principal_id, scope=scope)


def manifest() -> PolicyManifest:
    return load_manifest(POLICY_DIR / "manifest.json")


def entry(key: str) -> ManifestEntry:
    return next(e for e in manifest().documents if e.key == key)


def replaced(original: ManifestEntry, **changes: Any) -> ManifestEntry:
    return ManifestEntry(**{**original.model_dump(), **changes})


def twin_corpus(folder: Path) -> Path:
    """tenant-a/policy-01 plus a byte-identical copy owned by the test-only tenant-c."""
    folder.mkdir(parents=True, exist_ok=True)
    source = entry("tenant-a/policy-01")
    data = (POLICY_DIR / source.path).read_bytes()
    (folder / "a.md").write_bytes(data)
    (folder / "c.md").write_bytes(data)
    documents = (
        replaced(source, path="a.md"),
        replaced(
            source,
            tenant_id="tenant-c",
            owner="card-operations-c",
            path="c.md",
            source_uri=make_source_uri("tenant-c", "policy-01", 1),
        ),
    )
    twin = PolicyManifest(manifest_version="twin-v1", documents=documents)
    (folder / "manifest.json").write_text(twin.model_dump_json(), encoding="utf-8")
    return folder


def text_index(
    folder: Path, documents: Sequence[tuple[str, str, str, str]], chunker: Any = None
) -> DocumentIndex:
    """An index of plain-text test documents: (tenant, document, label, text) tuples.

    Each paragraph of a text document becomes one structural chunk.
    """
    folder.mkdir(parents=True, exist_ok=True)
    entries = []
    for tenant, document, label, text in documents:
        data = text.encode("utf-8")
        name = f"{tenant}-{document}.txt"
        (folder / name).write_bytes(data)
        entries.append(
            ManifestEntry(
                tenant_id=tenant,
                document_id=document,
                version=1,
                title=f"Test document {document}",
                owner="test-owner",
                access_label=label,
                revision_date=date(2026, 12, 1),
                media_type="text/plain",
                path=name,
                source_uri=make_source_uri(tenant, document, 1),
                content_hash=sha256_digest(data),
            )
        )
    manifest_ = PolicyManifest(manifest_version="test-v1", documents=tuple(entries))
    index = DocumentIndex() if chunker is None else DocumentIndex(chunker=chunker)
    report = index.reconcile(manifest_, folder)
    assert not report.failures, report.failures
    return index


def embedder() -> FixedVectorEmbedder:
    return FixedVectorEmbedder.from_fixture(RAG_DIR / "fixed_vectors.json")


def dense_service(index: DocumentIndex, fixed: FixedVectorEmbedder) -> RetrievalService:
    service = RetrievalService(index, InMemoryVectorStore(fixed.spec), fixed)
    service.sync()
    return service


def answer_service(
    retriever: HybridRetriever,
    *,
    provider_factory: Any = None,
    config: PipelineConfig | None = None,
    **options: Any,
) -> GroundedAnswerService:
    kwargs: dict[str, Any] = {
        "retriever": retriever,
        "scripts": AnswerScripts.from_fixture(RAG_DIR / "answer_responses.json"),
        "reranker": FixtureReranker.from_fixture(RAG_DIR / "reranker_scores.json"),
        **options,
    }
    if provider_factory is not None:
        kwargs["provider_factory"] = provider_factory
    if config is not None:
        kwargs["config"] = config
    return GroundedAnswerService(**kwargs)


def reply_step(document: object) -> dict[str, Any]:
    text = document if isinstance(document, str) else json.dumps(document)
    return {
        "kind": "result",
        "content": [{"type": "text", "text": text}],
        "stop_reason": "complete",
        "usage": {"input_tokens": None, "output_tokens": None, "source": "mock"},
    }


def answer_reply(answer: str, citations: Sequence[tuple[str, str]]) -> dict[str, Any]:
    return {
        "abstained": False,
        "answer": answer,
        "citations": [{"chunk_id": c, "quote": q} for c, q in citations],
    }


class Scripted:
    """A provider factory that always plays the given steps and remembers its providers."""

    def __init__(self, *steps: Mapping[str, Any]) -> None:
        self.scenario: MockScenario = scenario("test-scripted", list(steps))
        self.providers: list[MockProvider] = []

    def __call__(self, _: MockScenario) -> Provider:
        provider = MockProvider(self.scenario)
        self.providers.append(provider)
        return provider

    @property
    def calls(self) -> int:
        return sum(provider.call_count for provider in self.providers)
