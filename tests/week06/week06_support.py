"""Shared helpers for the Week 06 tests. Every document is synthetic and fictional."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agentic_ai_lab.rag.access import AccessScope
from agentic_ai_lab.rag.documents import (
    ManifestEntry,
    PolicyManifest,
    load_manifest,
    make_source_uri,
)
from agentic_ai_lab.rag.embeddings import FixedVectorEmbedder, FixedVectorFixture
from agentic_ai_lab.rag.identity import SIMULATED_PRINCIPALS
from agentic_ai_lab.rag.vector_store import InMemoryVectorStore, VectorCandidate

REPO_ROOT = Path(__file__).resolve().parents[2]
POLICY_DIR = REPO_ROOT / "fixtures" / "synthetic" / "policies"
RAG_DIR = REPO_ROOT / "fixtures" / "rag"
API_KEY = "week06-test-key-not-secret"

TELLER_A = SIMULATED_PRINCIPALS["teller-a"]
PAYMENTS_A = SIMULATED_PRINCIPALS["payments-a"]
TELLER_B = SIMULATED_PRINCIPALS["teller-b"]
TELLER_C = AccessScope(
    principal_id="teller-c", tenant_ids=("tenant-c",), access_labels=("internal",)
)
"""A test-only scope for the test-only tenant-c copy; never part of the server directory."""

DISPUTE_QUERY = "card dispute window calendar days"
STAFF_QUERY = "Which tasks need two staff members?"
WIRE_QUERY = "wire transfer daily limit dual approval"
ESCALATION_QUERY = "dispute escalation team lead"
UNMAPPED_QUERY = "What is the mortgage interest rate for first-time buyers?"


def manifest() -> PolicyManifest:
    return load_manifest(POLICY_DIR / "manifest.json")


def variant(path_suffix: str) -> ManifestEntry:
    for entry in load_manifest(POLICY_DIR / "variants.json").documents:
        if entry.path.endswith(path_suffix):
            return entry
    raise KeyError(path_suffix)


def entry(key: str) -> ManifestEntry:
    return next(e for e in manifest().documents if e.key == key)


def replaced(original: ManifestEntry, **changes: Any) -> ManifestEntry:
    """A validated copy of a manifest entry with some fields changed."""
    return ManifestEntry(**{**original.model_dump(), **changes})


def respecified(fixture: FixedVectorFixture, **changes: Any) -> FixedVectorFixture:
    data = fixture.model_dump()
    data["spec"] = {**data["spec"], **changes}
    return FixedVectorFixture.model_validate(data, strict=False)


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


class SpyStore(InMemoryVectorStore):
    """Records every query and can return a chosen extra or replacement result."""

    def __init__(self, spec: Any) -> None:
        super().__init__(spec)
        self.calls: list[dict[str, Any]] = []
        self.inject: tuple[VectorCandidate, ...] = ()
        self.replace: tuple[VectorCandidate, ...] | None = None

    def query(self, query_vector: Any, **kwargs: Any) -> tuple[VectorCandidate, ...]:
        self.calls.append(kwargs)
        found = super().query(query_vector, **kwargs)
        if self.replace is not None:
            return self.replace
        return (*self.inject, *found)


def embedder() -> FixedVectorEmbedder:
    return FixedVectorEmbedder.from_fixture(RAG_DIR / "fixed_vectors.json")
