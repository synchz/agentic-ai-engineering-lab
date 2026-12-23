"""Shared helpers for the Week 05 tests. Every document is synthetic and fictional."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

from agentic_ai_lab.rag.documents import (
    ManifestEntry,
    PolicyManifest,
    load_manifest,
    make_source_uri,
    sha256_digest,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
POLICY_DIR = REPO_ROOT / "fixtures" / "synthetic" / "policies"

MEDIA_TYPES = {".md": "text/markdown", ".txt": "text/plain", ".pdf": "application/pdf"}


def main_manifest() -> PolicyManifest:
    return load_manifest(POLICY_DIR / "manifest.json")


def variants_manifest() -> PolicyManifest:
    return load_manifest(POLICY_DIR / "variants.json")


def entry_for(manifest: PolicyManifest, key: str, version: int = 1) -> ManifestEntry:
    for entry in manifest.documents:
        if entry.key == key and entry.version == version:
            return entry
    raise KeyError(key)


def variant(document_id: str, version: int = 1, path_part: str = "") -> ManifestEntry:
    for entry in variants_manifest().documents:
        if entry.document_id == document_id and entry.version == version:
            if path_part in entry.path:
                return entry
    raise KeyError(document_id)


def make_entry(data: bytes, **overrides: Any) -> ManifestEntry:
    """A manifest entry whose hash matches `data`. Overrides replace any field."""
    tenant = overrides.get("tenant_id", "tenant-t")
    document = overrides.get("document_id", "doc-01")
    version = overrides.get("version", 1)
    path = overrides.get("path", f"{document}-v{version}.md")
    values: dict[str, Any] = {
        "tenant_id": tenant,
        "document_id": document,
        "version": version,
        "title": "Test Policy",
        "owner": "test-owner",
        "access_label": "internal",
        "revision_date": date(2026, 1, 1),
        "media_type": MEDIA_TYPES.get(Path(path).suffix, "text/markdown"),
        "path": path,
        "source_uri": make_source_uri(tenant, document, version),
        "content_hash": sha256_digest(data),
    }
    values.update(overrides)
    return ManifestEntry(**values)


MARKDOWN = (
    b"# Test Policy\n\nFictional test text.\n\n## 1. Rule\n\nThe limit is 100.00 per day.\n\n"
    b"## 2. Exception\n\nException: no limit applies to transfers between own accounts.\n"
)
