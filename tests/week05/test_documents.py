"""Manifest validation, the Document and Chunk contract, stable IDs and source locators."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest
from pydantic import ValidationError
from week05_support import POLICY_DIR, main_manifest, make_entry, variants_manifest

from agentic_ai_lab.rag.documents import (
    SourceLocator,
    document_key,
    load_manifest,
    make_chunk_id,
    make_source_uri,
    parse_manifest,
    sha256_digest,
)
from agentic_ai_lab.rag.errors import ManifestError


def _manifest_json(**entry_overrides: object) -> str:
    raw = json.loads((POLICY_DIR / "manifest.json").read_text(encoding="utf-8"))
    raw["documents"][0].update(entry_overrides)
    return json.dumps(raw)


def test_fixture_manifest_has_ten_documents_in_two_tenants() -> None:
    manifest = main_manifest()
    assert manifest.manifest_version == "policies-v1"
    assert len(manifest.documents) == 10
    tenants = {entry.tenant_id for entry in manifest.documents}
    assert tenants == {"tenant-a", "tenant-b"}
    for tenant in tenants:
        assert sum(1 for e in manifest.documents if e.tenant_id == tenant) == 5
    assert {e.access_label for e in manifest.documents} == {"internal", "restricted"}
    assert {e.media_type for e in manifest.documents} == {
        "text/markdown",
        "text/plain",
        "application/pdf",
    }


def test_fixture_hashes_match_the_committed_bytes() -> None:
    for manifest in (main_manifest(), variants_manifest()):
        for entry in manifest.documents:
            data = (POLICY_DIR / entry.path).read_bytes()
            if "swapped" in entry.path:
                assert sha256_digest(data) != entry.content_hash
            else:
                assert sha256_digest(data) == entry.content_hash, entry.path


def test_fixture_has_identical_and_similar_titles_across_tenants() -> None:
    titles = {(e.tenant_id, e.title) for e in main_manifest().documents}
    assert ("tenant-a", "Card Dispute Policy") in titles
    assert ("tenant-b", "Card Dispute Policy") in titles
    assert ("tenant-a", "Overdraft Fee Policy") in titles
    assert ("tenant-b", "Overdraft Fee and Coverage Policy") in titles


def test_fixture_policies_say_they_are_fictional() -> None:
    for entry in main_manifest().documents:
        if entry.media_type == "application/pdf":
            continue
        text = (POLICY_DIR / entry.path).read_text(encoding="utf-8-sig")
        assert "fictional bank" in text
        assert "not\na real policy" in text or "not a real policy" in text


def test_ids_are_built_from_manifest_values() -> None:
    assert document_key("tenant-a", "policy-01") == "tenant-a/policy-01"
    assert make_source_uri("tenant-a", "policy-01", 1) == "synthetic://tenant-a/policy-01/v1"
    assert (
        make_chunk_id("tenant-a", "policy-01", 2, "structural-400", 3)
        == "tenant-a/policy-01/v2/structural-400/0003"
    )
    assert make_chunk_id("tenant-a", "policy-01", 1, "fixed-300-60", 0) != make_chunk_id(
        "tenant-b", "policy-01", 1, "fixed-300-60", 0
    )


def test_locator_uri_uses_section_or_page() -> None:
    base = {
        "source_uri": "synthetic://tenant-a/policy-01/v1",
        "section_index": 2,
        "section_heading": "1. Purpose",
        "char_start": 0,
        "char_end": 10,
    }
    assert SourceLocator(page=None, **base).uri == "synthetic://tenant-a/policy-01/v1#section-2"
    assert SourceLocator(page=1, **base).uri == "synthetic://tenant-a/policy-01/v1#page-1"


def test_manifest_entry_rejects_a_source_uri_that_does_not_match_identity() -> None:
    with pytest.raises(ValidationError, match="source_uri"):
        make_entry(b"x", source_uri="synthetic://tenant-b/doc-01/v1")
    with pytest.raises(ValidationError, match="source_uri"):
        make_entry(b"x", source_uri="synthetic://tenant-t/doc-01/v2")


@pytest.mark.parametrize(
    "path", ["/etc/passwd", "../outside.md", "a/../../b.md", "a\\b.md", "./a.md", "a//b.md"]
)
def test_manifest_entry_rejects_unsafe_paths(path: str) -> None:
    with pytest.raises(ValidationError, match="path"):
        make_entry(b"x", path=path)


INVALID_PATH_CHARS = [chr(code) for code in (*range(0x20), 0x7F)]
"""Every ASCII control character: U+0000-U+001F and U+007F."""


@pytest.mark.parametrize("char", INVALID_PATH_CHARS)
def test_manifest_entry_rejects_nul_and_control_characters_in_paths(char: str) -> None:
    with pytest.raises(ValidationError, match="control characters"):
        make_entry(b"x", path=f"tenant-t/doc{char}-v1.md")


@pytest.mark.parametrize("char", INVALID_PATH_CHARS)
def test_parse_manifest_rejects_control_characters_in_paths(char: str) -> None:
    with pytest.raises(ManifestError, match="control characters") as info:
        parse_manifest(_manifest_json(path=f"tenant-a/policy{char}-01-v1.md"))
    assert info.value.code == "manifest_invalid"


def test_manifest_entry_rejects_paths_that_cannot_be_encoded() -> None:
    with pytest.raises(ValidationError, match="unicode") as info:
        make_entry(b"x", path="tenant-t/doc-\ud800-v1.md")
    assert info.value.errors()[0]["loc"] == ("path",)
    raw = _manifest_json().replace('"tenant-a/policy-01-v1.md"', '"tenant-a/\\ud800-v1.md"')
    assert "\\ud800" in raw
    with pytest.raises(ManifestError):
        parse_manifest(raw)


def test_manifest_entry_accepts_non_ascii_printable_paths() -> None:
    assert make_entry(b"x", path="tenant-t/r\u00e9gle-v1.md").path == "tenant-t/r\u00e9gle-v1.md"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("tenant_id", "Tenant-A"),
        ("tenant_id", ""),
        ("document_id", "policy 01"),
        ("version", 0),
        ("version", "1"),
        ("version", True),
        ("title", " padded "),
        ("title", ""),
        ("access_label", "public"),
        ("content_hash", "sha256:abc"),
        ("content_hash", "md5:" + "0" * 32),
        ("revision_date", "2026-01-01"),
        ("owner", "Owner A"),
    ],
)
def test_manifest_entry_is_strict(field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        make_entry(b"x", **{field: value})


def test_manifest_entry_forbids_extra_fields_and_is_frozen() -> None:
    with pytest.raises(ValidationError):
        make_entry(b"x", public=True)
    entry = make_entry(b"x")
    with pytest.raises(ValidationError):
        entry.access_label = "restricted"  # type: ignore[misc]


def test_manifest_json_accepts_iso_dates() -> None:
    manifest = parse_manifest(_manifest_json())
    assert manifest.documents[0].revision_date == date(2026, 9, 1)


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("{", "malformed JSON"),
        ('{"manifest_version": "x-v1", "manifest_version": "y-v1", "documents": []}', "duplicate"),
        ('{"manifest_version": "x-v1", "documents": []}', "documents"),
        ('{"manifest_version": "x-v1", "documents": [{"x": NaN}]}', "non standard"),
    ],
)
def test_parse_manifest_rejects_invalid_documents(text: str, reason: str) -> None:
    with pytest.raises(ManifestError, match=reason) as info:
        parse_manifest(text)
    assert info.value.code == "manifest_invalid"


def test_manifest_rejects_unknown_fields() -> None:
    raw = json.loads((POLICY_DIR / "manifest.json").read_text(encoding="utf-8"))
    raw["signed_by"] = "nobody"
    with pytest.raises(ManifestError, match="signed_by"):
        parse_manifest(json.dumps(raw))
    raw = json.loads((POLICY_DIR / "manifest.json").read_text(encoding="utf-8"))
    raw["documents"][0]["is_public"] = True
    with pytest.raises(ManifestError, match="is_public"):
        parse_manifest(json.dumps(raw))


def test_manifest_rejects_duplicate_identity_and_path() -> None:
    raw = json.loads((POLICY_DIR / "manifest.json").read_text(encoding="utf-8"))
    duplicate = dict(raw["documents"][0], path="tenant-a/other.md")
    raw["documents"].append(duplicate)
    with pytest.raises(ManifestError, match="once"):
        parse_manifest(json.dumps(raw))
    raw = json.loads((POLICY_DIR / "manifest.json").read_text(encoding="utf-8"))
    raw["documents"][1]["path"] = raw["documents"][0]["path"]
    with pytest.raises(ManifestError, match="path must appear once"):
        parse_manifest(json.dumps(raw))


def test_manifest_error_does_not_echo_field_values() -> None:
    with pytest.raises(ManifestError) as info:
        parse_manifest(_manifest_json(title="SECRET-TITLE-VALUE " * 20))
    assert "SECRET-TITLE-VALUE" not in str(info.value)


def test_load_manifest_reports_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ManifestError, match="file not found"):
        load_manifest(tmp_path / "manifest.json")
