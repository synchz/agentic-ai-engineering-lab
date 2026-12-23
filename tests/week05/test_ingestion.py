"""The in-memory index: deduplication, versioning, delete, reconcile and visible failures."""

from __future__ import annotations

import dataclasses
import logging
import os
import shutil
import stat
from pathlib import Path

import pytest
from week05_support import (
    MARKDOWN,
    POLICY_DIR,
    entry_for,
    main_manifest,
    make_entry,
    variant,
    variants_manifest,
)

from agentic_ai_lab.rag import ingestion
from agentic_ai_lab.rag.chunking import FixedSizeChunker, StructuralChunker
from agentic_ai_lab.rag.documents import ManifestEntry, PolicyManifest, sha256_digest
from agentic_ai_lab.rag.errors import (
    ContentHashMismatchError,
    DocumentNotFoundError,
    EmptyDocumentError,
    IngestionError,
    MalformedDocumentError,
    NoTextLayerError,
    OversizedDocumentError,
    SourceNotFoundError,
    SourceUnreadableError,
    StaleVersionError,
    UnsupportedFormatError,
    VersionConflictError,
)
from agentic_ai_lab.rag.ingestion import DocumentIndex, IngestionLimits, build_document


def _loaded(chunker: object | None = None) -> DocumentIndex:
    index = DocumentIndex() if chunker is None else DocumentIndex(chunker=chunker)  # type: ignore[arg-type]
    report = index.ingest_manifest(main_manifest(), POLICY_DIR)
    assert report.count("added") == 10 and not report.failures
    return index


def _v2() -> PolicyManifest:
    return PolicyManifest(
        manifest_version="with-update-v1",
        documents=(*main_manifest().documents, variant("policy-01", 2)),
    )


# --- add and deduplicate ------------------------------------------------------------------


def test_first_import_adds_every_document_with_unique_chunk_ids() -> None:
    index = _loaded()
    ids = index.chunk_ids()
    assert len(index.records()) == 10
    assert len(ids) == len(set(ids)) == 50
    assert not index.check_invariants()


def test_repeated_ingestion_leaves_the_index_unchanged() -> None:
    index = _loaded()
    before = index.snapshot()
    report = index.ingest_manifest(main_manifest(), POLICY_DIR)
    assert report.count("unchanged") == 10
    assert all(o.chunks_added == () and o.chunks_removed == () for o in report.outcomes)
    assert index.snapshot() == before
    assert index.snapshot().fingerprint() == before.fingerprint()


def test_unchanged_is_decided_by_hash_before_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    index = _loaded()

    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("unchanged documents must not be parsed again")

    monkeypatch.setattr("agentic_ai_lab.rag.ingestion.build_document", fail)
    report = index.ingest_manifest(main_manifest(), POLICY_DIR)
    assert report.count("unchanged") == 10


def test_a_fresh_run_recreates_the_same_manifest() -> None:
    first = _loaded().snapshot()
    second = _loaded().snapshot()
    assert first == second
    assert first.model_dump_json() == second.model_dump_json()
    assert [d.source_uri for d in first.documents] == sorted(d.source_uri for d in first.documents)


def test_the_snapshot_depends_on_the_chunker() -> None:
    fixed = _loaded(FixedSizeChunker()).snapshot()
    structural = _loaded(StructuralChunker()).snapshot()
    assert fixed.strategy == "fixed-300-60" and structural.strategy == "structural-400"
    assert fixed.fingerprint() != structural.fingerprint()


# --- tenants ------------------------------------------------------------------------------


def test_same_title_in_two_tenants_gives_distinct_ids() -> None:
    index = _loaded()
    cards = [r for r in index.records() if r.document.title == "Card Dispute Policy"]
    assert [r.document.key for r in cards] == ["tenant-a/policy-01", "tenant-b/policy-01"]
    assert cards[0].document.source_uri != cards[1].document.source_uri
    ids_a = {c.chunk_id for c in cards[0].chunks}
    ids_b = {c.chunk_id for c in cards[1].chunks}
    assert ids_a.isdisjoint(ids_b)
    assert "60 calendar days" in cards[0].document.text
    assert "90 calendar days" in cards[1].document.text


def test_deleting_in_one_tenant_leaves_the_other_tenant_alone() -> None:
    index = _loaded()
    index.delete("tenant-a", "policy-01")
    keys = [r.document.key for r in index.records()]
    assert "tenant-a/policy-01" not in keys
    assert "tenant-b/policy-01" in keys


# --- versions -----------------------------------------------------------------------------


def test_version_change_removes_stale_chunks() -> None:
    index = _loaded()
    old = {c for c in index.chunk_ids() if c.startswith("tenant-a/policy-01/v1/")}
    outcome = index.ingest_file(variant("policy-01", 2), POLICY_DIR)
    assert outcome.action == "updated"
    assert outcome.previous_version == 1
    assert outcome.source_uri == "synthetic://tenant-a/policy-01/v2"
    assert set(outcome.chunks_removed) == old
    assert all(c.startswith("tenant-a/policy-01/v2/") for c in outcome.chunks_added)
    remaining = index.chunk_ids()
    assert not any(c.startswith("tenant-a/policy-01/v1/") for c in remaining)
    assert set(outcome.chunks_added) <= set(remaining)
    record = next(r for r in index.records() if r.document.key == "tenant-a/policy-01")
    assert record.document.version == 2
    assert "75 calendar days" in record.document.text
    assert not index.check_invariants()


def test_same_version_with_different_bytes_is_a_conflict() -> None:
    index = _loaded()
    before = index.snapshot()
    with pytest.raises(VersionConflictError) as info:
        index.ingest_file(variant("policy-01", 1, "edited"), POLICY_DIR)
    assert info.value.code == "version_conflict"
    assert index.snapshot() == before


def test_an_older_version_is_stale() -> None:
    index = _loaded()
    index.ingest_file(variant("policy-01", 2), POLICY_DIR)
    before = index.snapshot()
    with pytest.raises(StaleVersionError):
        index.ingest_file(entry_for(main_manifest(), "tenant-a/policy-01"), POLICY_DIR)
    assert index.snapshot() == before


def test_metadata_change_with_same_bytes_is_applied() -> None:
    index = DocumentIndex()
    entry = make_entry(MARKDOWN)
    index.ingest(entry, MARKDOWN)
    relabelled = make_entry(MARKDOWN, access_label="restricted")
    outcome = index.ingest(relabelled, MARKDOWN)
    assert outcome.action == "metadata_updated"
    assert set(outcome.chunks_added) == set(outcome.chunks_removed)
    record = index.records()[0]
    assert record.document.metadata.access_label == "restricted"
    assert all(c.metadata.access_label == "restricted" for c in record.chunks)


# --- delete, block, reconcile -------------------------------------------------------------


def test_delete_removes_the_document_and_every_chunk() -> None:
    index = _loaded()
    outcome = index.delete("tenant-b", "policy-03")
    assert outcome.action == "deleted" and len(outcome.chunk_ids) == 5
    assert not any(c.startswith("tenant-b/policy-03/") for c in index.chunk_ids())
    assert len(index.records()) == 9
    with pytest.raises(DocumentNotFoundError) as info:
        index.delete("tenant-b", "policy-03")
    assert info.value.code == "not_found"


def test_a_deleted_document_can_be_ingested_again() -> None:
    index = _loaded()
    before = index.snapshot()
    index.delete("tenant-b", "policy-03")
    outcome = index.ingest_file(entry_for(main_manifest(), "tenant-b/policy-03"), POLICY_DIR)
    assert outcome.action == "added"
    assert index.snapshot() == before


def test_block_keeps_the_document_but_marks_it() -> None:
    index = _loaded()
    outcome = index.block("tenant-b", "policy-02")
    assert outcome.action == "blocked"
    record = next(r for r in index.records() if r.document.key == "tenant-b/policy-02")
    assert record.status == "blocked"
    again = index.ingest_file(entry_for(main_manifest(), "tenant-b/policy-02"), POLICY_DIR)
    assert again.action == "unchanged"
    record = next(r for r in index.records() if r.document.key == "tenant-b/policy-02")
    assert record.status == "blocked"
    with pytest.raises(DocumentNotFoundError):
        index.block("tenant-b", "policy-99")


def test_reconcile_adds_updates_and_deletes_to_match_the_manifest() -> None:
    index = DocumentIndex()
    index.ingest(make_entry(MARKDOWN, tenant_id="tenant-a", document_id="old-doc"), MARKDOWN)
    report = index.reconcile(_v2(), POLICY_DIR)
    assert report.count("added") == 10
    assert [d.document_key for d in report.deleted] == ["tenant-a/old-doc"]
    assert not report.failures
    versions = {r.document.key: r.document.version for r in index.records()}
    assert versions["tenant-a/policy-01"] == 2
    assert len(versions) == 10


def test_reconcile_converges_to_a_fresh_index() -> None:
    index = _loaded()
    index.delete("tenant-b", "policy-03")
    report = index.reconcile(_v2(), POLICY_DIR)
    assert report.count("added") == 1
    assert report.count("updated") == 1
    assert report.count("unchanged") == 8
    fresh = DocumentIndex()
    fresh.reconcile(_v2(), POLICY_DIR)
    assert index.snapshot() == fresh.snapshot()
    second = index.reconcile(_v2(), POLICY_DIR)
    assert second.count("unchanged") == 10 and not second.deleted


def test_reconcile_keeps_the_old_version_when_the_new_one_fails(tmp_path: Path) -> None:
    shutil.copytree(POLICY_DIR, tmp_path / "policies")
    base = tmp_path / "policies"
    index = _loaded()
    (base / "variants" / "tenant-a-policy-01-v2.md").write_bytes(b"tampered")
    report = index.reconcile(_v2(), base)
    assert [f.code for f in report.failures] == ["hash_mismatch"]
    record = next(r for r in index.records() if r.document.key == "tenant-a/policy-01")
    assert record.document.version == 1


# --- rejected inputs ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("document_id", "error", "code"),
    [
        ("policy-03", ContentHashMismatchError, "hash_mismatch"),
        ("policy-06", UnsupportedFormatError, "unsupported_format"),
        ("policy-07", EmptyDocumentError, "empty"),
        ("policy-08", OversizedDocumentError, "too_large"),
        ("policy-09", MalformedDocumentError, "malformed"),
        ("policy-10", MalformedDocumentError, "malformed"),
        ("policy-11", NoTextLayerError, "no_text_layer"),
    ],
)
def test_bad_variants_fail_visibly_and_change_nothing(
    document_id: str, error: type[IngestionError], code: str
) -> None:
    index = _loaded()
    before = index.snapshot()
    entry = variant(document_id)
    with pytest.raises(error) as info:
        index.ingest_file(entry, POLICY_DIR)
    assert info.value.code == code
    assert info.value.source == entry.source_uri
    assert index.snapshot() == before
    assert index.events[-1].action == "rejected" and index.events[-1].code == code


def test_batch_ingestion_lists_every_failure() -> None:
    index = DocumentIndex()
    bad = [e for e in variants_manifest().documents if e.document_id != "policy-01"]
    report = index.ingest_manifest(bad, POLICY_DIR)
    assert not report.outcomes
    assert len(report.failures) == len(bad) == 7
    assert [f.source_uri for f in report.failures] == [e.source_uri for e in bad]
    assert index.records() == ()


def test_unsupported_extension_for_a_supported_media_type() -> None:
    data = b"# T\n\nbody\n"
    entry = make_entry(data, path="doc-01-v1.html", media_type="text/markdown")
    with pytest.raises(UnsupportedFormatError, match="extension"):
        DocumentIndex().ingest(entry, data)


def test_media_types_can_be_narrowed_by_limits() -> None:
    data = b"plain text\n"
    entry = make_entry(data, path="doc-01-v1.txt")
    index = DocumentIndex(limits=IngestionLimits(media_types=("text/markdown",)))
    with pytest.raises(UnsupportedFormatError):
        index.ingest(entry, data)


def test_oversized_bytes_are_rejected_before_parsing() -> None:
    data = b"a" * 101
    with pytest.raises(OversizedDocumentError, match="101 bytes, the limit is 100"):
        DocumentIndex(limits=IngestionLimits(max_bytes=100)).ingest(make_entry(data), data)


def test_oversized_file_is_rejected_from_its_size_before_reading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_read(self: Path) -> bytes:
        raise AssertionError("an oversized file must not be read")

    monkeypatch.setattr(Path, "read_bytes", no_read)
    with pytest.raises(OversizedDocumentError):
        DocumentIndex().ingest_file(variant("policy-08"), POLICY_DIR)


def test_hash_is_checked_for_in_memory_bytes_too() -> None:
    entry = make_entry(MARKDOWN)
    with pytest.raises(ContentHashMismatchError):
        DocumentIndex().ingest(entry, MARKDOWN + b"\nextra")


def test_a_file_name_does_not_give_identity() -> None:
    # The swapped file sits under tenant-a/policy-03's identity but holds other bytes.
    entry = variant("policy-03", 1, "swapped")
    data = (POLICY_DIR / entry.path).read_bytes()
    assert data == (POLICY_DIR / "tenant-b" / "policy-01-v1.md").read_bytes()
    with pytest.raises(ContentHashMismatchError):
        DocumentIndex().ingest_file(entry, POLICY_DIR)


def test_missing_and_escaping_paths_are_not_found(tmp_path: Path) -> None:
    entry = make_entry(b"x", path="missing-v1.md")
    with pytest.raises(SourceNotFoundError):
        DocumentIndex().ingest_file(entry, tmp_path)
    outside = tmp_path / "outside.md"
    outside.write_bytes(MARKDOWN)
    inner = tmp_path / "inner"
    inner.mkdir()
    (inner / "link-v1.md").symlink_to(outside)
    linked = make_entry(MARKDOWN, path="link-v1.md")
    with pytest.raises(SourceNotFoundError):
        DocumentIndex().ingest_file(linked, inner)


def _bypassed(path: str) -> ManifestEntry:
    """An entry that skipped validation, as a caller using `model_construct` could build."""
    return ManifestEntry.model_construct(**{**make_entry(MARKDOWN).model_dump(), "path": path})


@pytest.mark.parametrize("path", ["doc\x00-v1.md", "doc\x00/../x-v1.md", "doc-\ud800-v1.md"])
def test_an_unvalidated_invalid_path_is_a_typed_error(tmp_path: Path, path: str) -> None:
    index = DocumentIndex()
    with pytest.raises(SourceUnreadableError) as info:
        index.ingest_file(_bypassed(path), tmp_path)
    assert info.value.code == "source_unreadable"
    assert "\x00" not in str(info.value) and "\ud800" not in str(info.value)
    assert index.events[-1].code == "source_unreadable"
    assert not index.records()


def test_a_path_too_long_for_the_filesystem_is_a_typed_error(tmp_path: Path) -> None:
    with pytest.raises(SourceUnreadableError, match="OSError"):
        DocumentIndex().ingest_file(_bypassed("x" * 300 + "-v1.md"), tmp_path)


def test_a_symlink_loop_is_a_typed_error(tmp_path: Path) -> None:
    (tmp_path / "loop-v1.md").symlink_to(tmp_path / "loop-v1.md")
    with pytest.raises(SourceUnreadableError) as info:
        DocumentIndex().ingest_file(make_entry(MARKDOWN, path="loop-v1.md"), tmp_path)
    assert info.value.code == "source_unreadable"


@pytest.mark.parametrize("swallowing_is_file", [False, True])
def test_a_permission_error_on_the_first_metadata_check_is_unreadable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, swallowing_is_file: bool
) -> None:
    # On Python 3.12 `Path.is_file` lets a permission error through; newer versions turn
    # every OSError into False. The second case gives `is_file` that behaviour on every
    # version, so a reader that relied on it would report the file as not found.
    target = tmp_path / "doc-01-v1.md"
    target.write_bytes(MARKDOWN)
    # Resolved before patching: `Path.resolve` itself calls `Path.stat`.
    resolved = target.resolve()
    real_stat = Path.stat

    def denied(self: Path, *, follow_symlinks: bool = True) -> os.stat_result:
        if self == resolved:
            raise PermissionError(13, "Permission denied", str(self))
        return real_stat(self, follow_symlinks=follow_symlinks)

    def never_read(self: Path) -> bytes:
        raise AssertionError("the file must not be read after a failed stat")

    def swallowing(self: Path) -> bool:
        try:
            return stat.S_ISREG(self.stat().st_mode)
        except OSError:
            return False

    monkeypatch.setattr(Path, "stat", denied)
    monkeypatch.setattr(Path, "read_bytes", never_read)
    if swallowing_is_file:
        monkeypatch.setattr(Path, "is_file", swallowing)
    index = DocumentIndex()
    with pytest.raises(SourceUnreadableError, match="PermissionError") as info:
        index.ingest_file(make_entry(MARKDOWN), tmp_path)
    assert info.value.code == "source_unreadable"
    assert str(tmp_path) not in str(info.value)
    assert index.events[-1].code == "source_unreadable"
    assert not index.records()


def test_a_directory_or_a_path_through_a_file_is_not_found(tmp_path: Path) -> None:
    (tmp_path / "doc-01-v1.md").mkdir()
    with pytest.raises(SourceNotFoundError) as info:
        DocumentIndex().ingest_file(make_entry(MARKDOWN), tmp_path)
    assert info.value.code == "source_not_found"
    (tmp_path / "plain").write_bytes(MARKDOWN)
    with pytest.raises(SourceNotFoundError) as info:
        DocumentIndex().ingest_file(make_entry(MARKDOWN, path="plain/doc-01-v1.md"), tmp_path)
    assert info.value.code == "source_not_found"


def test_a_permission_error_while_reading_is_a_typed_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "doc-01-v1.md").write_bytes(MARKDOWN)

    def denied(self: Path) -> bytes:
        raise PermissionError(13, "Permission denied", str(self))

    monkeypatch.setattr(Path, "read_bytes", denied)
    with pytest.raises(SourceUnreadableError, match="PermissionError") as info:
        DocumentIndex().ingest_file(make_entry(MARKDOWN), tmp_path)
    assert str(tmp_path) not in str(info.value)


def test_a_batch_reports_a_bad_path_and_ingests_every_other_entry() -> None:
    entries = list(main_manifest().documents)
    entries.insert(3, _bypassed("doc\x00-v1.md"))
    index = DocumentIndex()
    report = index.ingest_manifest(entries, POLICY_DIR)
    assert report.count("added") == 10
    assert [(f.source_uri, f.code) for f in report.failures] == [
        ("synthetic://tenant-t/doc-01/v1", "source_unreadable")
    ]
    assert len(index.records()) == 10


def test_a_batch_survives_a_raw_path_error_from_the_reader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Defence in depth: even if the reader let a raw path error out, the batch goes on.
    real_read = ingestion.read_source
    broken = entry_for(main_manifest(), "tenant-a/policy-02")

    def flaky(entry: ManifestEntry, base_dir: Path, limits: IngestionLimits) -> bytes:
        if entry is broken:
            raise ValueError("embedded null byte")
        return real_read(entry, base_dir, limits)

    monkeypatch.setattr(ingestion, "read_source", flaky)
    manifest = PolicyManifest(
        manifest_version="flaky-v1",
        documents=tuple(e if e.key != broken.key else broken for e in main_manifest().documents),
    )
    report = DocumentIndex().ingest_manifest(manifest, POLICY_DIR)
    assert report.count("added") == 9
    assert [(f.source_uri, f.code) for f in report.failures] == [
        (broken.source_uri, "source_unreadable")
    ]


def test_build_document_uses_manifest_identity_and_metadata() -> None:
    entry = entry_for(main_manifest(), "tenant-b/policy-05")
    document = build_document(entry, (POLICY_DIR / entry.path).read_bytes())
    assert document.key == "tenant-b/policy-05"
    assert (
        document.content_hash
        == entry.content_hash
        == sha256_digest((POLICY_DIR / entry.path).read_bytes())
    )
    assert document.metadata.access_label == "restricted"
    assert document.metadata.owner == "fraud-operations-b"


# --- logging ------------------------------------------------------------------------------


def test_logs_and_events_carry_source_ids_but_no_document_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="agentic_ai_lab.rag")
    index = _loaded()
    index.ingest_manifest(variants_manifest(), POLICY_DIR)
    index.delete("tenant-a", "policy-02")
    messages = [record.getMessage() for record in caplog.records]
    assert any("synthetic://tenant-b/policy-04/v1" in m for m in messages)
    assert any("rejected" in m and "code=hash_mismatch" in m for m in messages)
    texts = [chunk.text for record in _loaded().records() for chunk in record.chunks]
    for message in messages:
        for text in texts:
            assert text[:30] not in message
        assert "IGNORE PREVIOUS" not in message
    for event in index.events:
        assert {f.name for f in dataclasses.fields(event)} == {
            "action",
            "source_uri",
            "chunk_count",
            "code",
        }
