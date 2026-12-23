"""An in-memory document index with explicit add, deduplication, update, delete and
reconciliation.

Rules, applied in this order for every document version (`DocumentIndex.ingest`):

1. **Format allowlist**: the manifest media type must be `text/markdown`, `text/plain` or
   `application/pdf`, and the file extension must match it (`.md`, `.txt`, `.pdf`).
2. **Size limits**: an empty file and a file over `max_bytes` are rejected before parsing.
3. **Identity**: the SHA-256 of the bytes must equal the manifest `content_hash`. A file name
   is never trusted as identity.
4. **Deduplication**: the same tenant, document, version, bytes and metadata as the indexed
   copy is `unchanged`; the index is not touched.
5. **Versioning**: a higher version is an `updated`: every chunk of the old version is
   removed in the same step, so no stale chunk can remain. The same version with different
   bytes is a `VersionConflictError`; a lower version is a `StaleVersionError`. The same
   bytes with changed manifest metadata (for example a new access label) is
   `metadata_updated`, because a content hash does not encode permissions.
6. **Parsing and chunking**: typed parser errors are raised, never swallowed.

Every rejection raises an `IngestionError` and leaves the index exactly as it was. Batch
methods collect the failures in their report instead of hiding them; a filesystem path error
on one entry is reported as `source_unreadable` and the batch goes on with the next entry.

Document text is data. Nothing in this module interprets, executes or acts on what a
document says; logs and events carry source IDs and counts only, never document text.
"""

from __future__ import annotations

import hashlib
import logging
import stat
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict

from agentic_ai_lab.rag.chunking import Chunker, StructuralChunker, chunk_document
from agentic_ai_lab.rag.documents import (
    Chunk,
    ContentHash,
    Document,
    DocumentMetadata,
    ManifestEntry,
    PolicyManifest,
    document_key,
    make_source_uri,
    sha256_digest,
)
from agentic_ai_lab.rag.errors import (
    ContentHashMismatchError,
    DocumentNotFoundError,
    EmptyDocumentError,
    ErrorCode,
    IngestionError,
    OversizedDocumentError,
    SourceNotFoundError,
    SourceUnreadableError,
    StaleVersionError,
    UnsupportedFormatError,
    VersionConflictError,
)
from agentic_ai_lab.rag.parsing import DEFAULT_MAX_PDF_PAGES, MEDIA_TYPE_EXTENSIONS, parse_bytes

_LOG = logging.getLogger(__name__)
_STRICT = ConfigDict(strict=True, extra="forbid", frozen=True)

DEFAULT_MAX_BYTES: Final = 32 * 1024
SNAPSHOT_VERSION: Final = "index-snapshot-v1"

IngestAction = Literal["added", "unchanged", "updated", "metadata_updated"]
EventAction = Literal[
    "added", "unchanged", "updated", "metadata_updated", "deleted", "blocked", "rejected"
]
DocumentStatus = Literal["active", "blocked"]


@dataclass(frozen=True, slots=True)
class IngestionLimits:
    """Allowed formats and size limits. Lengths are bytes of the raw file."""

    max_bytes: int = DEFAULT_MAX_BYTES
    max_pdf_pages: int = DEFAULT_MAX_PDF_PAGES
    media_types: tuple[str, ...] = tuple(MEDIA_TYPE_EXTENSIONS)


def check_format(entry: ManifestEntry, limits: IngestionLimits) -> None:
    """Media type on the allowlist and a matching file extension."""
    extension = MEDIA_TYPE_EXTENSIONS.get(entry.media_type)
    if entry.media_type not in limits.media_types or extension is None:
        raise UnsupportedFormatError(
            entry.source_uri, f"media type {entry.media_type!r} is not on the allowlist"
        )
    if not entry.path.endswith(extension):
        raise UnsupportedFormatError(
            entry.source_uri, f"file extension does not match media type {entry.media_type}"
        )


def check_bytes(entry: ManifestEntry, data: bytes, limits: IngestionLimits) -> None:
    """Size limits, then the manifest content hash."""
    if not data:
        raise EmptyDocumentError(entry.source_uri, "file is empty")
    if len(data) > limits.max_bytes:
        raise OversizedDocumentError(
            entry.source_uri, f"{len(data)} bytes, the limit is {limits.max_bytes}"
        )
    if sha256_digest(data) != entry.content_hash:
        raise ContentHashMismatchError(
            entry.source_uri, "file bytes do not match the manifest content_hash"
        )


def read_source(entry: ManifestEntry, base_dir: Path, limits: IngestionLimits) -> bytes:
    """Read a manifest entry's file safely. Format and size are checked before reading.

    Raises only `IngestionError`. A missing file, a path through a non-directory, a directory
    or another non-regular file, or a path outside `base_dir` is `SourceNotFoundError`. Any
    other filesystem path error (embedded NUL, a name that is too long, permission denied, a
    symlink loop) becomes `SourceUnreadableError`.
    """
    check_format(entry, limits)
    try:
        return _read_checked(entry, base_dir, limits)
    except IngestionError:
        raise
    except FileNotFoundError:
        # The file vanished between the check and the read.
        raise SourceNotFoundError(
            entry.source_uri, "file not found in the manifest folder"
        ) from None
    except (OSError, ValueError, RuntimeError) as err:
        # ValueError: embedded NUL. OSError: name too long, permission denied, and so on.
        # RuntimeError: a symlink loop in `Path.resolve` on Python 3.12.
        raise _unreadable(entry, err) from None


def _read_checked(entry: ManifestEntry, base_dir: Path, limits: IngestionLimits) -> bytes:
    root = base_dir.resolve()
    path = (root / entry.path).resolve()
    if not path.is_relative_to(root):
        raise SourceNotFoundError(entry.source_uri, "file not found in the manifest folder")
    # An explicit stat, not `Path.is_file`, which turns every OSError (permission denied
    # included) into False and so would report an unreadable file as not found.
    try:
        info = path.stat()
    except (FileNotFoundError, NotADirectoryError):
        raise SourceNotFoundError(
            entry.source_uri, "file not found in the manifest folder"
        ) from None
    except OSError as err:
        raise _unreadable(entry, err) from None
    if not stat.S_ISREG(info.st_mode):
        # A directory, FIFO, socket or device is not a document file.
        raise SourceNotFoundError(entry.source_uri, "file not found in the manifest folder")
    size = info.st_size
    if size == 0:
        raise EmptyDocumentError(entry.source_uri, "file is empty")
    if size > limits.max_bytes:
        raise OversizedDocumentError(
            entry.source_uri, f"{size} bytes, the limit is {limits.max_bytes}"
        )
    return path.read_bytes()


def _unreadable(entry: ManifestEntry, err: BaseException) -> SourceUnreadableError:
    """A filesystem path error as a typed error. Names the error type, never the path."""
    return SourceUnreadableError(
        entry.source_uri, f"path cannot be read on this filesystem ({type(err).__name__})"
    )


def build_document(
    entry: ManifestEntry, data: bytes, limits: IngestionLimits | None = None
) -> Document:
    """Check and parse one document version (no index involved)."""
    limits = limits or IngestionLimits()
    check_format(entry, limits)
    check_bytes(entry, data, limits)
    parsed = parse_bytes(
        data, entry.media_type, entry.source_uri, max_pdf_pages=limits.max_pdf_pages
    )
    return Document(
        tenant_id=entry.tenant_id,
        document_id=entry.document_id,
        version=entry.version,
        title=entry.title,
        source_uri=entry.source_uri,
        content_hash=entry.content_hash,
        text=parsed.text,
        sections=parsed.sections,
        metadata=_metadata(entry),
        normalization=parsed.normalization,
        page_count=parsed.page_count,
    )


def _metadata(entry: ManifestEntry) -> DocumentMetadata:
    return DocumentMetadata(
        owner=entry.owner,
        access_label=entry.access_label,
        revision_date=entry.revision_date,
        media_type=entry.media_type,
    )


class IngestOutcome(BaseModel):
    """What one ingest did. Chunk IDs only; never chunk text."""

    model_config = _STRICT

    action: IngestAction
    document_key: str
    source_uri: str
    previous_version: int | None
    chunks_added: tuple[str, ...]
    chunks_removed: tuple[str, ...]


class RemovalOutcome(BaseModel):
    """What a delete or block did: deleted chunks are gone, blocked chunks are hidden."""

    model_config = _STRICT

    action: Literal["deleted", "blocked"]
    document_key: str
    source_uri: str
    chunk_ids: tuple[str, ...]


class IngestFailure(BaseModel):
    """One rejected document version in a batch. The reason never contains document text."""

    model_config = _STRICT

    source_uri: str
    code: ErrorCode
    reason: str


class BatchReport(BaseModel):
    """Result of `ingest_manifest` or `reconcile`. Failures are listed, never dropped."""

    model_config = _STRICT

    outcomes: tuple[IngestOutcome, ...]
    deleted: tuple[RemovalOutcome, ...]
    failures: tuple[IngestFailure, ...]

    def count(self, action: IngestAction) -> int:
        return sum(1 for outcome in self.outcomes if outcome.action == action)


@dataclass(frozen=True, slots=True)
class IndexEvent:
    """Audit record: an action, a source ID and a chunk count. No document text."""

    action: EventAction
    source_uri: str
    chunk_count: int
    code: str | None = None


@dataclass(frozen=True, slots=True)
class IndexRecord:
    """One indexed document version and its chunks."""

    document: Document
    chunks: tuple[Chunk, ...]
    status: DocumentStatus


class SnapshotChunk(BaseModel):
    model_config = _STRICT

    chunk_id: str
    content_hash: ContentHash
    char_start: int
    char_end: int


class SnapshotDocument(BaseModel):
    model_config = _STRICT

    tenant_id: str
    document_id: str
    version: int
    title: str
    source_uri: str
    content_hash: ContentHash
    access_label: str
    status: DocumentStatus
    chunks: tuple[SnapshotChunk, ...]


class IndexSnapshot(BaseModel):
    """The index manifest: every document version and chunk ID with hashes, sorted.

    Two indexes built from the same manifest, bytes and chunker give byte-identical
    snapshots, which is how "a fresh run recreates the same manifest" is checked.
    """

    model_config = _STRICT

    snapshot_version: str
    strategy: str
    documents: tuple[SnapshotDocument, ...]

    def fingerprint(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode("utf-8")).hexdigest()


@dataclass
class DocumentIndex:
    """In-memory store of document versions and their chunks, keyed by tenant and document.

    Readers outside ingestion must go through `agentic_ai_lab.rag.access`, which filters by
    tenant, access label and status before any chunk text is returned.
    """

    chunker: Chunker = field(default_factory=StructuralChunker)
    limits: IngestionLimits = field(default_factory=IngestionLimits)
    _records: dict[str, IndexRecord] = field(default_factory=dict, init=False, repr=False)
    _events: list[IndexEvent] = field(default_factory=list, init=False, repr=False)

    # --- write paths ----------------------------------------------------------------------

    def ingest(self, entry: ManifestEntry, data: bytes) -> IngestOutcome:
        """Add, deduplicate or update one document version. Raises `IngestionError`."""
        try:
            outcome = self._ingest(entry, data)
        except IngestionError as err:
            self._record(IndexEvent("rejected", entry.source_uri, 0, err.code))
            raise
        self._record(IndexEvent(outcome.action, entry.source_uri, len(outcome.chunks_added)))
        return outcome

    def ingest_file(self, entry: ManifestEntry, base_dir: Path) -> IngestOutcome:
        """Read the entry's file from `base_dir` and ingest it."""
        try:
            try:
                data = read_source(entry, base_dir, self.limits)
            except IngestionError:
                raise
            except (OSError, ValueError, RuntimeError) as err:
                # Defence in depth: `read_source` already maps path errors, but a raw path
                # error must never end a batch, so it becomes a typed error here too.
                raise _unreadable(entry, err) from None
        except IngestionError as err:
            self._record(IndexEvent("rejected", entry.source_uri, 0, err.code))
            raise
        return self.ingest(entry, data)

    def ingest_manifest(
        self, manifest: PolicyManifest | Iterable[ManifestEntry], base_dir: Path
    ) -> BatchReport:
        """Ingest every entry in manifest order; failures are collected, not hidden."""
        entries = manifest.documents if isinstance(manifest, PolicyManifest) else manifest
        outcomes: list[IngestOutcome] = []
        failures: list[IngestFailure] = []
        for entry in entries:
            try:
                outcomes.append(self.ingest_file(entry, base_dir))
            except IngestionError as err:
                failures.append(
                    IngestFailure(source_uri=err.source, code=err.code, reason=err.reason)
                )
        return BatchReport(outcomes=tuple(outcomes), deleted=(), failures=tuple(failures))

    def delete(self, tenant_id: str, document_id: str) -> RemovalOutcome:
        """Remove a document and every one of its chunks."""
        key = document_key(tenant_id, document_id)
        record = self._records.pop(key, None)
        if record is None:
            raise DocumentNotFoundError(key, "document is not in the index")
        removed = tuple(chunk.chunk_id for chunk in record.chunks)
        self._record(IndexEvent("deleted", record.document.source_uri, len(removed)))
        return RemovalOutcome(
            action="deleted",
            document_key=key,
            source_uri=record.document.source_uri,
            chunk_ids=removed,
        )

    def block(self, tenant_id: str, document_id: str) -> RemovalOutcome:
        """Keep a document indexed but never return it (for example while under review).

        Blocking is sticky: a later ingest of the same document keeps it blocked. Only
        `delete` removes it.
        """
        key = document_key(tenant_id, document_id)
        record = self._records.get(key)
        if record is None:
            raise DocumentNotFoundError(key, "document is not in the index")
        self._records[key] = IndexRecord(record.document, record.chunks, "blocked")
        self._record(IndexEvent("blocked", record.document.source_uri, len(record.chunks)))
        return RemovalOutcome(
            action="blocked",
            document_key=key,
            source_uri=record.document.source_uri,
            chunk_ids=tuple(chunk.chunk_id for chunk in record.chunks),
        )

    def reconcile(self, manifest: PolicyManifest, base_dir: Path) -> BatchReport:
        """Make the index match the manifest: the highest listed version of each document is
        ingested (added, unchanged or updated) and indexed documents the manifest does not
        list are deleted. A document whose new version fails keeps its indexed version, and
        the failure is reported."""
        desired: dict[str, ManifestEntry] = {}
        for entry in manifest.documents:
            current = desired.get(entry.key)
            if current is None or entry.version > current.version:
                desired[entry.key] = entry
        report = self.ingest_manifest((desired[key] for key in sorted(desired)), base_dir=base_dir)
        deleted = tuple(
            self.delete(record.document.tenant_id, record.document.document_id)
            for key, record in sorted(self._records.items())
            if key not in desired
        )
        return BatchReport(outcomes=report.outcomes, deleted=deleted, failures=report.failures)

    # --- read paths for ingestion, tests and reports --------------------------------------

    def records(self) -> tuple[IndexRecord, ...]:
        """All records sorted by document key. Unfiltered: use `access` for callers."""
        return tuple(self._records[key] for key in sorted(self._records))

    def chunk_ids(self) -> tuple[str, ...]:
        return tuple(chunk.chunk_id for record in self.records() for chunk in record.chunks)

    @property
    def events(self) -> tuple[IndexEvent, ...]:
        return tuple(self._events)

    def snapshot(self) -> IndexSnapshot:
        documents = tuple(
            SnapshotDocument(
                tenant_id=r.document.tenant_id,
                document_id=r.document.document_id,
                version=r.document.version,
                title=r.document.title,
                source_uri=r.document.source_uri,
                content_hash=r.document.content_hash,
                access_label=r.document.metadata.access_label,
                status=r.status,
                chunks=tuple(
                    SnapshotChunk(
                        chunk_id=c.chunk_id,
                        content_hash=c.content_hash,
                        char_start=c.locator.char_start,
                        char_end=c.locator.char_end,
                    )
                    for c in r.chunks
                ),
            )
            for r in self.records()
        )
        return IndexSnapshot(
            snapshot_version=SNAPSHOT_VERSION, strategy=self.chunker.strategy, documents=documents
        )

    def check_invariants(self) -> tuple[str, ...]:
        """Problems found (empty when healthy): duplicate chunk IDs, chunks of another
        version or document, or chunk text that is not the source slice."""
        problems: list[str] = []
        ids = self.chunk_ids()
        if len(set(ids)) != len(ids):
            problems.append("duplicate chunk IDs")
        for key, record in self._records.items():
            document = record.document
            if key != document.key:
                problems.append(f"{key}: stored under the wrong key")
            for chunk in record.chunks:
                locator = chunk.locator
                if (
                    chunk.document_key != key
                    or chunk.version != document.version
                    or chunk.document_content_hash != document.content_hash
                    or document.text[locator.char_start : locator.char_end] != chunk.text
                ):
                    problems.append(f"{chunk.chunk_id}: stale or broken lineage")
        return tuple(problems)

    # --- internals ------------------------------------------------------------------------

    def _ingest(self, entry: ManifestEntry, data: bytes) -> IngestOutcome:
        check_format(entry, self.limits)
        check_bytes(entry, data, self.limits)
        existing = self._records.get(entry.key)
        previous_version = existing.document.version if existing else None
        if existing is not None:
            old = existing.document
            if entry.version < old.version:
                raise StaleVersionError(
                    entry.source_uri, f"version {old.version} is already indexed"
                )
            if entry.version == old.version and entry.content_hash != old.content_hash:
                raise VersionConflictError(
                    entry.source_uri, "same version was indexed with different bytes"
                )
            if entry.version == old.version:
                if _metadata(entry) == old.metadata and entry.title == old.title:
                    return IngestOutcome(
                        action="unchanged",
                        document_key=entry.key,
                        source_uri=entry.source_uri,
                        previous_version=previous_version,
                        chunks_added=(),
                        chunks_removed=(),
                    )
        document = build_document(entry, data, self.limits)
        chunks = chunk_document(document, self.chunker)
        removed = tuple(chunk.chunk_id for chunk in existing.chunks) if existing else ()
        status: DocumentStatus = existing.status if existing else "active"
        self._records[entry.key] = IndexRecord(document, chunks, status)
        if existing is None:
            action: IngestAction = "added"
        elif existing.document.version == entry.version:
            action = "metadata_updated"
        else:
            action = "updated"
        return IngestOutcome(
            action=action,
            document_key=entry.key,
            source_uri=make_source_uri(entry.tenant_id, entry.document_id, entry.version),
            previous_version=previous_version,
            chunks_added=tuple(chunk.chunk_id for chunk in chunks),
            chunks_removed=removed,
        )

    def _record(self, event: IndexEvent) -> None:
        self._events.append(event)
        if event.action == "rejected":
            _LOG.warning("rejected %s code=%s", event.source_uri, event.code)
        else:
            _LOG.info("%s %s chunks=%d", event.action, event.source_uri, event.chunk_count)
