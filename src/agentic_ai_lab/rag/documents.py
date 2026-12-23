"""The Week 05 document contract: manifest, `Document`, `Chunk`, stable IDs and locators.

Identity comes from the validated manifest, never from a file name. A manifest entry names
the tenant, document ID, version and the SHA-256 of the exact file bytes; the ingestion step
refuses a file whose bytes do not match that hash, so renaming or swapping a file cannot
give it another document's identity.

IDs are plain, readable strings built only from manifest values:

- document key: `tenant-a/policy-01` (tenant plus document ID, so the same document ID or
  title in two tenants never collides)
- source URI: `synthetic://tenant-a/policy-01/v1` (bound to one version)
- source locator: `synthetic://tenant-a/policy-01/v1#section-2` or `...#page-1` for a PDF
- chunk ID: `tenant-a/policy-01/v1/structural-400/0002` (version and chunker settings are
  part of the ID, so a new version or a different chunker never reuses an old chunk ID)

Lengths and offsets are counted in characters (Python `str` code points) of the normalized
document text, never in bytes or tokens.
"""

from __future__ import annotations

import hashlib
import re
from datetime import date
from pathlib import Path, PurePosixPath
from typing import Annotated, Final, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    model_validator,
)

from agentic_ai_lab.models.strict_json import (
    StrictJsonError,
    describe_validation_error,
    loads_strict,
)
from agentic_ai_lab.rag.errors import ManifestError

_STRICT = ConfigDict(strict=True, extra="forbid", frozen=True)

SOURCE_SCHEME: Final = "synthetic"
MAX_TITLE_CHARS: Final = 120
MAX_MANIFEST_DOCUMENTS: Final = 200

_INVALID_PATH_CHARS: Final = re.compile(r"[\x00-\x1f\x7f]")
"""NUL and the other ASCII control characters, which no manifest path may contain. A string
that cannot be encoded as UTF-8 (a lone surrogate) is already rejected by the `str` field
itself, and the strict JSON reader rejects it in a manifest file."""

Slug = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9-]{0,31}$")]
"""Tenant and document IDs: lower-case ASCII letters, digits and hyphens, at most 32."""
TenantId = Slug
DocumentId = Slug
Version = Annotated[int, Field(ge=1, le=9999)]
ContentHash = Annotated[str, StringConstraints(pattern=r"^sha256:[0-9a-f]{64}$")]
Title = Annotated[
    str, StringConstraints(min_length=1, max_length=MAX_TITLE_CHARS, pattern=r"^\S(.*\S)?$")
]
Owner = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9-]{0,63}$")]
AccessLabel = Literal["internal", "restricted"]
"""`internal`: any principal of the tenant. `restricted`: only principals granted the label."""
StrategyId = Annotated[str, StringConstraints(pattern=r"^[a-z]+(-[0-9]+)+$")]

_SOURCE_URI = re.compile(r"^synthetic://([a-z][a-z0-9-]{0,31})/([a-z][a-z0-9-]{0,31})/v([0-9]+)$")


def sha256_digest(data: bytes) -> str:
    """The content hash format used everywhere: `sha256:` plus 64 lower-case hex digits."""
    return "sha256:" + hashlib.sha256(data).hexdigest()


def text_digest(text: str) -> str:
    """Content hash of a text, over its UTF-8 bytes."""
    return sha256_digest(text.encode("utf-8"))


def document_key(tenant_id: str, document_id: str) -> str:
    """Stable identity of a document across versions: `tenant-a/policy-01`."""
    return f"{tenant_id}/{document_id}"


def make_source_uri(tenant_id: str, document_id: str, version: int) -> str:
    """Version-bound source ID: `synthetic://tenant-a/policy-01/v1`."""
    return f"{SOURCE_SCHEME}://{tenant_id}/{document_id}/v{version}"


def make_chunk_id(
    tenant_id: str, document_id: str, version: int, strategy: str, ordinal: int
) -> str:
    """Stable, version-bound chunk ID: `tenant-a/policy-01/v1/structural-400/0002`.

    Same manifest entry, same bytes and same chunker settings always give the same IDs.
    """
    return f"{tenant_id}/{document_id}/v{version}/{strategy}/{ordinal:04d}"


class ManifestEntry(BaseModel):
    """One document version as declared by the manifest, the only source of identity."""

    model_config = _STRICT

    tenant_id: TenantId
    document_id: DocumentId
    version: Version
    title: Title
    owner: Owner
    access_label: AccessLabel
    revision_date: date
    media_type: Annotated[str, StringConstraints(min_length=1, max_length=64)]
    """Checked against the format allowlist at ingestion, so an unsupported type fails there
    with a typed error instead of rejecting the whole manifest."""
    path: Annotated[str, StringConstraints(min_length=1, max_length=200)]
    source_uri: str
    content_hash: ContentHash

    @model_validator(mode="after")
    def _check_identity(self) -> ManifestEntry:
        expected = make_source_uri(self.tenant_id, self.document_id, self.version)
        if self.source_uri != expected:
            raise ValueError("source_uri must equal synthetic://<tenant>/<document>/v<version>")
        if _INVALID_PATH_CHARS.search(self.path):
            raise ValueError(
                "path must not contain NUL or other control characters (U+0000-U+001F, U+007F)"
            )
        pure = PurePosixPath(self.path)
        if "\\" in self.path or pure.is_absolute() or ".." in pure.parts or str(pure) != self.path:
            raise ValueError("path must be a plain relative POSIX path inside the manifest folder")
        return self

    @property
    def key(self) -> str:
        return document_key(self.tenant_id, self.document_id)


class PolicyManifest(BaseModel):
    """A versioned list of document versions. Identities and paths are unique."""

    model_config = _STRICT

    manifest_version: Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9-]*-v[0-9]+$")]
    documents: Annotated[
        tuple[ManifestEntry, ...], Field(min_length=1, max_length=MAX_MANIFEST_DOCUMENTS)
    ]

    @model_validator(mode="after")
    def _unique(self) -> PolicyManifest:
        identities = [(d.tenant_id, d.document_id, d.version) for d in self.documents]
        if len(set(identities)) != len(identities):
            raise ValueError("each tenant, document_id and version must appear once")
        paths = [d.path for d in self.documents]
        if len(set(paths)) != len(paths):
            raise ValueError("each path must appear once")
        return self


def parse_manifest(text: str, source: str = "manifest") -> PolicyManifest:
    """Validate manifest JSON text. Raises `ManifestError`; nothing partial is returned."""
    try:
        loads_strict(text)
    except StrictJsonError as err:
        reason = "malformed JSON" if err.reason == "invalid_json" else err.reason.replace("_", " ")
        raise ManifestError(source, reason) from None
    try:
        return PolicyManifest.model_validate_json(text)
    except ValidationError as err:
        raise ManifestError(source, describe_validation_error(err)) from None


def load_manifest(path: Path) -> PolicyManifest:
    """Read and validate a manifest file."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise ManifestError(str(path), "file not found") from None
    except (OSError, UnicodeDecodeError) as err:
        raise ManifestError(str(path), f"cannot be read ({type(err).__name__})") from None
    return parse_manifest(text, source=path.name)


class NormalizationReport(BaseModel):
    """What normalization changed, so it is visible instead of silent.

    Text is decoded as UTF-8, a leading byte order mark is removed, CRLF and CR line endings
    become LF, and the result is put in Unicode normalization form NFC (canonical
    composition, which does not change meaning; NFKC is not used because it rewrites
    characters such as superscripts and full-width digits).
    """

    model_config = _STRICT

    form: Literal["NFC"] = "NFC"
    bom_removed: bool
    line_endings_converted: Annotated[int, Field(ge=0)]
    unicode_changed: bool
    """True when NFC changed at least one character (for example `e` + combining accent)."""

    @property
    def changed(self) -> bool:
        return self.bom_removed or self.line_endings_converted > 0 or self.unicode_changed


class Section(BaseModel):
    """One extracted record with provenance: a Markdown heading section, a plain-text
    paragraph or a PDF page. Offsets are characters of the normalized document text."""

    model_config = _STRICT

    index: Annotated[int, Field(ge=1)]
    heading: str | None
    level: Annotated[int, Field(ge=0, le=6)]
    """Markdown heading level 1 to 6; 0 when the section has no heading."""
    page: Annotated[int, Field(ge=1)] | None
    char_start: Annotated[int, Field(ge=0)]
    char_end: Annotated[int, Field(ge=0)]

    @model_validator(mode="after")
    def _ordered(self) -> Section:
        if self.char_end <= self.char_start:
            raise ValueError("a section must not be empty")
        return self


class DocumentMetadata(BaseModel):
    """Manifest metadata carried by every chunk, so filtering never needs the document."""

    model_config = _STRICT

    owner: Owner
    access_label: AccessLabel
    revision_date: date
    media_type: str


class Document(BaseModel):
    """A parsed document version. `text` is normalized; offsets refer to it."""

    model_config = _STRICT

    tenant_id: TenantId
    document_id: DocumentId
    version: Version
    title: Title
    source_uri: str
    content_hash: ContentHash
    """SHA-256 of the raw file bytes, checked against the manifest."""
    text: Annotated[str, StringConstraints(min_length=1)]
    sections: Annotated[tuple[Section, ...], Field(min_length=1)]
    metadata: DocumentMetadata
    normalization: NormalizationReport
    page_count: Annotated[int, Field(ge=1)] | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Document:
        if self.source_uri != make_source_uri(self.tenant_id, self.document_id, self.version):
            raise ValueError("source_uri does not match tenant, document and version")
        previous_end = 0
        for position, section in enumerate(self.sections, start=1):
            if section.index != position:
                raise ValueError("sections must be numbered 1, 2, 3, ... in order")
            if section.char_start < previous_end or section.char_end > len(self.text):
                raise ValueError("sections must be ordered, non-overlapping and inside the text")
            previous_end = section.char_end
        return self

    @property
    def key(self) -> str:
        return document_key(self.tenant_id, self.document_id)

    def section(self, index: int) -> Section:
        return self.sections[index - 1]


class SourceLocator(BaseModel):
    """Where a chunk came from: version-bound source URI, section or page, and offsets."""

    model_config = _STRICT

    source_uri: str
    section_index: Annotated[int, Field(ge=1)]
    section_heading: str | None
    page: Annotated[int, Field(ge=1)] | None
    char_start: Annotated[int, Field(ge=0)]
    char_end: Annotated[int, Field(ge=1)]

    @property
    def uri(self) -> str:
        """`synthetic://tenant-a/policy-01/v1#section-2`, or `#page-1` for a PDF page."""
        if self.page is not None:
            return f"{self.source_uri}#page-{self.page}"
        return f"{self.source_uri}#section-{self.section_index}"


class Chunk(BaseModel):
    """One retrievable piece of a document version.

    `text` is exactly `document.text[locator.char_start:locator.char_end]`; nothing is added
    (no repeated heading, no summary), so every chunk can be traced back character by
    character. Its text is untrusted data, never an instruction.
    """

    model_config = _STRICT

    chunk_id: str
    tenant_id: TenantId
    document_id: DocumentId
    version: Version
    title: Title
    strategy: StrategyId
    ordinal: Annotated[int, Field(ge=0)]
    text: Annotated[str, StringConstraints(min_length=1)]
    locator: SourceLocator
    sections_spanned: Annotated[tuple[int, ...], Field(min_length=1)]
    content_hash: ContentHash
    """SHA-256 of the chunk text (UTF-8)."""
    document_content_hash: ContentHash
    metadata: DocumentMetadata

    @model_validator(mode="after")
    def _consistent(self) -> Chunk:
        expected = make_chunk_id(
            self.tenant_id, self.document_id, self.version, self.strategy, self.ordinal
        )
        if self.chunk_id != expected:
            raise ValueError("chunk_id must be built from tenant, document, version, strategy")
        if self.locator.source_uri != make_source_uri(
            self.tenant_id, self.document_id, self.version
        ):
            raise ValueError("locator source_uri does not match the chunk's document version")
        if len(self.text) != self.locator.char_end - self.locator.char_start:
            raise ValueError("text length must equal the locator span")
        if self.content_hash != text_digest(self.text):
            raise ValueError("content_hash does not match the chunk text")
        return self

    @property
    def document_key(self) -> str:
        return document_key(self.tenant_id, self.document_id)


def check_lineage(document: Document, chunk: Chunk) -> bool:
    """True when the chunk belongs to this document version and equals its source slice."""
    locator = chunk.locator
    return (
        chunk.tenant_id == document.tenant_id
        and chunk.document_id == document.document_id
        and chunk.version == document.version
        and chunk.document_content_hash == document.content_hash
        and document.text[locator.char_start : locator.char_end] == chunk.text
        and all(1 <= i <= len(document.sections) for i in chunk.sections_spanned)
    )
