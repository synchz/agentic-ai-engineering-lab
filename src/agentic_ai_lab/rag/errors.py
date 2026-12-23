"""Typed ingestion errors.

Every error has a stable `code` and names the source it concerns, never its contents: a
message may say "tenant-a/policy-01 v1: file is empty" but never quotes text from a document.
Callers branch on the exception class or `code`, not on the message.
"""

from __future__ import annotations

from typing import Final, Literal

ErrorCode = Literal[
    "manifest_invalid",
    "unsupported_format",
    "source_not_found",
    "source_unreadable",
    "empty",
    "too_large",
    "malformed",
    "no_text_layer",
    "hash_mismatch",
    "version_conflict",
    "stale_version",
    "not_found",
]

ERROR_CODES: Final[tuple[ErrorCode, ...]] = (
    "manifest_invalid",
    "unsupported_format",
    "source_not_found",
    "source_unreadable",
    "empty",
    "too_large",
    "malformed",
    "no_text_layer",
    "hash_mismatch",
    "version_conflict",
    "stale_version",
    "not_found",
)


class IngestionError(ValueError):
    """Base class. `source` is a source ID such as `synthetic://tenant-a/policy-01/v1`."""

    code: ErrorCode = "malformed"

    def __init__(self, source: str, reason: str) -> None:
        super().__init__(f"{source}: {reason}")
        self.source = source
        self.reason = reason


class ManifestError(IngestionError):
    """The manifest as a whole is invalid; nothing from it is ingested."""

    code = "manifest_invalid"


class UnsupportedFormatError(IngestionError):
    """The declared media type or file extension is not on the allowlist."""

    code = "unsupported_format"


class SourceNotFoundError(IngestionError):
    """The manifest points at a file that does not exist or is outside the fixture folder."""

    code = "source_not_found"


class SourceUnreadableError(IngestionError):
    """The manifest path cannot be used on this filesystem: an invalid character such as NUL,
    a name that is too long, a permission error or a symlink loop. The message names the
    error type only, never the path."""

    code = "source_unreadable"


class EmptyDocumentError(IngestionError):
    """The file has no bytes, or no text after normalization."""

    code = "empty"


class OversizedDocumentError(IngestionError):
    """The file is larger than the configured byte limit, or a PDF has too many pages."""

    code = "too_large"


class MalformedDocumentError(IngestionError):
    """The bytes cannot be decoded or parsed as the declared format."""

    code = "malformed"


class NoTextLayerError(IngestionError):
    """A PDF page has no extractable text, for example a scan. OCR is not supported."""

    code = "no_text_layer"


class ContentHashMismatchError(IngestionError):
    """The file bytes do not match the content hash the manifest declares for them."""

    code = "hash_mismatch"


class VersionConflictError(IngestionError):
    """The same document version was ingested before with different bytes."""

    code = "version_conflict"


class StaleVersionError(IngestionError):
    """The version is older than the one already indexed."""

    code = "stale_version"


class DocumentNotFoundError(IngestionError):
    """The document is not in the index (for delete or block)."""

    code = "not_found"
