"""Import rules: size limit, fingerprint, idempotent retries and all or nothing writes."""

import hashlib
import logging
import re
from dataclasses import dataclass

from agentic_ai_lab.api.repository import (
    ImportAlreadyExistsError,
    StoredImport,
    TransactionIdClashError,
    TransactionRepository,
)
from agentic_ai_lab.api.schemas import TRANSACTION_ID_MAX_LENGTH, TRANSACTION_ID_PATTERN
from agentic_ai_lab.foundations.csv_import import CsvImportError, RowError, parse_transactions_csv
from agentic_ai_lab.foundations.models import Transaction

logger = logging.getLogger(__name__)


class ImportRejectedError(Exception):
    """Base class for import outcomes that the API reports as an error."""


class PayloadTooLargeError(ImportRejectedError):
    def __init__(self, limit_bytes: int) -> None:
        super().__init__(f"csv_text is larger than the limit of {limit_bytes} bytes")
        self.limit_bytes = limit_bytes


class InvalidCsvError(ImportRejectedError):
    """The CSV text as a whole cannot be parsed, for example because of a bad header."""


def invalid_rows_message(count: int) -> str:
    """The invalid_rows message, with "row is" for one row and "rows are" otherwise."""
    noun = "row is" if count == 1 else "rows are"
    return f"{count} {noun} invalid, nothing was imported"


class InvalidRowsError(ImportRejectedError):
    def __init__(self, errors: tuple[RowError, ...]) -> None:
        super().__init__(invalid_rows_message(len(errors)))
        self.errors = errors


class EmptyImportError(ImportRejectedError):
    def __init__(self) -> None:
        super().__init__("csv_text contains no transaction rows")


class ImportIdConflictError(ImportRejectedError):
    def __init__(self) -> None:
        super().__init__("import_id was already used with a different payload")


class TransactionConflictError(ImportRejectedError):
    def __init__(self, rows: tuple[int, ...]) -> None:
        super().__init__("some transaction ids are already stored by another import")
        self.rows = rows


@dataclass(frozen=True, slots=True)
class ImportOutcome:
    stored: StoredImport
    created: bool


def canonical_text(csv_text: str) -> str:
    """The text that is both fingerprinted and parsed: no byte order mark, LF line endings.

    Line endings inside quoted fields are normalised too, so a stored value always matches
    the fingerprint it was stored under.
    """
    return csv_text.removeprefix("﻿").replace("\r\n", "\n").replace("\r", "\n")


def canonical_payload(csv_text: str) -> bytes:
    """Canonical form used for the fingerprint: canonical_text encoded as UTF-8."""
    return canonical_text(csv_text).encode("utf-8")


def fingerprint(csv_text: str) -> str:
    return hashlib.sha256(canonical_payload(csv_text)).hexdigest()


_TRANSACTION_ID_RE = re.compile(TRANSACTION_ID_PATTERN)


def _lookup_id_problem(transaction_id: str) -> str | None:
    """Why GET /transactions/{transaction_id} could not reach this id, or None if it can.

    The reason never repeats the id itself.
    """
    if len(transaction_id) > TRANSACTION_ID_MAX_LENGTH:
        return f"must be at most {TRANSACTION_ID_MAX_LENGTH} characters"
    if _TRANSACTION_ID_RE.fullmatch(transaction_id) is None:
        return "must contain only letters, digits, '-' and '_'"
    return None


def _lookup_limit_errors(records: tuple[Transaction, ...]) -> tuple[RowError, ...]:
    """Reject ids that GET /transactions/{transaction_id} could never look up."""
    errors: list[RowError] = []
    for record in records:
        problem = _lookup_id_problem(record.transaction_id)
        if problem is not None:
            errors.append(RowError(record.source_row, "transaction_id", problem))
    return tuple(errors)


class ImportService:
    def __init__(self, repository: TransactionRepository, *, max_csv_bytes: int) -> None:
        self._repository = repository
        self._max_csv_bytes = max_csv_bytes

    def import_csv(self, import_id: str, csv_text: str) -> ImportOutcome:
        """Validate and store one import.

        A repeat of a stored import_id with the same fingerprint returns the stored result
        with created=False. Any invalid row rejects the whole import.
        """
        if len(csv_text.encode("utf-8")) > self._max_csv_bytes:
            logger.info("import %s rejected: payload too large", import_id)
            raise PayloadTooLargeError(self._max_csv_bytes)

        text = canonical_text(csv_text)
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        existing = self._repository.get_import(import_id)
        if existing is not None:
            return self._replay(existing, digest)

        try:
            result = parse_transactions_csv(text)
        except CsvImportError as error:
            logger.info("import %s rejected: invalid CSV", import_id)
            raise InvalidCsvError(str(error)) from None
        errors = sorted(
            (*result.errors, *_lookup_limit_errors(result.records)), key=lambda e: e.row
        )
        if errors:
            logger.info("import %s rejected: %d invalid rows", import_id, len(errors))
            raise InvalidRowsError(tuple(errors))
        if not result.records:
            logger.info("import %s rejected: no rows", import_id)
            raise EmptyImportError()

        try:
            stored = self._repository.save_import(import_id, digest, result.records)
        except ImportAlreadyExistsError as error:
            # Another request stored the same import_id after the first check.
            return self._replay(error.existing, digest)
        except TransactionIdClashError as error:
            logger.info("import %s rejected: transaction id clash", import_id)
            raise TransactionConflictError(error.rows) from None

        logger.info("import %s created with %d transactions", import_id, len(result.records))
        return ImportOutcome(stored=stored, created=True)

    def _replay(self, existing: StoredImport, digest: str) -> ImportOutcome:
        if existing.fingerprint != digest:
            logger.info("import %s rejected: import_id conflict", existing.import_id)
            raise ImportIdConflictError()
        logger.info("import %s replayed", existing.import_id)
        return ImportOutcome(stored=existing, created=False)
