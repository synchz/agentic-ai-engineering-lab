"""Parse synthetic transactions from CSV text or a CSV file into validated records.

Validation happens per row. Rows that break a rule are returned as RowError values and
valid rows are still returned, so one bad line never hides the rest of the file. Input
whose header does not match EXPECTED_HEADER exactly is rejected as a whole with
CsvImportError. parse_transactions_csv is the single parser; load_transactions reads a
file and passes its text to it.
"""

import csv
import io
import re
from dataclasses import dataclass
from datetime import date
from os import PathLike
from pathlib import Path

from agentic_ai_lab.foundations.models import (
    Transaction,
    TransactionValidationError,
    parse_amount,
)

EXPECTED_HEADER: tuple[str, ...] = (
    "transaction_id",
    "account_id",
    "posted_date",
    "amount",
    "currency",
    "merchant",
    "reference",
)

_ISO_DATE_PATTERN = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


class CsvImportError(ValueError):
    """Raised when the file as a whole cannot be imported, for example a bad header."""


@dataclass(frozen=True, slots=True)
class RowError:
    """Why one data row was rejected.

    row is the 1-based data row number: the header is not counted, so the first line
    after the header is row 1. Blank lines are skipped and not counted. The reason
    never contains the rejected value.
    """

    row: int
    field: str
    reason: str


@dataclass(frozen=True, slots=True)
class ImportResult:
    """Accepted records and rejected rows, both in file order."""

    records: tuple[Transaction, ...]
    errors: tuple[RowError, ...]


def _parse_date(value: str) -> date:
    # date.fromisoformat also accepts forms such as "20261201", so check the shape first.
    if _ISO_DATE_PATTERN.fullmatch(value) is None:
        raise TransactionValidationError("posted_date", "must be an ISO date YYYY-MM-DD")
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise TransactionValidationError("posted_date", "is not a real calendar date") from None


def _check_header(fieldnames: list[str] | None) -> None:
    if fieldnames is None:
        raise CsvImportError("file is empty, expected a header row")
    if tuple(fieldnames) == EXPECTED_HEADER:
        return
    missing = [name for name in EXPECTED_HEADER if name not in fieldnames]
    extra = [name for name in fieldnames if name not in EXPECTED_HEADER]
    details = []
    if missing:
        details.append(f"missing columns: {', '.join(missing)}")
    if extra:
        details.append(f"unexpected columns: {', '.join(extra)}")
    if not details:
        details.append("columns are duplicated or out of order")
    expected = ",".join(EXPECTED_HEADER)
    raise CsvImportError(f"bad header ({'; '.join(details)}), expected: {expected}")


def _parse_row(row_number: int, row: dict[str | None, str | None]) -> Transaction:
    if None in row:
        raise TransactionValidationError("row", "has more values than the header")
    values: dict[str, str] = {}
    for name in EXPECTED_HEADER:
        value = row.get(name)
        if value is None:
            raise TransactionValidationError(name, "value is missing from the row")
        values[name] = value

    posted_date = _parse_date(values["posted_date"])
    amount = parse_amount(values["amount"])
    return Transaction(
        transaction_id=values["transaction_id"],
        account_id=values["account_id"],
        posted_date=posted_date,
        amount=amount,
        currency=values["currency"],
        merchant=values["merchant"],
        source_row=row_number,
        reference=values["reference"] or None,
    )


def load_transactions(path: str | PathLike[str]) -> ImportResult:
    """Read a UTF-8 transactions CSV file and parse it with parse_transactions_csv."""
    try:
        text = Path(path).read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        raise CsvImportError("file is not valid UTF-8") from None
    return parse_transactions_csv(text)


def parse_transactions_csv(text: str) -> ImportResult:
    """Parse transactions CSV text and return valid records plus per-row errors.

    A leading byte order mark is ignored. The header must equal EXPECTED_HEADER exactly;
    otherwise CsvImportError is raised and nothing is returned. After that, each data row
    is parsed on its own:

    - posted_date must be YYYY-MM-DD, amount must pass parse_amount, and the record
      must pass validate_transaction. The first failing field is reported.
    - An empty reference becomes None.
    - If a transaction_id was already accepted, the later row is reported as an error
      and the first occurrence is kept. Nothing is overwritten.

    Invalid rows become RowError entries and valid rows are still returned. Errors
    name the row, field and reason but never include the rejected value.
    """
    records: list[Transaction] = []
    errors: list[RowError] = []
    first_seen: dict[str, int] = {}

    try:
        handle = io.StringIO(text.removeprefix("﻿"), newline="")
        reader = csv.DictReader(handle, strict=True)
        _check_header(reader.fieldnames)
        for row_number, row in enumerate(reader, start=1):
            try:
                transaction = _parse_row(row_number, row)
            except TransactionValidationError as error:
                errors.append(RowError(row_number, error.field, error.reason))
                continue
            earlier = first_seen.get(transaction.transaction_id)
            if earlier is not None:
                reason = f"duplicate of row {earlier}, first occurrence kept"
                errors.append(RowError(row_number, "transaction_id", reason))
                continue
            first_seen[transaction.transaction_id] = row_number
            records.append(transaction)
    except csv.Error as error:
        raise CsvImportError(f"file is not valid CSV: {error}") from None

    return ImportResult(records=tuple(records), errors=tuple(errors))
