"""SQLite storage for imports and transactions, using only the standard library.

Each import is written in one database transaction: the import row and all of its
transaction rows are committed together or not at all. Amounts are stored as text so the
exact Decimal value, including its scale, is kept.
"""

import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Protocol

from agentic_ai_lab.foundations.models import Transaction

_SCHEMA = """
CREATE TABLE IF NOT EXISTS imports (
    import_id TEXT PRIMARY KEY,
    fingerprint TEXT NOT NULL,
    transaction_count INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS transactions (
    transaction_id TEXT PRIMARY KEY,
    import_id TEXT NOT NULL REFERENCES imports (import_id),
    position INTEGER NOT NULL,
    account_id TEXT NOT NULL,
    posted_date TEXT NOT NULL,
    amount TEXT NOT NULL CHECK (typeof(amount) = 'text'),
    currency TEXT NOT NULL,
    merchant TEXT NOT NULL,
    reference TEXT,
    source_row INTEGER NOT NULL,
    UNIQUE (import_id, position)
);
"""


class RepositoryError(Exception):
    """Raised when the database cannot complete an operation. Nothing was written."""


class ImportAlreadyExistsError(Exception):
    """Raised by save_import when the import_id is already stored."""

    def __init__(self, existing: "StoredImport") -> None:
        super().__init__(f"import {existing.import_id} already exists")
        self.existing = existing


class TransactionIdClashError(Exception):
    """Raised by save_import when some transaction ids are already stored by another import.

    rows holds the 1-based CSV data rows of the clashing records.
    """

    def __init__(self, rows: Sequence[int]) -> None:
        super().__init__(f"{len(rows)} transaction ids are already stored")
        self.rows = tuple(rows)


@dataclass(frozen=True, slots=True)
class StoredImport:
    import_id: str
    fingerprint: str
    transaction_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class StoredTransaction:
    import_id: str
    transaction: Transaction


class TransactionRepository(Protocol):
    def initialize(self) -> None: ...

    def get_import(self, import_id: str) -> StoredImport | None: ...

    def save_import(
        self, import_id: str, fingerprint: str, transactions: Sequence[Transaction]
    ) -> StoredImport: ...

    def get_transaction(self, transaction_id: str) -> StoredTransaction | None: ...


class SqliteTransactionRepository:
    """TransactionRepository backed by a SQLite file. A new connection is used per call."""

    def __init__(self, db_path: Path, *, busy_timeout_s: float = 5.0) -> None:
        self._db_path = db_path
        self._busy_timeout_s = busy_timeout_s

    @property
    def db_path(self) -> Path:
        return self._db_path

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        try:
            connection = sqlite3.connect(
                self._db_path, timeout=self._busy_timeout_s, isolation_level=None
            )
        except sqlite3.Error as error:
            raise RepositoryError("could not open the database") from error
        with closing(connection):
            connection.execute("PRAGMA foreign_keys = ON")
            yield connection

    def initialize(self) -> None:
        """Create the parent directory and the tables if they do not exist."""
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with self._connect() as connection:
                connection.executescript(_SCHEMA)
        except sqlite3.Error as error:
            raise RepositoryError("could not create the schema") from error

    def get_import(self, import_id: str) -> StoredImport | None:
        try:
            with self._connect() as connection:
                return _read_import(connection, import_id)
        except sqlite3.Error as error:
            raise RepositoryError("could not read the import") from error

    def save_import(
        self, import_id: str, fingerprint: str, transactions: Sequence[Transaction]
    ) -> StoredImport:
        """Store an import and its transactions atomically.

        Raises ImportAlreadyExistsError if import_id is stored, TransactionIdClashError if
        any transaction id is stored, and RepositoryError for any database failure. In every
        error case the database transaction is rolled back and nothing is written.
        """
        try:
            with self._connect() as connection:
                # IMMEDIATE takes the write lock now, so the checks below and the inserts
                # see the same state even when two requests race.
                connection.execute("BEGIN IMMEDIATE")
                try:
                    stored = self._insert(connection, import_id, fingerprint, transactions)
                except BaseException:
                    connection.execute("ROLLBACK")
                    raise
                connection.execute("COMMIT")
                return stored
        except sqlite3.Error as error:
            raise RepositoryError("could not store the import") from error

    @staticmethod
    def _insert(
        connection: sqlite3.Connection,
        import_id: str,
        fingerprint: str,
        transactions: Sequence[Transaction],
    ) -> StoredImport:
        existing = _read_import(connection, import_id)
        if existing is not None:
            raise ImportAlreadyExistsError(existing)

        clashing_rows = [
            record.source_row
            for record in transactions
            if connection.execute(
                "SELECT 1 FROM transactions WHERE transaction_id = ?", (record.transaction_id,)
            ).fetchone()
            is not None
        ]
        if clashing_rows:
            raise TransactionIdClashError(clashing_rows)

        connection.execute(
            "INSERT INTO imports (import_id, fingerprint, transaction_count) VALUES (?, ?, ?)",
            (import_id, fingerprint, len(transactions)),
        )
        connection.executemany(
            "INSERT INTO transactions (transaction_id, import_id, position, account_id,"
            " posted_date, amount, currency, merchant, reference, source_row)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    record.transaction_id,
                    import_id,
                    position,
                    record.account_id,
                    record.posted_date.isoformat(),
                    str(record.amount),
                    record.currency,
                    record.merchant,
                    record.reference,
                    record.source_row,
                )
                for position, record in enumerate(transactions)
            ],
        )
        return StoredImport(
            import_id=import_id,
            fingerprint=fingerprint,
            transaction_ids=tuple(record.transaction_id for record in transactions),
        )

    def get_transaction(self, transaction_id: str) -> StoredTransaction | None:
        try:
            with self._connect() as connection:
                row = connection.execute(
                    "SELECT import_id, transaction_id, account_id, posted_date, amount,"
                    " currency, merchant, reference, source_row"
                    " FROM transactions WHERE transaction_id = ?",
                    (transaction_id,),
                ).fetchone()
        except sqlite3.Error as error:
            raise RepositoryError("could not read the transaction") from error
        if row is None:
            return None
        stored_import_id, txn_id, account_id, posted, amount, currency, merchant, ref, src = row
        transaction = Transaction(
            transaction_id=txn_id,
            account_id=account_id,
            posted_date=date.fromisoformat(posted),
            amount=Decimal(amount),
            currency=currency,
            merchant=merchant,
            reference=ref,
            source_row=src,
        )
        return StoredTransaction(import_id=stored_import_id, transaction=transaction)


def _read_import(connection: sqlite3.Connection, import_id: str) -> StoredImport | None:
    row = connection.execute(
        "SELECT fingerprint FROM imports WHERE import_id = ?", (import_id,)
    ).fetchone()
    if row is None:
        return None
    ids = connection.execute(
        "SELECT transaction_id FROM transactions WHERE import_id = ? ORDER BY position",
        (import_id,),
    ).fetchall()
    return StoredImport(
        import_id=import_id,
        fingerprint=row[0],
        transaction_ids=tuple(transaction_id for (transaction_id,) in ids),
    )
