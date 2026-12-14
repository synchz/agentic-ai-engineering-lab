from __future__ import annotations

import sqlite3
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from agentic_ai_lab.api.repository import (
    ImportAlreadyExistsError,
    RepositoryError,
    SqliteTransactionRepository,
    TransactionIdClashError,
)
from agentic_ai_lab.api.service import (
    ImportIdConflictError,
    ImportService,
    canonical_payload,
    fingerprint,
)
from agentic_ai_lab.foundations.models import Transaction


def txn(transaction_id: str, amount: str = "10.50", source_row: int = 1) -> Transaction:
    return Transaction(
        transaction_id=transaction_id,
        account_id="acct-demo-1",
        posted_date=date(2026, 12, 1),
        amount=Decimal(amount),
        currency="GBP",
        merchant="Corner Grocer",
        source_row=source_row,
        reference="ref-1",
    )


@pytest.fixture
def repo(tmp_path: Path) -> SqliteTransactionRepository:
    repository = SqliteTransactionRepository(tmp_path / "repo.sqlite3")
    repository.initialize()
    return repository


def count(repo: SqliteTransactionRepository, table: str) -> int:
    with sqlite3.connect(repo.db_path) as connection:
        (value,) = connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
    return int(value)


def test_round_trip_keeps_exact_decimal(repo: SqliteTransactionRepository) -> None:
    repo.save_import("imp-1", "f" * 64, [txn("a", "10.50"), txn("b", "0.10", source_row=2)])
    stored = repo.get_transaction("a")
    assert stored is not None
    assert stored.import_id == "imp-1"
    assert stored.transaction == txn("a", "10.50")
    assert str(stored.transaction.amount) == "10.50"


def test_amount_column_holds_text(repo: SqliteTransactionRepository) -> None:
    repo.save_import("imp-1", "f" * 64, [txn("a", "0.10")])
    with sqlite3.connect(repo.db_path) as connection:
        kind, value = connection.execute(
            "SELECT typeof(amount), amount FROM transactions"
        ).fetchone()
    assert (kind, value) == ("text", "0.10")


def test_get_import_keeps_order(repo: SqliteTransactionRepository) -> None:
    repo.save_import("imp-1", "f" * 64, [txn("b"), txn("a", source_row=2)])
    stored = repo.get_import("imp-1")
    assert stored is not None
    assert stored.transaction_ids == ("b", "a")
    assert repo.get_import("missing") is None


def test_duplicate_import_id_raises(repo: SqliteTransactionRepository) -> None:
    repo.save_import("imp-1", "f" * 64, [txn("a")])
    with pytest.raises(ImportAlreadyExistsError) as raised:
        repo.save_import("imp-1", "e" * 64, [txn("b")])
    assert raised.value.existing.fingerprint == "f" * 64
    assert count(repo, "transactions") == 1


def test_transaction_id_clash_writes_nothing(repo: SqliteTransactionRepository) -> None:
    repo.save_import("imp-1", "f" * 64, [txn("a")])
    with pytest.raises(TransactionIdClashError) as raised:
        repo.save_import("imp-2", "e" * 64, [txn("new"), txn("a", source_row=2)])
    assert raised.value.rows == (2,)
    assert repo.get_import("imp-2") is None
    assert repo.get_transaction("new") is None


def test_failure_mid_insert_rolls_back_everything(repo: SqliteTransactionRepository) -> None:
    # A trigger makes the database reject the third row, after two rows were inserted.
    with sqlite3.connect(repo.db_path) as connection:
        connection.execute(
            "CREATE TRIGGER fail_on_boom BEFORE INSERT ON transactions"
            " WHEN NEW.transaction_id = 'boom'"
            " BEGIN SELECT RAISE(ABORT, 'simulated failure'); END"
        )
    records = [txn("a"), txn("b", source_row=2), txn("boom", source_row=3), txn("c", source_row=4)]
    with pytest.raises(RepositoryError):
        repo.save_import("imp-1", "f" * 64, records)
    assert count(repo, "transactions") == 0
    assert count(repo, "imports") == 0

    # The same import_id still works once the cause is gone.
    repo.save_import("imp-1", "f" * 64, [txn("a")])
    assert count(repo, "transactions") == 1


def test_unopenable_database_raises_repository_error(tmp_path: Path) -> None:
    directory = tmp_path / "is-a-directory"
    directory.mkdir()
    repository = SqliteTransactionRepository(directory)
    with pytest.raises(RepositoryError):
        repository.initialize()


def test_initialize_is_repeatable(repo: SqliteTransactionRepository) -> None:
    repo.save_import("imp-1", "f" * 64, [txn("a")])
    repo.initialize()
    assert count(repo, "transactions") == 1


# service level fingerprint and replay


def test_fingerprint_is_sha256_of_canonical_payload() -> None:
    assert canonical_payload("﻿a,b\r\nc,d\r\n") == b"a,b\nc,d\n"
    assert fingerprint("a\r\n") == fingerprint("a\n")
    assert fingerprint("a\n") != fingerprint("b\n")
    assert len(fingerprint("a")) == 64


def test_service_replay_and_conflict(repo: SqliteTransactionRepository) -> None:
    service = ImportService(repo, max_csv_bytes=10_000)
    text = (
        "transaction_id,account_id,posted_date,amount,currency,merchant,reference\n"
        "a,acct-demo-1,2026-12-01,1.00,GBP,Corner Grocer,\n"
    )
    first = service.import_csv("imp-1", text)
    second = service.import_csv("imp-1", text)
    assert first.created is True
    assert second.created is False
    assert first.stored == second.stored
    with pytest.raises(ImportIdConflictError):
        service.import_csv("imp-1", text.replace("1.00", "2.00"))
