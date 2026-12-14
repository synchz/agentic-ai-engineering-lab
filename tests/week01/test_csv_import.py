from __future__ import annotations

import dataclasses
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from labs.week01.csv_import import (
    EXPECTED_HEADER,
    CsvImportError,
    ImportResult,
    RowError,
    load_transactions,
)
from labs.week01.models import Transaction, sum_by_currency

FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "synthetic" / "transactions.csv"
HEADER = ",".join(EXPECTED_HEADER)


def row(
    transaction_id: str = "txn-1",
    account_id: str = "acct-demo-1",
    posted_date: str = "2026-12-01",
    amount: str = "1.00",
    currency: str = "GBP",
    merchant: str = "Example Shop",
    reference: str = "",
) -> str:
    return ",".join(
        [transaction_id, account_id, posted_date, amount, currency, merchant, reference]
    )


def write_csv(tmp_path: Path, *lines: str, header: str = HEADER) -> Path:
    path = tmp_path / "transactions.csv"
    path.write_text("\n".join([header, *lines]) + "\n", encoding="utf-8")
    return path


def single_error(path: Path) -> RowError:
    result = load_transactions(path)
    assert result.records == ()
    assert len(result.errors) == 1
    return result.errors[0]


# fixture


def test_fixture_records_and_errors() -> None:
    result = load_transactions(FIXTURE)
    assert [r.transaction_id for r in result.records] == [
        "txn-0001",
        "txn-0002",
        "txn-0003",
        "txn-0004",
        "txn-0005",
        "txn-0006",
        "txn-0012",
    ]
    assert [(e.row, e.field) for e in result.errors] == [
        (7, "transaction_id"),
        (8, "amount"),
        (9, "posted_date"),
        (10, "transaction_id"),
        (11, "amount"),
    ]


def test_fixture_totals() -> None:
    result = load_transactions(FIXTURE)
    assert sum_by_currency(result.records) == {
        "GBP": Decimal("2397.85"),
        "EUR": Decimal("0.30"),
    }


def test_fixture_errors_omit_rejected_values() -> None:
    result = load_transactions(FIXTURE)
    for error in result.errors:
        for raw in ["1,250.00", "2026-02-30", "NaN", "acct-demo"]:
            assert raw not in error.reason


def test_source_row_matches_data_row() -> None:
    result = load_transactions(FIXTURE)
    by_id = {r.transaction_id: r.source_row for r in result.records}
    assert by_id["txn-0001"] == 1
    assert by_id["txn-0012"] == 12


# money


def test_exact_decimal_sum(tmp_path: Path) -> None:
    path = write_csv(
        tmp_path,
        row(transaction_id="a", amount="0.10"),
        row(transaction_id="b", amount="0.20"),
    )
    result = load_transactions(path)
    amounts = [r.amount for r in result.records]
    assert amounts == [Decimal("0.10"), Decimal("0.20")]
    assert all(type(a) is Decimal for a in amounts)
    assert sum_by_currency(result.records) == {"GBP": Decimal("0.30")}
    assert str(sum_by_currency(result.records)["GBP"]) == "0.30"


def test_sign_convention(tmp_path: Path) -> None:
    path = write_csv(
        tmp_path,
        row(transaction_id="debit", amount="-19.99"),
        row(transaction_id="refund", amount="19.99"),
        row(transaction_id="plus", amount="+5.00"),
    )
    debit, refund, plus = load_transactions(path).records
    assert debit.amount < 0
    assert refund.amount > 0
    assert plus.amount == Decimal("5.00")
    assert sum_by_currency([debit, refund]) == {"GBP": Decimal("0.00")}


def test_mixed_currencies_separate(tmp_path: Path) -> None:
    path = write_csv(
        tmp_path,
        row(transaction_id="a", amount="1.00", currency="GBP"),
        row(transaction_id="b", amount="2.00", currency="EUR"),
        row(transaction_id="c", amount="3.00", currency="GBP"),
    )
    totals = sum_by_currency(load_transactions(path).records)
    assert totals == {"GBP": Decimal("4.00"), "EUR": Decimal("2.00")}


@pytest.mark.parametrize(
    "amount",
    ["NaN", "nan", "sNaN", "Infinity", "-Infinity", "inf", "1e3", "1,250.00", " 1.00", ""],
)
def test_bad_amounts_rejected(tmp_path: Path, amount: str) -> None:
    quoted = f'"{amount}"'
    error = single_error(write_csv(tmp_path, row(amount=quoted)))
    assert (error.row, error.field) == (1, "amount")
    if amount.strip():
        assert amount.strip() not in error.reason


# other fields


def test_missing_id(tmp_path: Path) -> None:
    error = single_error(write_csv(tmp_path, row(transaction_id="")))
    assert (error.row, error.field) == (1, "transaction_id")


@pytest.mark.parametrize(
    "value", ["2026-02-30", "2026/12/01", "20261201", "01-12-2026", "2026-12-01T00:00", ""]
)
def test_invalid_date(tmp_path: Path, value: str) -> None:
    error = single_error(write_csv(tmp_path, row(posted_date=value)))
    assert (error.row, error.field) == (1, "posted_date")
    if value:
        assert value not in error.reason


def test_valid_date_parsed(tmp_path: Path) -> None:
    (record,) = load_transactions(write_csv(tmp_path, row(posted_date="2026-12-31"))).records
    assert record.posted_date == date(2026, 12, 31)


def test_bad_currency_reported(tmp_path: Path) -> None:
    error = single_error(write_csv(tmp_path, row(currency="gbp")))
    assert error.field == "currency"


def test_reference_empty_becomes_none(tmp_path: Path) -> None:
    path = write_csv(
        tmp_path,
        row(transaction_id="a", reference=""),
        row(transaction_id="b", reference="ref-1"),
    )
    first, second = load_transactions(path).records
    assert first.reference is None
    assert second.reference == "ref-1"


def test_short_row_reported(tmp_path: Path) -> None:
    error = single_error(write_csv(tmp_path, "txn-1,acct-demo-1,2026-12-01,1.00,GBP"))
    assert (error.row, error.field) == (1, "merchant")


def test_long_row_reported(tmp_path: Path) -> None:
    error = single_error(write_csv(tmp_path, row() + ",surplus"))
    assert (error.row, error.field) == (1, "row")
    assert "surplus" not in error.reason


def test_valid_rows_kept_alongside_errors(tmp_path: Path) -> None:
    path = write_csv(
        tmp_path,
        row(transaction_id="a"),
        row(transaction_id="b", amount="bad"),
        row(transaction_id="c"),
    )
    result = load_transactions(path)
    assert [r.transaction_id for r in result.records] == ["a", "c"]
    assert [(e.row, e.field) for e in result.errors] == [(2, "amount")]


def test_blank_lines_skipped(tmp_path: Path) -> None:
    path = write_csv(tmp_path, row(transaction_id="a"), "", row(transaction_id="b", amount="x"))
    result = load_transactions(path)
    assert len(result.records) == 1
    assert result.errors[0].row == 2


# duplicates


def test_duplicate_ids_first_kept(tmp_path: Path) -> None:
    path = write_csv(
        tmp_path,
        row(transaction_id="dup", amount="1.00"),
        row(transaction_id="other"),
        row(transaction_id="dup", amount="2.00"),
        row(transaction_id="dup", amount="3.00"),
    )
    result = load_transactions(path)
    assert [(r.transaction_id, r.amount) for r in result.records] == [
        ("dup", Decimal("1.00")),
        ("other", Decimal("1.00")),
    ]
    assert result.errors == (
        RowError(3, "transaction_id", "duplicate of row 1, first occurrence kept"),
        RowError(4, "transaction_id", "duplicate of row 1, first occurrence kept"),
    )


def test_invalid_first_occurrence_does_not_block_later_valid_row(tmp_path: Path) -> None:
    path = write_csv(
        tmp_path,
        row(transaction_id="dup", amount="bad"),
        row(transaction_id="dup", amount="2.00"),
    )
    result = load_transactions(path)
    assert [r.amount for r in result.records] == [Decimal("2.00")]
    assert [(e.row, e.field) for e in result.errors] == [(1, "amount")]


# header


@pytest.mark.parametrize(
    ("header", "message"),
    [
        ("transaction_id,account_id,posted_date,amount,currency,merchant", "missing"),
        (HEADER + ",extra", "unexpected"),
        (HEADER.replace("merchant", "payee"), "missing"),
        (",".join(reversed(EXPECTED_HEADER)), "out of order"),
        (HEADER + ",reference", "duplicated"),
    ],
)
def test_bad_header_rejects_file(tmp_path: Path, header: str, message: str) -> None:
    path = write_csv(tmp_path, row(), header=header)
    with pytest.raises(CsvImportError, match=message):
        load_transactions(path)


def test_empty_file_rejected(tmp_path: Path) -> None:
    path = tmp_path / "empty.csv"
    path.write_text("", encoding="utf-8")
    with pytest.raises(CsvImportError, match="empty"):
        load_transactions(path)


def test_non_utf8_file_rejected(tmp_path: Path) -> None:
    path = tmp_path / "latin1.csv"
    path.write_bytes((HEADER + "\n" + row(merchant="Caf\xe9")).encode("latin-1"))
    with pytest.raises(CsvImportError, match="UTF-8"):
        load_transactions(path)


def test_import_error_is_value_error() -> None:
    assert issubclass(CsvImportError, ValueError)


def test_header_only_file(tmp_path: Path) -> None:
    result = load_transactions(write_csv(tmp_path))
    assert result == ImportResult(records=(), errors=())


# immutability


def test_result_is_immutable(tmp_path: Path) -> None:
    result = load_transactions(FIXTURE)
    assert type(result.records) is tuple
    assert type(result.errors) is tuple
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.records = ()  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.errors[0].reason = "changed"  # type: ignore[misc]
    record: Transaction = result.records[0]
    with pytest.raises(dataclasses.FrozenInstanceError):
        record.amount = Decimal("0")  # type: ignore[misc]


def test_repeated_loads_are_equal_and_independent() -> None:
    first = load_transactions(FIXTURE)
    second = load_transactions(FIXTURE)
    assert first == second
    assert first.records[0] is not second.records[0]
    sum_by_currency(first.records)
    assert first == second


def test_accepts_str_path() -> None:
    assert load_transactions(str(FIXTURE)) == load_transactions(FIXTURE)
