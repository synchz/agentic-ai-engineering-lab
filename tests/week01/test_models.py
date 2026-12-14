from __future__ import annotations

import dataclasses
import decimal
from collections.abc import Iterator
from datetime import date, datetime
from decimal import Decimal, localcontext
from typing import Any

import pytest

from labs.week01.models import (
    DefaultTransactionValidator,
    RawTransaction,
    Transaction,
    TransactionValidationError,
    TransactionValidator,
    parse_amount,
    sum_by_currency,
    validate_transaction,
)


def make(**overrides: Any) -> Transaction:
    fields: dict[str, Any] = {
        "transaction_id": "txn-demo-001",
        "account_id": "acct-demo-01",
        "posted_date": date(2026, 1, 15),
        "amount": Decimal("10.50"),
        "currency": "USD",
        "merchant": "Example Shop",
        "source_row": 1,
    }
    fields.update(overrides)
    return Transaction(**fields)


def rejected_field(**overrides: Any) -> str:
    with pytest.raises(TransactionValidationError) as info:
        make(**overrides)
    return info.value.field


# construction and validation


def test_valid_credit_and_debit() -> None:
    credit = make(amount=Decimal("25.00"))
    debit = make(amount=Decimal("-25.00"))
    assert credit.amount > 0
    assert debit.amount < 0


def test_reference_default_and_present() -> None:
    assert make().reference is None
    assert make(reference="ref-demo-1").reference == "ref-demo-1"


def test_validate_returns_none_for_valid() -> None:
    assert validate_transaction(make()) is None


def test_zero_amount_accepted() -> None:
    assert make(amount=Decimal("0.00")).amount == 0


# parse_amount


def test_parse_and_sum_exact() -> None:
    a, b = parse_amount("0.10"), parse_amount("0.20")
    assert a + b == Decimal("0.30")
    total = sum_by_currency([make(amount=a), make(amount=b)])
    assert total == {"USD": Decimal("0.30")}


def test_scale_preserved() -> None:
    assert str(parse_amount("10.50")) == "10.50"
    assert str(parse_amount("-3")) == "-3"
    assert str(parse_amount("007.100")) == "7.100"


def test_sign_convention_and_mixed_total() -> None:
    assert parse_amount("+5.00") == Decimal("5.00")
    assert parse_amount("-5.00") == Decimal("-5.00")
    assert parse_amount("0") == 0
    txns = [make(amount=parse_amount("+5.00")), make(amount=parse_amount("-7.25"))]
    assert sum_by_currency(txns) == {"USD": Decimal("-2.25")}


@pytest.mark.parametrize(
    "value",
    [
        "",
        "   ",
        "abc",
        " 1.00",
        "1.00 ",
        "1,000.00",
        "1,00",
        "$1.00",
        "1e3",
        "1E3",
        "1_000",
        "١٢",
        "1.00\n",
        "1.",
        ".5",
        "--1",
        "+-1",
        "1.2.3",
        "NaN",
        "sNaN",
        "Infinity",
        "-Infinity",
        "inf",
        "nan",
        1.5,
        10,
        None,
        Decimal("1"),
    ],
)
def test_parse_amount_rejects(value: Any) -> None:
    with pytest.raises(TransactionValidationError) as info:
        parse_amount(value)
    assert info.value.field == "amount"


@pytest.mark.parametrize(
    "amount",
    [Decimal("NaN"), Decimal("sNaN"), Decimal("Infinity"), Decimal("-Infinity")],
)
def test_non_finite_decimal_rejected(amount: Decimal) -> None:
    assert rejected_field(amount=amount) == "amount"


@pytest.mark.parametrize("amount", [1.5, 10, "10.50", None, True])
def test_non_decimal_amount_rejected(amount: Any) -> None:
    assert rejected_field(amount=amount) == "amount"


# fields


@pytest.mark.parametrize("field", ["transaction_id", "account_id"])
@pytest.mark.parametrize("value", [None, "", "   ", " id-1", "id-1 ", "\tid-1", 5])
def test_required_ids_rejected(field: str, value: Any) -> None:
    assert rejected_field(**{field: value}) == field


def test_valid_iso_date_string_rejected() -> None:
    assert rejected_field(posted_date="2026-01-15") == "posted_date"


@pytest.mark.parametrize(
    "value",
    ["2026-02-30", "2026-01-15", None, datetime(2026, 1, 15, 12, 0)],
)
def test_bad_dates_rejected(value: Any) -> None:
    assert rejected_field(posted_date=value) == "posted_date"


@pytest.mark.parametrize("value", ["", "usd", "US", "USDX", "ÉUR", " USD", "USD ", None, 840])
def test_currency_rejected(value: Any) -> None:
    assert rejected_field(currency=value) == "currency"


@pytest.mark.parametrize("value", ["", "   ", " Shop", "Shop ", None])
def test_merchant_rejected(value: Any) -> None:
    assert rejected_field(merchant=value) == "merchant"


@pytest.mark.parametrize("value", ["", "   ", " ref", "ref ", 5])
def test_reference_rejected(value: Any) -> None:
    assert rejected_field(reference=value) == "reference"


@pytest.mark.parametrize("value", [0, -1, True, "1", 1.0, None])
def test_source_row_rejected(value: Any) -> None:
    assert rejected_field(source_row=value) == "source_row"


def test_first_invalid_field_wins() -> None:
    assert rejected_field(merchant="", currency="usd", transaction_id="") == "transaction_id"
    assert rejected_field(merchant="", currency="usd") == "currency"


# sum_by_currency


def test_mixed_currencies_separate() -> None:
    txns = [
        make(amount=Decimal("1.00"), currency="USD"),
        make(amount=Decimal("2.00"), currency="EUR"),
        make(amount=Decimal("3.00"), currency="USD"),
    ]
    assert sum_by_currency(txns) == {"USD": Decimal("4.00"), "EUR": Decimal("2.00")}


def test_empty_sum() -> None:
    assert sum_by_currency([]) == {}


def test_generator_consumed_once() -> None:
    def gen() -> Iterator[Transaction]:
        yield make(amount=Decimal("1.00"))
        yield make(amount=Decimal("2.00"))

    assert sum_by_currency(gen()) == {"USD": Decimal("3.00")}


def test_returns_plain_dict_and_no_dedup() -> None:
    txn = make()
    result = sum_by_currency([txn, txn])
    assert type(result) is dict
    assert result == {"USD": Decimal("21.00")}


def test_input_list_not_mutated() -> None:
    txns = [make(amount=Decimal("1.00")), make(amount=Decimal("2.00"), currency="EUR")]
    snapshot = list(txns)
    sum_by_currency(txns)
    assert txns == snapshot
    assert all(a is b for a, b in zip(txns, snapshot, strict=True))


def test_inexact_total_raises() -> None:
    big = make(amount=Decimal("1" + "0" * 27))
    small = make(amount=Decimal("0.1"))
    with pytest.raises(decimal.Inexact):
        sum_by_currency([big, small])


def test_caller_context_does_not_affect_result() -> None:
    txns = [make(amount=Decimal("12345.67")), make(amount=Decimal("1.00"))]
    with localcontext() as ctx:
        ctx.prec = 3
        result = sum_by_currency(txns)
    assert result == {"USD": Decimal("12346.67")}


# immutability and equality


def test_frozen() -> None:
    txn = make()
    with pytest.raises(dataclasses.FrozenInstanceError):
        txn.amount = Decimal("1.00")  # type: ignore[misc]


def test_replace_returns_new_instance() -> None:
    txn = make()
    other = dataclasses.replace(txn, merchant="Other Shop")
    assert other is not txn
    assert other.merchant == "Other Shop"
    assert txn.merchant == "Example Shop"


def test_invalid_replace_fails() -> None:
    with pytest.raises(TransactionValidationError) as info:
        dataclasses.replace(make(), currency="usd")
    assert info.value.field == "currency"


def test_equality() -> None:
    a, b = make(), make()
    assert a == b
    assert a is not b
    assert a != make(source_row=2)


def test_corrupted_instance_fails_direct_validation() -> None:
    txn = make()
    object.__setattr__(txn, "amount", 1.5)
    with pytest.raises(TransactionValidationError) as info:
        validate_transaction(txn)
    assert info.value.field == "amount"


# errors


def test_error_is_value_error_and_omits_value() -> None:
    secret = "zz-distinct-value-9137"
    with pytest.raises(ValueError) as info:
        parse_amount(secret)
    error = info.value
    assert isinstance(error, TransactionValidationError)
    assert error.field == "amount"
    assert error.reason
    assert secret not in str(error)
    assert "amount" in str(error)


def test_construction_error_omits_value() -> None:
    secret = "  padded-distinct-4821  "
    with pytest.raises(TransactionValidationError) as info:
        make(merchant=secret)
    assert "padded-distinct-4821" not in str(info.value)
    assert info.value.field == "merchant"


# raw record and validator protocol


def test_raw_transaction_keys() -> None:
    raw: RawTransaction = {
        "transaction_id": "txn-demo-001",
        "account_id": "acct-demo-01",
        "posted_date": "2026-01-15",
        "amount": "10.50",
        "currency": "USD",
        "merchant": "Example Shop",
    }
    assert RawTransaction.__required_keys__ == frozenset(raw)
    assert RawTransaction.__optional_keys__ == frozenset({"reference"})
    assert all(isinstance(v, str) for v in raw.values())
    assert parse_amount(raw["amount"]) == Decimal("10.50")


def test_default_validator_via_protocol() -> None:
    validator: TransactionValidator = DefaultTransactionValidator()
    assert validator.validate(make()) is None
    bad = make()
    object.__setattr__(bad, "currency", "usd")
    with pytest.raises(TransactionValidationError):
        validator.validate(bad)
