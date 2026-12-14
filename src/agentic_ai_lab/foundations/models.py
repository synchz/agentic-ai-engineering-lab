"""Typed domain models and validation for synthetic bank-style transactions."""

import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from decimal import Context, Decimal, Inexact, InvalidOperation, Overflow, localcontext
from typing import NotRequired, Protocol, TypedDict

_AMOUNT_PATTERN = re.compile(r"[+-]?[0-9]+(\.[0-9]+)?")
_CURRENCY_PATTERN = re.compile(r"[A-Z]{3}")


class TransactionValidationError(ValueError):
    """Raised when a field breaks a rule. The message never contains the rejected value."""

    def __init__(self, field: str, reason: str) -> None:
        super().__init__(f"{field}: {reason}")
        self.field = field
        self.reason = reason


class RawTransaction(TypedDict):
    """Unparsed record shape: every value is a string."""

    transaction_id: str
    account_id: str
    posted_date: str
    amount: str
    currency: str
    merchant: str
    reference: NotRequired[str]


@dataclass(frozen=True, slots=True, kw_only=True)
class Transaction:
    """A validated transaction.

    A positive amount is a credit, a negative amount is a debit and zero is neutral.
    All records are synthetic.
    """

    transaction_id: str
    account_id: str
    posted_date: date
    amount: Decimal
    currency: str
    merchant: str
    source_row: int
    reference: str | None = None

    def __post_init__(self) -> None:
        validate_transaction(self)


class TransactionValidator(Protocol):
    def validate(self, transaction: Transaction) -> None: ...


class DefaultTransactionValidator:
    """Validator that applies the standard rules in validate_transaction."""

    def validate(self, transaction: Transaction) -> None:
        validate_transaction(transaction)


def parse_amount(value: str) -> Decimal:
    """Parse a plain decimal string such as "10.50" or "-3" without losing scale."""
    if not isinstance(value, str):
        raise TransactionValidationError("amount", "must be a string")
    if _AMOUNT_PATTERN.fullmatch(value) is None:
        raise TransactionValidationError(
            "amount", "must be a plain decimal number with an optional sign"
        )
    return Decimal(value)


def _check_text(field: str, value: object) -> None:
    if not isinstance(value, str):
        raise TransactionValidationError(field, "must be a string")
    if not value.strip():
        raise TransactionValidationError(field, "must not be blank")
    if value != value.strip():
        raise TransactionValidationError(field, "must not have leading or trailing whitespace")


def validate_transaction(transaction: Transaction) -> None:
    """Raise TransactionValidationError for the first invalid field, else return None."""
    _check_text("transaction_id", transaction.transaction_id)
    _check_text("account_id", transaction.account_id)

    # datetime is a subclass of date, so require the exact type.
    if type(transaction.posted_date) is not date:
        raise TransactionValidationError("posted_date", "must be a datetime.date")

    amount = transaction.amount
    if not isinstance(amount, Decimal):
        raise TransactionValidationError("amount", "must be a Decimal")
    if not amount.is_finite():
        raise TransactionValidationError("amount", "must be finite")

    currency = transaction.currency
    if not isinstance(currency, str) or _CURRENCY_PATTERN.fullmatch(currency) is None:
        raise TransactionValidationError("currency", "must be three uppercase ASCII letters")

    _check_text("merchant", transaction.merchant)

    source_row = transaction.source_row
    if type(source_row) is not int or source_row < 1:
        raise TransactionValidationError("source_row", "must be an integer of at least 1")

    if transaction.reference is not None:
        _check_text("reference", transaction.reference)


def sum_by_currency(transactions: Iterable[Transaction]) -> dict[str, Decimal]:
    """Return signed totals per currency. Currencies are never combined or converted.

    Arithmetic is exact: a total that needs more than 28 digits raises decimal.Inexact.
    """
    context = Context(prec=28, traps=[Inexact, InvalidOperation, Overflow])
    totals: dict[str, Decimal] = {}
    with localcontext(context):
        for transaction in transactions:
            totals[transaction.currency] = (
                totals.get(transaction.currency, Decimal(0)) + transaction.amount
            )
    return totals
