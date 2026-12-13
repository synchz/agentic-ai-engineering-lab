# Week 01: typed Python transaction lab

A small, fully typed Python module set for synthetic bank-style transactions. It covers the
foundations later weeks build on: validated immutable records, exact money arithmetic,
strict CSV import with per-row errors, and async code with timeouts and clean cancellation.

All data is synthetic. No network access is used.

## What is here

| File | Purpose |
| ---- | ------- |
| `models.py` | `Transaction` frozen dataclass, `parse_amount`, `validate_transaction`, `sum_by_currency` |
| `csv_import.py` | `load_transactions(path)` returns an `ImportResult` with valid records and per-row errors |
| `async_fetch.py` | Simulated merchant metadata lookup with per-call timeouts and a `TaskGroup` fan-out |
| `demo.py` | Runs the whole flow on `fixtures/synthetic/transactions.csv` |

## How to run

```bash
uv sync --locked
uv run python -m labs.week01.demo
uv run pytest -q tests/week01
```

## Flow

```text
fixtures/synthetic/transactions.csv
        |
        v
csv_import.load_transactions      strict header check, then row by row:
        |                         date.fromisoformat, parse_amount, Transaction(...)
        |                         duplicate ids rejected, first occurrence kept
        v
ImportResult(records, errors)     valid rows and RowError(row, field, reason)
        |
        v
models.sum_by_currency            exact Decimal totals, one per currency
        |
        v
demo output                       counts, errors by row, totals, merchant lookups
```

## Design notes

- Amounts are signed. Positive is a credit (including refunds), negative is a debit.
- Money is `Decimal` built from strings. `parse_amount` accepts only plain decimal text,
  so `NaN`, `Infinity`, exponents and thousands separators are rejected.
- Totals are summed under an exact decimal context. A result that would need rounding
  raises `decimal.Inexact` instead of silently losing a digit.
- Currencies are never combined or converted.
- Errors carry the row, the field and a reason, never the rejected value. Account ids are
  not printed by the demo.
- A bad header rejects the whole file. Bad rows are reported and the rest are still loaded.
- `fetch_all` uses `asyncio.TaskGroup`, so no task outlives the call. Each lookup has its own
  `asyncio.timeout`. Cancelling the caller cancels every lookup and cleanup still runs.

## Money as Decimal: Kotlin and Python

Kotlin, using `BigDecimal` from a string:

```kotlin
import java.math.BigDecimal

val total = BigDecimal("0.10").add(BigDecimal("0.20"))
check(total == BigDecimal("0.30"))
```

Python, using `Decimal` from a string:

```python
from decimal import Decimal

total = Decimal("0.10") + Decimal("0.20")
assert total == Decimal("0.30")
```

In both languages the value must come from a string. Building it from a binary float such
as `0.1` carries the float's rounding error into the decimal value.

See [ADR 0001](../../docs/adr/0001-python-package-and-money-model.md) for the reasoning and
[the Week 01 results](../../reports/week01/results.md) for a recorded run.
