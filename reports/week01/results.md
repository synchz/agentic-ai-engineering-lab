# Week 01 results

Typed Python transaction lab. See [labs/week01/README.md](../../labs/week01/README.md).

## Labels

- Execution status: executed
- Data source: synthetic (merchant lookups use an in-memory fake directory, mock)
- Execution environment: local

## Environment

- Base commit: `21b8b77`, with the Week 01 changes on the feature branch applied
- OS: Linux
- Python 3.12.16
- uv 0.13.8

## Commands

```bash
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run pytest -q -m 'not live and not slow'
uv run python -m labs.week01.demo
```

All five commands exited with status 0.

## Test summary (local)

```text
179 passed in 0.44s
```

## Demo output (local)

```text
Week 01 transaction lab demo (synthetic data)
Loaded 7 records from fixtures/synthetic/transactions.csv
Rejected 5 rows:
  row 7: transaction_id: duplicate of row 3, first occurrence kept
  row 8: amount: must be a plain decimal number with an optional sign
  row 9: posted_date: is not a real calendar date
  row 10: transaction_id: must not be blank
  row 11: amount: must be a plain decimal number with an optional sign
Totals by currency:
  EUR 0.30
  GBP 2397.85
Merchant lookup (timeout 0.1s):
  Corner Grocer: found (groceries, GB)
  Sample Books: timed_out
Active lookups after run: 0
```

## Observations

- The EUR total of `0.10 + 0.20` is exactly `0.30`.
- The refund in row 4 cancels the debit in row 3, and GBP and EUR are totalled separately.
- Five of the twelve rows are rejected with their row, field and reason. No rejected value
  and no account id appears in the output.
- The slow merchant times out after 0.1 seconds and the active lookup count returns to zero.
