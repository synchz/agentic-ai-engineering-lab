# Week 02 results

Typed local transactions API. See [labs/week02/README.md](../../labs/week02/README.md).

## Labels

- Execution status: executed
- Data source: synthetic (the merchant service is an `httpx.MockTransport`, mock)
- Execution environment: local

## Environment

- Base commit: `b2c0f05`, with the Week 02 changes on the feature branch applied
- OS: Linux
- Python 3.12.16
- uv 0.13.8
- Locked runtime packages: fastapi 0.168.0, pydantic 2.14.4, httpx 0.29.0, uvicorn 0.56.0,
  starlette 1.10.0

## Commands

```bash
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run pytest -q -m 'not live and not slow'
uv run python -m labs.week01.demo
uv run python -m labs.week02.demo
```

All six commands exited with status 0.

## Test summary (local)

```text
255 passed in 1.44s
```

The Week 02 tests in `tests/week02` account for 76 of these.

## Demo output (local)

```text
Week 02 transactions API demo (synthetic data, in process, no network)
GET /health: 200
First import: 201, 3 transactions
  fingerprint a526a1be400c900d...
Identical retry: 200, same body
Same import_id, changed payload: 409 import_id_conflict
Import without a key: 401 unauthorized
GET /transactions/demo-0001: 200
  2026-12-08 GBP -42.10 Corner Grocer
GET /transactions/demo-9999: 404 transaction_not_found
GET /merchants/Corner Grocer: 200
  log WARNING: merchant service returned 503 on attempt 1
  log WARNING: merchant service returned 503 on attempt 2
  log WARNING: merchant service returned 503 on attempt 3
GET /merchants/Offline Books: 503 upstream_unavailable
  log WARNING: merchant lookup timed out on attempt 1
GET /merchants/Slow Books: 504 upstream_timeout
```

## Observations

- The identical retry returns 200 with the same body as the first import, and no rows are
  added.
- Changing one amount under the same `import_id` returns 409 and leaves the stored data as it
  was.
- The amount `-42.10` keeps its scale after a round trip through SQLite.
- The unavailable merchant is tried three times and then reported as 503. The slow merchant
  is tried once and reported as 504.
- The output contains no account id, no CSV text and no key.
- The Week 01 demo output is unchanged after the move of its code into
  `agentic_ai_lab.foundations`.
