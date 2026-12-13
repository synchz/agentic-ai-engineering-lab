# Week 02: typed local transactions API

A typed FastAPI service over the Week 01 transaction code. It imports synthetic CSV text
through a JSON endpoint, stores it in SQLite with one database transaction per import, makes
retries safe with a client chosen `import_id`, and calls a merchant metadata service through
an HTTPX client with timeouts and capped retries.

All data is synthetic. Tests and the demo never use the network: the merchant service is
replaced by `httpx.MockTransport`.

## What is here

| File | Purpose |
| ---- | ------- |
| `src/agentic_ai_lab/api/main.py` | `create_app(settings)` factory, lifespan setup and the module level `app` |
| `src/agentic_ai_lab/api/routes.py` | Routes, `Depends` providers and the demo API key check |
| `src/agentic_ai_lab/api/schemas.py` | Strict Pydantic request models and the response envelopes |
| `src/agentic_ai_lab/api/errors.py` | Maps every error, including validation errors, to the error envelope |
| `src/agentic_ai_lab/api/service.py` | Import rules: size limit, fingerprint, replay and conflicts |
| `src/agentic_ai_lab/api/repository.py` | SQLite repository using the standard library `sqlite3` |
| `src/agentic_ai_lab/api/upstream.py` | `MerchantClient`, an `httpx.AsyncClient` wrapper with safe retries |
| `src/agentic_ai_lab/api/settings.py` | Validated `Settings`, built in code or from environment variables |
| `src/agentic_ai_lab/foundations/` | Week 01 models and CSV parsing, moved into the installed package |
| `labs/week02/demo.py` | Drives the API in process and prints each outcome |
| `labs/week02/export_openapi.py` | Writes `docs/openapi-week02.json` from the app |

### Week 01 code move

The Week 01 models and CSV parser now live in `agentic_ai_lab.foundations` so the API can
import them from the installed package. `labs/week01/models.py` and
`labs/week01/csv_import.py` are thin re-exports, so Week 01 code, tests and the demo work
unchanged. A new `parse_transactions_csv(text)` is the single parser; `load_transactions(path)`
reads the file and passes its text to it.

## How to run

```bash
uv sync --locked
uv run python -m labs.week02.demo
uv run pytest -q tests/week02
```

The demo uses a temporary SQLite file and a random key created in process. It shows a first
import (201), the identical retry (200), a conflicting retry (409), a missing key (401), a
transaction lookup (200 and 404), and a mocked merchant service that works, is down (503)
and is too slow (504).

### Optional interactive run

```bash
LAB_API_KEY=choose-a-local-demo-key uv run uvicorn agentic_ai_lab.api.main:app --host 127.0.0.1 --port 8000
```

Then open `http://127.0.0.1:8000/docs`. Importing `agentic_ai_lab.api.main` only reads
environment variables. The database file is created when the server starts.

| Variable | Default | Meaning |
| -------- | ------- | ------- |
| `LAB_API_KEY` | unset | Shared demo key for `X-API-Key`. At least 8 characters. |
| `LAB_DB_PATH` | `<system temp dir>/agentic-ai-lab-week02.sqlite3` | SQLite file location |
| `LAB_MERCHANT_SERVICE_URL` | `http://127.0.0.1:8001` | Merchant metadata service base URL |

Keep any local database outside the repository or under a name matched by `.gitignore`
(`*.sqlite3`, `*.db`).

## Endpoints

| Method and path | Key | Success | Errors |
| --------------- | --- | ------- | ------ |
| `GET /health` | no | 200 | |
| `POST /transactions/import` | yes | 201 first import, 200 identical retry | 401, 409, 413, 422, 500, 503 |
| `GET /transactions/{transaction_id}` | no | 200 | 404, 422, 500 |
| `GET /merchants/{name}` | yes | 200 | 401, 404, 422, 502, 503, 504 |

The import body is JSON: `{"import_id": "imp-1", "csv_text": "<CSV text>"}`. The CSV text uses
the Week 01 header. Local file paths are never accepted; unknown fields are rejected.

## Response envelope

Success:

```json
{"ok": true, "data": {"import_id": "imp-1", "fingerprint": "<sha256 hex>", "transaction_count": 2, "transaction_ids": ["txn-1", "txn-2"]}}
```

Every error, including FastAPI request validation errors and unknown routes:

```json
{"ok": false, "error": {"code": "invalid_rows", "message": "2 rows are invalid, nothing was imported", "details": [{"row": 2, "field": "amount", "reason": "must be a plain decimal number with an optional sign"}]}}
```

`details` lists one entry per problem with an optional `row` (1-based CSV data row), an
optional `field` and a `reason`. Rejected values are never echoed back.

| Code | Status | When |
| ---- | ------ | ---- |
| `validation_error` | 422 | Malformed JSON, missing or wrongly typed fields, bad path parameters |
| `invalid_csv` | 422 | Bad header, empty text or text that is not valid CSV |
| `invalid_rows` | 422 | Any invalid row. The whole import is rejected and nothing is written |
| `empty_import` | 422 | A header with no data rows |
| `payload_too_large` | 413 | `csv_text` is larger than 256 KiB of UTF-8 |
| `import_id_conflict` | 409 | The `import_id` was stored with a different payload |
| `transaction_id_conflict` | 409 | A transaction id is already stored by another import |
| `unauthorized` | 401 | Missing or wrong `X-API-Key` |
| `api_key_not_configured` | 503 | `LAB_API_KEY` is unset, so protected endpoints are disabled |
| `transaction_not_found`, `merchant_not_found`, `not_found` | 404 | Unknown transaction, merchant or route |
| `upstream_bad_response` | 502 | The merchant service answered with an unexpected status or a body that cannot be read |
| `upstream_unavailable` | 503 | Connect errors, 502 or 503 on every attempt, or any other transport error such as a dropped connection |
| `upstream_timeout` | 504 | The merchant service did not connect or answer in time |
| `storage_error` | 500 | The database failed. Nothing was written |
| `internal_error` | 500 | Any other unexpected failure. The body never contains exception details |

## Design notes

- Oversized payloads return 413, because the request is well formed but too big to accept.
  The limit applies to the UTF-8 size of `csv_text`.
- The fingerprint is the sha256 of the canonical payload: `csv_text` without a leading byte
  order mark, with CRLF and CR line endings turned into LF, encoded as UTF-8. The same
  normalised text is what gets parsed and stored, including line breaks inside quoted fields,
  so a stored value always matches its fingerprint. A retry that only changes line endings is
  still an identical retry.
- A `transaction_id` longer than 128 characters is rejected at import as an invalid row,
  because `GET /transactions/{transaction_id}` accepts at most 128 characters.
- A repeated `import_id` with the same fingerprint returns 200, the stored body and the
  header `Idempotent-Replayed: true`. A rejected import stores nothing, so its `import_id`
  can be used again.
- Each import runs in one `BEGIN IMMEDIATE` transaction. The import row and every transaction
  row are committed together, or the transaction is rolled back.
- Amounts are stored as text and read back as `Decimal`, so `10.50` stays `10.50`.
- The repository is reached through `Depends(get_repository)`, which reads `app.state` set
  up in the lifespan handler. Tests replace it with `app.dependency_overrides`.
- The API key check is for local demos only. The key is compared in constant time and never
  logged. When `LAB_API_KEY` is unset the write and merchant endpoints return 503, so the
  service is never open by accident. Reading a transaction and the health check stay open.
- Logs record outcomes, ids and counts. They never contain CSV text, account ids or keys.
- Merchant lookups retry only `GET` requests, only after a connect error or a 502 or 503,
  and stop after `upstream_max_attempts` (3 by default). Timeouts are reported as 504
  without a retry. Other transport errors, such as a dropped connection or a protocol
  error, are reported as 503 without a retry, because the request may have reached the
  service.

See [ADR 0002](../../docs/adr/0002-api-contracts-and-idempotency.md) for the reasoning,
[the OpenAPI document](../../docs/openapi-week02.json) generated from the app, and
[the Week 02 results](../../reports/week02/results.md) for a recorded run.
