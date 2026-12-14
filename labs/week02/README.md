# Week 02: typed local transactions API

This week puts a small HTTP service in front of the Week 01 transaction code. The service
accepts synthetic CSV text through a JSON endpoint, validates every row, stores the result in
SQLite with one database transaction per import, makes retries safe with a client chosen
`import_id`, and calls a merchant metadata service through an HTTPX client with timeouts and
capped retries.

All data is synthetic. The tests and the demo never use the network: the merchant service is
replaced by `httpx.MockTransport`, and the app runs in process through FastAPI's `TestClient`.

This guide is written for complete beginners and fresh graduates. No prior programming
experience is assumed. Every term is explained in plain words when it first appears, and the
most common ones are collected in [Key words](#key-words) below. If you have never used
Python or the command line, work through [the Week 01 guide](../week01/README.md) first; it
starts from zero.

If you already know Kotlin or Java, perhaps with Ktor or Spring, some sections add short
comparisons with those tools. They are optional asides: you can skip every one of them and
still follow the whole guide.

## Contents

1. [Quick start](#quick-start)
2. [Key words](#key-words)
3. [What you will learn](#what-you-will-learn)
4. [Prerequisites](#prerequisites)
5. [Setup from a fresh clone](#setup-from-a-fresh-clone)
6. [Expected output](#expected-output)
7. [Optional interactive run](#optional-interactive-run)
8. [How the code fits together](#how-the-code-fits-together)
9. [File by file walkthrough](#file-by-file-walkthrough)
10. [API reference](#api-reference)
11. [Design notes](#design-notes)
12. [Common errors and fixes](#common-errors-and-fixes)
13. [What to try next](#what-to-try-next)

## Quick start

The shortest path from nothing to a running Week 02 demo. You need git and uv installed (see
[Prerequisites](#prerequisites)). Type each command in a terminal, one at a time.

```bash
git clone https://github.com/synchz/agentic-ai-engineering-lab.git
cd agentic-ai-engineering-lab
git checkout week-02
uv sync --locked
uv run python -m labs.week02.demo
```

- `git clone ...` downloads a copy of the project to your machine.
- `cd agentic-ai-engineering-lab` moves the terminal into the downloaded folder.
- `git checkout week-02` checks out the `week-02` tag, a fixed snapshot of the code as it was
  when Week 02 was finished. Git prints a "detached HEAD" note here; that is expected and
  harmless when you only want to read and run the code.
- `uv sync --locked` installs Python and the exact library versions the project needs.
- `uv run python -m labs.week02.demo` runs the demo, which calls the API in memory and prints
  each result.

To run the API as a real local server instead, see
[Optional interactive run](#optional-interactive-run). For what each step prints and how to
run the tests, see [Setup from a fresh clone](#setup-from-a-fresh-clone).

## Key words

- **Terminal** (or command line): a window where you type commands instead of clicking.
- **Repository**: the project folder, tracked by **git**, a tool that records every change.
  A **branch** is a named line of changes that can keep growing. A **tag** is a fixed label
  on one commit that never moves; this lab uses tags such as `week-02` to mark each finished
  week.
- **HTTP**: the way programs talk over a network. A **client** sends a **request**, for
  example "give me transaction `try-0001`", and a **server** sends back a **response**.
- **API**: a set of requests a program accepts from other programs. Each request type is an
  **endpoint**, such as `GET /health`. `GET` reads something and `POST` sends new data.
- **Status code**: a number in every HTTP response. `200` and `201` mean success, `4xx` means
  the request was wrong (for example `404` not found), and `5xx` means the server or something
  it depends on failed.
- **JSON**: a plain text format for data, such as `{"ok": true}`. Every response of this API
  is JSON.
- **CSV**: a plain text table where each line is a row and commas separate the columns.
- **Database**: a program or file that stores data safely. This lab uses **SQLite**, a
  database kept in a single file.
- **FastAPI**: the Python library used here to build the API.
- **Test**: a small piece of code that runs the real code and checks the answer. **pytest**
  runs all of them.

## What you will learn

Each item points to the place in the code where you can see it. A sentence that starts with
"If you know Kotlin or Java" is an optional aside; skip it if those names mean nothing to you.

- **App factory and routing.** `create_app(settings)` in `api/main.py` builds a new `FastAPI`
  object, the app, from explicit settings. A **route** connects one endpoint to the Python
  function that answers it. The routes live on an `APIRouter` in `api/routes.py`, declared
  with **decorators** (lines starting with `@` placed just above a function) such as
  `@router.post("/transactions/import")`. If you know Kotlin or Java: `create_app` is the same
  idea as a Ktor `Application.module()` function, and the decorator is close to Spring's
  `@PostMapping` on a `@RestController`.
- **Pydantic strict models.** A **model** is a class that describes the exact shape of some
  data and checks it. `api/schemas.py` defines request and response models as `BaseModel`
  classes with `strict=True, extra="forbid", frozen=True`. Strict means a number is never
  silently accepted where a string is expected, and `extra="forbid"` rejects unknown fields.
  If you know Kotlin or Java: think of a Kotlin `data class` with kotlinx.serialization plus
  Bean Validation annotations, where validation always runs.
- **Dependency injection.** Instead of each route building the objects it needs, it asks for
  them and FastAPI hands them over. Route parameters such as
  `service: Annotated[ImportService, Depends(get_import_service)]` ask FastAPI to call a
  provider function for each request. Providers can depend on other providers, and tests can
  swap any provider through `app.dependency_overrides`. If you know Kotlin or Java: this plays
  the role of Spring constructor injection, but it is resolved per request.
- **Lifespan.** The `lifespan` function inside `create_app` opens the SQLite repository and the
  HTTP client when the server starts and closes the client when it stops. Nothing touches the
  disk or network at import time, that is, merely when Python loads the file. If you know
  Kotlin or Java: it is similar to Spring's `@PostConstruct` and `@PreDestroy`, or Ktor's
  `ApplicationStarted` and `ApplicationStopped` events.
- **Typed response envelopes and error handling.** An **envelope** is a fixed outer JSON shape
  that wraps every answer. Every success is `SuccessEnvelope[T]` and every failure is
  `ErrorEnvelope`. `api/errors.py` registers **exception handlers**, functions that turn a
  raised error into a response, so even FastAPI's own validation errors and unknown routes use
  the same JSON shape. If you know Kotlin or Java: this is the FastAPI version of Spring's
  `@ControllerAdvice` or Ktor's `StatusPages` plugin.
- **Idempotency with a payload fingerprint.** Idempotent means that sending the same request
  twice has the same effect as sending it once, so a client can safely retry. A
  **fingerprint** is a short code computed from the data; the same data always gives the same
  code. `api/service.py` hashes a canonical form of the CSV text with sha256. A repeat of the same `import_id` with the same fingerprint returns the
  stored result with 200; a repeat with a different fingerprint is a 409 conflict.
- **SQLite transactions.** `api/repository.py` uses the standard library `sqlite3` module and
  writes each import inside `BEGIN IMMEDIATE` ... `COMMIT`, rolling back on any error.
- **HTTPX client with timeouts and retries.** `api/upstream.py` wraps `httpx.AsyncClient`, a
  library for sending HTTP requests to another service, with separate connect and read
  **timeouts** (how long to wait before giving up) and a small, capped retry loop for safe
  cases only. If you know Kotlin or Java: it is comparable to Ktor's `HttpClient` or Spring's
  `WebClient`.
- **TestClient.** `fastapi.testclient.TestClient` sends real HTTP requests to the app in
  memory, without opening a **port** (the numbered network door a server listens on).
  `httpx.MockTransport` replaces the merchant service with a fake one. If you know Kotlin or
  Java: these play the part of Ktor's `testApplication` or Spring's `MockMvc`, and Ktor's
  `MockEngine`.
- **OpenAPI.** FastAPI generates an OpenAPI document from the routes and models. It is served
  at `/openapi.json`, rendered at `/docs`, and exported to `docs/openapi-week02.json` by
  `labs/week02/export_openapi.py`.

## Prerequisites

You need the same three things as in Week 01:

- **git**, to clone the repository.
- **uv**, the Python project manager used by this lab. Install it by following
  <https://docs.astral.sh/uv/getting-started/installation/>.
- **Python 3.12**. You do not have to install it yourself: `uv sync` downloads a matching
  Python if your machine does not have one.

For the optional interactive run you also need **curl**, which most systems already have.

Check that the tools are available:

```bash
git --version
uv --version
curl --version
```

Week 02 reuses the Week 01 code directly and builds on its ideas: dataclasses, type hints,
`Decimal` money, the CSV import that reports bad rows one by one, and `asyncio` timeouts. If
any of those are new to you, that is fine: they are explained from the beginning in
[the Week 01 guide](../week01/README.md), and it is worth reading that first.

## Setup from a fresh clone

Run these commands one at a time. Every command after `cd` must be run from the repository
root, the folder that contains `pyproject.toml`.

```bash
# 1. Get the code and check out the Week 02 tag
git clone https://github.com/synchz/agentic-ai-engineering-lab.git
cd agentic-ai-engineering-lab
git checkout week-02

# 2. Create .venv and install the exact versions from uv.lock
uv sync --locked

# 3. Run the demo
uv run python -m labs.week02.demo

# 4. Run the Week 02 tests
uv run pytest -q tests/week02

# 5. Lint and format checks
uv run ruff check .
uv run ruff format --check .
```

What each step does:

- `git checkout week-02` checks out the `week-02` tag, a fixed snapshot of the code as it was
  when Week 02 was finished. It also contains everything from Week 01.
- `uv sync --locked` creates `.venv` and installs FastAPI, Pydantic, HTTPX and Uvicorn (the
  web server) as well as pytest and Ruff, at the exact versions in `uv.lock`.
- `uv run python -m labs.week02.demo` runs the demo as a module from the repository root. The
  demo starts the app in process, so no port is opened and no server needs to be running.
- `uv run pytest -q tests/week02` runs only this week's tests. `-q` keeps the output short.
- `ruff check .` is the linter. `ruff format --check .` only reports files that would be
  reformatted; it does not change anything.

## Expected output

The blocks below are real output from the commands above. Version numbers and timings (for
example `in 274ms` or `0.83s`) will differ on your machine. In this guide, `/path/to/` stands
for the folder on your machine; your output shows the real location.

`git checkout week-02`:

```text
Note: switching to 'week-02'.

You are in 'detached HEAD' state. You can look around, make experimental
changes and commit them, and you can discard any commits you make in this
state without impacting any branches by switching back to a branch.

If you want to create a new branch to retain commits you create, you may
do so (now or later) by using -c with the switch command. Example:

  git switch -c <new-branch-name>

Or undo this operation with:

  git switch -

Turn off this advice by setting config variable advice.detachedHead to false

HEAD is now at bf02e2f Merge pull request #3 from synchz/feat/w02-typed-fastapi-service
```

This note is expected. A tag points at one fixed commit rather than a branch, so git says
you are in "detached HEAD" state. It is harmless when you only want to read and run the
code.

`uv sync --locked` on a fresh clone:

```text
Using CPython 3.12.16
Creating virtual environment at: .venv
Resolved 25 packages in 0.95ms
   Building agentic-ai-engineering-lab @ file:///path/to/agentic-ai-engineering-lab
      Built agentic-ai-engineering-lab @ file:///path/to/agentic-ai-engineering-lab
Prepared 1 package in 274ms
warning: Failed to hardlink files; falling back to full copy. This may lead to degraded performance.
         If the cache and target directories are on different filesystems, hardlinking may not be supported.
         If this is intentional, set `export UV_LINK_MODE=copy` or use `--link-mode=copy` to suppress this warning.
Installed 24 packages in 50ms
 + agentic-ai-engineering-lab==0.0.0 (from file:///path/to/agentic-ai-engineering-lab)
 + annotated-doc==0.0.7
 + annotated-types==0.8.0
 + anyio==4.16.0
 + certifi==2026.11.20
 + click==8.5.1
 + fastapi==0.168.0
 + h11==0.16.0
 + httpcore==1.0.9
 + httpx==0.29.0
 + idna==3.22
 + iniconfig==2.3.1
 + opentelemetry-api==1.46.1
 + packaging==26.4
 + pluggy==1.7.0
 + pydantic==2.14.4
 + pydantic-core==2.50.5
 + pygments==2.21.0
 + pytest==9.2.0
 + ruff==0.17.6
 + starlette==1.10.0
 + typing-extensions==4.16.0
 + typing-inspection==0.4.5
 + uvicorn==0.56.0
```

The hardlink warning only appears when the uv cache and the project are on different
filesystems. It is harmless.

`uv run python -m labs.week02.demo`:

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

How to read it, line by line:

- The first import of three rows is created (201). Sending exactly the same request again
  returns 200 with the same body, and nothing is stored twice.
- Reusing `demo-import-1` with one amount changed from `-42.10` to `-42.11` is refused with
  409, because the fingerprint no longer matches.
- A request without the `X-API-Key` header is refused with 401.
- Reading `demo-0001` returns the stored row. The amount comes back as `-42.10`, with its
  scale kept, because it was stored as text and read back as `Decimal`.
- The fake merchant service knows `Corner Grocer` (200), answers 503 for `Offline Books`, and
  is too slow for `Slow Books`. The `log WARNING` lines are the API's own log messages: three
  attempts for the 503 case, then the API gives up with 503. The timeout is not retried, so
  there is only one attempt before 504.
- The fingerprint is the same on every machine, because it is a sha256 of fixed demo data.

`uv run pytest -q tests/week02` (each dot is one passing test):

```text
........................................................................ [ 82%]
...............                                                          [100%]
87 passed in 1.04s
```

`uv run ruff check .`:

```text
All checks passed!
```

`uv run ruff format --check .`:

```text
48 files already formatted
```

The file count covers the whole repository, so it changes as later weeks add files.

## Optional interactive run

The demo is the main way to see the API. If you want to call it yourself, you can run it as
a real local server with Uvicorn and send requests with curl. You need two terminals, both
open in the repository root.

### Step 1: start the server (terminal 1)

```bash
LAB_API_KEY=local-demo-key-123 uv run uvicorn agentic_ai_lab.api.main:app --host 127.0.0.1 --port 8000
```

- `LAB_API_KEY=local-demo-key-123` sets the shared demo key for this one command only. Any
  value of at least 8 characters works. It is a placeholder for local use, not a secret.
- `agentic_ai_lab.api.main:app` means "the `app` object in the module
  `agentic_ai_lab.api.main`". Uvicorn imports that module, which builds the app from
  environment variables.
- `--host 127.0.0.1` keeps the server reachable from your machine only.

Real output once the server is ready:

```text
INFO:     Started server process [844746]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
```

The process number differs every time. "Application startup complete" means the lifespan
handler has run, so the SQLite file now exists. The server keeps running in this terminal and
prints one line per request.

| Variable | Default | Meaning |
| -------- | ------- | ------- |
| `LAB_API_KEY` | unset | Shared demo key for `X-API-Key`. At least 8 characters. |
| `LAB_DB_PATH` | `<system temp dir>/agentic-ai-lab-week02.sqlite3` | SQLite file location |
| `LAB_MERCHANT_SERVICE_URL` | `http://127.0.0.1:8001` | Merchant metadata service base URL |

Keep any local database outside the repository or under a name matched by `.gitignore`
(`*.sqlite3`, `*.db`). The default file stays on disk after the server stops, so imports from
an earlier run are still there next time. Delete the file if you want to start empty.

### Step 2: call the endpoints (terminal 2)

Health check, no key needed:

```bash
curl -s http://127.0.0.1:8000/health
```

```text
{"ok":true,"data":{"status":"ok"}}
```

Import two rows. `-i` prints the status line and headers as well as the body. The `\n`
sequences inside the JSON string are line breaks in the CSV text.

```bash
curl -s -i -X POST http://127.0.0.1:8000/transactions/import \
  -H "Content-Type: application/json" \
  -H "X-API-Key: local-demo-key-123" \
  -d '{"import_id": "imp-1", "csv_text": "transaction_id,account_id,posted_date,amount,currency,merchant,reference\ntry-0001,acct-demo-1,2026-12-08,-42.10,GBP,Corner Grocer,\ntry-0002,acct-demo-1,2026-12-09,1250.00,GBP,Example Payroll,salary\n"}'
```

```text
HTTP/1.1 201 Created
date: Sun, 13 Dec 2026 22:01:12 GMT
server: uvicorn
content-length: 185
content-type: application/json

{"ok":true,"data":{"import_id":"imp-1","fingerprint":"2e20f5350721bbbe7010bfd21449e7a76a9c99a366e360b6f38cac237b42020d","transaction_count":2,"transaction_ids":["try-0001","try-0002"]}}
```

Run exactly the same command again. This is a safe retry:

```text
HTTP/1.1 200 OK
date: Sun, 13 Dec 2026 22:01:12 GMT
server: uvicorn
content-length: 185
content-type: application/json
idempotent-replayed: true

{"ok":true,"data":{"import_id":"imp-1","fingerprint":"2e20f5350721bbbe7010bfd21449e7a76a9c99a366e360b6f38cac237b42020d","transaction_count":2,"transaction_ids":["try-0001","try-0002"]}}
```

The status is 200 instead of 201, the body is identical, and the `idempotent-replayed: true`
header tells the client that nothing new was written. The `date` line shows your own time.

Read one transaction back, no key needed (see
[Design notes](#design-notes) for why this read is open in this lab only):

```bash
curl -s http://127.0.0.1:8000/transactions/try-0001
```

```text
{"ok":true,"data":{"transaction_id":"try-0001","import_id":"imp-1","account_id":"acct-demo-1","posted_date":"2026-12-08","amount":"-42.10","currency":"GBP","merchant":"Corner Grocer","reference":null,"source_row":1}}
```

The amount is a JSON string, not a number, so no client can turn it into a float by accident.

An unknown id:

```bash
curl -s http://127.0.0.1:8000/transactions/try-9999
```

```text
{"ok":false,"error":{"code":"transaction_not_found","message":"transaction not found","details":[]}}
```

The same `import_id` with a different payload:

```bash
curl -s -X POST http://127.0.0.1:8000/transactions/import \
  -H "Content-Type: application/json" \
  -H "X-API-Key: local-demo-key-123" \
  -d '{"import_id": "imp-1", "csv_text": "transaction_id,account_id,posted_date,amount,currency,merchant,reference\ntry-0001,acct-demo-1,2026-12-08,-42.11,GBP,Corner Grocer,\n"}'
```

```text
{"ok":false,"error":{"code":"import_id_conflict","message":"import_id was already used with a different payload","details":[]}}
```

Two invalid rows. The whole import is rejected and each problem is listed with its row and
field, but never with the rejected value:

```bash
curl -s -X POST http://127.0.0.1:8000/transactions/import \
  -H "Content-Type: application/json" \
  -H "X-API-Key: local-demo-key-123" \
  -d '{"import_id": "imp-2", "csv_text": "transaction_id,account_id,posted_date,amount,currency,merchant,reference\ntry-0003,acct-demo-1,2026-02-30,5.00,GBP,Corner Grocer,\ntry-0004,acct-demo-1,2026-12-10,NaN,GBP,Corner Grocer,\n"}'
```

```text
{"ok":false,"error":{"code":"invalid_rows","message":"2 rows are invalid, nothing was imported","details":[{"row":1,"field":"posted_date","reason":"is not a real calendar date"},{"row":2,"field":"amount","reason":"must be a plain decimal number with an optional sign"}]}}
```

A body with a missing field. This error comes from FastAPI's own request validation, but it
still uses the error envelope:

```bash
curl -s -X POST http://127.0.0.1:8000/transactions/import \
  -H "Content-Type: application/json" \
  -H "X-API-Key: local-demo-key-123" \
  -d '{"import_id": "imp-3"}'
```

```text
{"ok":false,"error":{"code":"validation_error","message":"request validation failed","details":[{"row":null,"field":"body.csv_text","reason":"Field required"}]}}
```

An unknown route:

```bash
curl -s http://127.0.0.1:8000/nope
```

```text
{"ok":false,"error":{"code":"not_found","message":"Not Found","details":[]}}
```

You can also open <http://127.0.0.1:8000/docs> in a browser. It shows every endpoint, its
models and its error responses, and lets you send requests from the page. The raw document is
at <http://127.0.0.1:8000/openapi.json>.

Each request also appears in terminal 1, for example:

```text
INFO:     127.0.0.1:44726 - "POST /transactions/import HTTP/1.1" 201 Created
INFO:     127.0.0.1:44730 - "POST /transactions/import HTTP/1.1" 200 OK
```

The merchant endpoint needs a merchant service on `LAB_MERCHANT_SERVICE_URL`. This lab does
not ship one, so on a plain local run it answers 503. See
[the merchants endpoint answers 503](#the-merchants-endpoint-answers-503-upstream_unavailable).

### Step 3: stop the server (terminal 1)

Press `Ctrl+C` in terminal 1. Uvicorn runs the shutdown part of the lifespan handler, which
closes the HTTP client, and prints:

```text
INFO:     Shutting down
INFO:     Waiting for application shutdown.
INFO:     Application shutdown complete.
INFO:     Finished server process [844746]
```

After that, port 8000 is free again.

## How the code fits together

```text
HTTP request
     |
     v
routes.py                 path and body checked against schemas.py models
     |                    Depends(...) providers build what the route needs:
     |                    get_settings, get_repository, get_import_service,
     |                    get_merchant_client, require_api_key
     |
     +--> POST /transactions/import
     |        service.ImportService.import_csv
     |            size limit, canonical text, sha256 fingerprint
     |            replay or conflict if the import_id is already stored
     |            foundations.parse_transactions_csv (the Week 01 parser)
     |            repository.save_import  -> SQLite, one BEGIN IMMEDIATE transaction
     |
     +--> GET /transactions/{transaction_id}
     |        repository.get_transaction -> SQLite
     |
     +--> GET /merchants/{name}
              upstream.MerchantClient.get_merchant -> httpx -> merchant service
     |
     v
SuccessEnvelope[T]        {"ok": true, "data": ...}
  or any exception  --->  errors.py handlers  --->  ErrorEnvelope {"ok": false, "error": ...}
```

`main.py` ties it together: `create_app` installs the error handlers, includes the router and
defines the lifespan handler that puts the settings, repository and merchant client on
`app.state`, where the `get_*` providers find them.

## File by file walkthrough

### Files in `labs/week02/`

| File | Main contents |
| ---- | ------------- |
| `__init__.py` | Empty file that marks the folder as a Python package |
| `demo.py` | Drives the API in process and prints each outcome |
| `export_openapi.py` | Writes `docs/openapi-week02.json` from the app |
| `README.md` | This guide |

**`__init__.py`** is empty. As in Week 01, it makes `labs/week02` a regular package, so that
`python -m labs.week02.demo` works.

**`demo.py`** shows the whole API without a server or network. It creates a random key with
`secrets.token_urlsafe`, a temporary folder for the SQLite file, and `Settings` with a zero
retry delay so the demo is fast. It passes `httpx.MockTransport(_merchant_service)` to
`create_app`, so every merchant call goes to the small `_merchant_service` function instead of
the network. `with TestClient(app) as client:` starts the lifespan handler, and leaving the
`with` block stops it. The demo then sends requests and prints one line each, without ever
printing the key or account ids. Under `if __name__ == "__main__":` it configures logging so
the API's warnings show up inline with a `log WARNING:` prefix.

**`export_openapi.py`** builds the app with throwaway settings, calls `app.openapi()` and writes
the result as sorted, indented JSON to `docs/openapi-week02.json`. The app is never started,
so no database file is created. A test compares the committed file with the code, so if you
change a route or model you rerun this script:

```bash
uv run python -m labs.week02.export_openapi
```

```text
Wrote docs/openapi-week02.json
```

### The API package: `src/agentic_ai_lab/api/`

The API lives in the installed package under `src/`, not in `labs/`, so it can be imported
from anywhere inside the project environment, including by Uvicorn.

| File | Purpose |
| ---- | ------- |
| `__init__.py` | Package marker with a one-line docstring |
| `main.py` | `create_app(settings)` factory, lifespan setup and the module level `app` |
| `routes.py` | Routes, `Depends` providers and the demo API key check |
| `schemas.py` | Strict Pydantic request models and the response envelopes |
| `errors.py` | Maps every error, including validation errors, to the error envelope |
| `service.py` | Import rules: size limit, fingerprint, replay and conflicts |
| `repository.py` | SQLite repository using the standard library `sqlite3` |
| `upstream.py` | `MerchantClient`, an `httpx.AsyncClient` wrapper with safe retries |
| `settings.py` | Validated `Settings`, built in code or from environment variables |

**`main.py`** has two parts. `create_app(settings, *, merchant_transport=None)` builds a fresh
app every time it is called, which is what lets each test get its own app with its own
database. The `lifespan` function is an async context manager: code before `yield` runs at
startup, code after it (here, closing the HTTP client through `async with`) runs at shutdown.
The last line, `app = create_app(Settings.from_env())`, is the object Uvicorn serves. Building
it only reads environment variables; the database is created at startup.

**`routes.py`** declares the four endpoints on an `APIRouter`. The small `get_*` functions are
dependency providers that read objects from `app.state`. `get_import_service` depends on two
other providers, which shows how FastAPI builds a dependency graph. `require_api_key` is added
to protected routes through `dependencies=[Depends(require_api_key)]`; it returns 503 when no
key is configured and 401 when the header is missing or wrong, comparing with
`hmac.compare_digest` so the check takes the same time whatever the input. The `responses=`
argument on each route documents its error statuses in the OpenAPI document. Note that
`import_transactions` is a plain `def` and `get_merchant` is an `async def`: FastAPI runs plain
functions in a thread pool, which suits blocking `sqlite3` calls, and awaits async ones, which
suits the async HTTPX client.

**`schemas.py`** holds every model that crosses the HTTP boundary. `ImportRequest` accepts only
`import_id` (1 to 64 characters, matching `IMPORT_ID_PATTERN`) and `csv_text`. There is no file
path field, so a client can never ask the server to read a local file. `SuccessEnvelope[DataT]`
is a generic model: `DataT` is a placeholder for whatever type of data a given route returns.
(If you know Kotlin: it is the Python version of `data class SuccessEnvelope<T>(val data: T)`.)
`MerchantData` is the one model that is not strict, because it reads another service's
answer: it ignores extra fields but still checks the fields it needs.

**`errors.py`** turns exceptions into JSON. Routes and providers raise `ApiError` with a status,
a code and a message. Domain exceptions from `service.py` and `upstream.py` are matched with
`match`/`case` and mapped to their status and code. `install_error_handlers` registers one
handler per exception family, plus handlers for FastAPI's `RequestValidationError`, Starlette's
`HTTPException` (unknown routes) and a final catch-all that returns `internal_error` without
any exception details. Only exception type names are logged, never messages that might hold
request data.

**`service.py`** contains the import rules and knows nothing about HTTP. `ImportService.import_csv`
checks the UTF-8 size, builds the canonical text, computes the sha256 fingerprint, and checks
whether the `import_id` is already stored. If it is, `_replay` returns the stored result or
raises `ImportIdConflictError`. Otherwise it parses the CSV with the Week 01 parser, checks
that every `transaction_id` can be looked up later (at most 128 characters, only letters,
digits, `-` and `_`), rejects the whole import if any row is invalid or there are no rows,
and saves it. Each outcome has
its own exception class, so `errors.py` can map it precisely.

**`repository.py`** stores and reads imports with `sqlite3`. `TransactionRepository` is a
`Protocol`, an interface defined by shape, so tests can pass a fake repository. The SQLite
version opens a new connection per call with `isolation_level=None`, which means the code
controls transactions explicitly. `save_import` runs `BEGIN IMMEDIATE`, checks for an existing
`import_id` and clashing transaction ids, inserts everything, and commits; any exception rolls
back. The `amount` column has a `CHECK (typeof(amount) = 'text')` constraint so it can only
ever hold text. Every `sqlite3.Error` is wrapped in `RepositoryError`.

**`upstream.py`** is the merchant client. It sets `httpx.Timeout` with separate connect and read
limits. `get_merchant` loops up to `max_attempts` times: a connect error or a 502 or 503 is
retried with a small growing delay, a timeout is reported at once as `UpstreamTimeoutError`,
any other transport error is reported at once as `UpstreamUnavailableError`, and a 404 becomes
`MerchantNotFoundError`. The merchant name is URL encoded with `quote(name, safe='')` so it
cannot change the path. The response body is validated with `MerchantData`.

**`settings.py`** defines `Settings`, a frozen dataclass that validates itself in
`__post_init__`: the key must be at least 8 characters when set, timeouts must be positive,
and attempts must be from 1 to 5. `api_key` is declared with `repr=False`, so it never appears
in a log line or traceback. `Settings.from_env()` reads the three `LAB_*` variables.

### Week 01 code move: `src/agentic_ai_lab/foundations/`

The Week 01 models and CSV parser now live in `agentic_ai_lab.foundations`, so the API can
import them from the installed package. `labs/week01/models.py` and
`labs/week01/csv_import.py` are thin re-exports, so Week 01 code, tests and the demo work
unchanged. A new `parse_transactions_csv(text)` is the single parser; `load_transactions(path)`
reads the file and passes its text to it. The API calls `parse_transactions_csv` directly,
because it receives CSV text, never a path.

### The tests: `tests/week02/`

| File | What it checks |
| ---- | -------------- |
| `conftest.py` | Fixtures: `make_client` builds TestClients with the lifespan started, `client` is the default one |
| `week02_support.py` | Shared helpers: a test key, CSV builders and a healthy fake merchant service |
| `test_api.py` | Every endpoint and error code, idempotency, auth, logging and settings |
| `test_repository.py` | SQLite round trips, exact decimals, rollback, conflicts and the fingerprint |
| `test_upstream.py` | Retries, retry cap, timeouts, transport errors, bad bodies and cancellation |
| `test_week02_demo.py` | The demo output and that the committed OpenAPI file matches the code |

**`conftest.py`** is a special pytest file: fixtures defined in it are available to every test
in the folder without an import. `make_client` is a factory fixture. Each test can call it
with different settings or a different fake merchant handler, and every client it built is
closed at the end of the test. Each test gets its own SQLite file under pytest's `tmp_path`,
so tests never share data.

**`week02_support.py`** holds plain helper functions. It is not a test file, so pytest does
not collect tests from it, but test files can import it because pytest puts the test folder
on the import path.

**`test_api.py`** goes through the API the way a client would, using the `client` fixture. It
also shows two ways of replacing parts of the app: passing a different `merchant_transport`,
and replacing a dependency with `app.dependency_overrides[get_repository] = ...` to simulate a
broken database. One test uses pytest's `caplog` fixture to prove that logs never contain the
CSV text, account ids or the key.

**`test_repository.py`** tests the repository and the fingerprint without HTTP. One test makes
an insert fail halfway and checks that nothing at all was written.

**`test_upstream.py`** drives `MerchantClient` directly with `httpx.MockTransport` handlers that
fail on purpose, and counts attempts to prove the retry rules. It also checks that cancelling
a lookup is not swallowed.

**`test_week02_demo.py`** runs `main()` from the demo and checks its output, and compares
`docs/openapi-week02.json` with a freshly rendered document.

## API reference

### Endpoints

| Method and path | Key | Success | Errors |
| --------------- | --- | ------- | ------ |
| `GET /health` | no | 200 | |
| `POST /transactions/import` | yes | 201 first import, 200 identical retry | 401, 409, 413, 422, 500, 503 |
| `GET /transactions/{transaction_id}` | no | 200 | 404, 422, 500 |
| `GET /merchants/{name}` | yes | 200 | 401, 404, 422, 502, 503, 504 |

The import body is JSON: `{"import_id": "imp-1", "csv_text": "<CSV text>"}`. The CSV text uses
the Week 01 header. Local file paths are never accepted; unknown fields are rejected.

### Response envelope

Success:

```json
{"ok": true, "data": {"import_id": "imp-1", "fingerprint": "<sha256 hex>", "transaction_count": 2, "transaction_ids": ["txn-1", "txn-2"]}}
```

Every error, including FastAPI request validation errors and unknown routes:

```json
{"ok": false, "error": {"code": "invalid_rows", "message": "1 row is invalid, nothing was imported", "details": [{"row": 2, "field": "amount", "reason": "must be a plain decimal number with an optional sign"}]}}
```

`details` lists one entry per problem with an optional `row` (1-based CSV data row), an
optional `field` and a `reason`. Rejected values are never echoed back. The `invalid_rows`
message says "1 row is invalid" for one bad row and "N rows are invalid" otherwise.

### Error codes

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
- A `transaction_id` must be 1 to 128 characters long and use only letters `A-Z` and `a-z`,
  digits `0-9`, `-` and `_` (`TRANSACTION_ID_PATTERN` in `schemas.py`), for example
  `txn-0001` or `try-0001`. Any other id is rejected at import as an invalid row on the
  field `transaction_id`, and the whole import is rejected, because
  `GET /transactions/{transaction_id}` could not reach it: the route accepts at most 128
  characters, and a character such as `/`, a space, `?` or `#` would change or break the URL
  path. The reason in the error never repeats the rejected id.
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
- Reading a transaction without a key is intentional for this synthetic, local-only lab. It is
  not a production pattern: a real service must authenticate every read of transaction data.
- Logs record outcomes, ids and counts. They never contain CSV text, account ids or keys.
- Merchant lookups retry only `GET` requests, only after a connect error or a 502 or 503,
  and stop after `upstream_max_attempts` (3 by default). Timeouts are reported as 504
  without a retry. Other transport errors, such as a dropped connection or a protocol
  error, are reported as 503 without a retry, because the request may have reached the
  service.

The reasoning is recorded in [ADR 0002](../../docs/adr/0002-api-contracts-and-idempotency.md).
The full contract is in [the OpenAPI document](../../docs/openapi-week02.json) generated from
the app.

## Common errors and fixes

Each error below was reproduced on a fresh clone. Folder paths are shortened to `/path/to/`;
the rest of each message is exactly as it appeared.

### `No module named 'labs'` when running from the wrong folder

Running the demo from a folder outside the repository:

```text
/path/to/uv/python/cpython-3.12-linux-x86_64-gnu/bin/python3.12: Error while finding module specification for 'labs.week02.demo' (ModuleNotFoundError: No module named 'labs')
```

Running it from inside `labs/week02`:

```text
/path/to/agentic-ai-engineering-lab/.venv/bin/python: Error while finding module specification for 'labs.week02.demo' (ModuleNotFoundError: No module named 'labs')
```

Fix: `cd` to the repository root (the folder with `pyproject.toml`) and run
`uv run python -m labs.week02.demo` again.

### `Failed to spawn: uvicorn` when starting the server from the wrong folder

Starting the server from a folder outside the repository:

```text
error: Failed to spawn: uvicorn
  cause: No such file or directory (os error 2)
```

Outside the repository, `uv run` does not find the project, so it does not use `.venv` where
Uvicorn is installed. Fix: `cd` to the repository root first.

### `uvicorn: command not found`

Running `uvicorn` directly, without `uv run`:

```text
/bin/bash: line 1: uvicorn: command not found
```

Uvicorn is installed only inside the project's `.venv`. Fix: always start it with
`uv run uvicorn ...`.

### Missing or wrong key gives 401 `unauthorized`

Sending an import without the `X-API-Key` header, or with a key that does not match
`LAB_API_KEY`, gives the same answer in both cases:

```text
HTTP/1.1 401 Unauthorized
date: Sun, 13 Dec 2026 22:01:12 GMT
server: uvicorn
www-authenticate: X-API-Key
content-length: 106
content-type: application/json

{"ok":false,"error":{"code":"unauthorized","message":"a valid X-API-Key header is required","details":[]}}
```

The response does not say which of the two happened, on purpose. Fix: send
`-H "X-API-Key: <the value you set in LAB_API_KEY>"`. The header name is `X-API-Key`.

### `LAB_API_KEY` unset gives 503 `api_key_not_configured`

Starting the server without `LAB_API_KEY` works, and `GET /health` and
`GET /transactions/{transaction_id}` answer normally. The protected endpoints refuse every
request, whatever key you send:

```text
HTTP/1.1 503 Service Unavailable
date: Sun, 13 Dec 2026 22:01:35 GMT
server: uvicorn
content-length: 137
content-type: application/json

{"ok":false,"error":{"code":"api_key_not_configured","message":"this endpoint is disabled until LAB_API_KEY is configured","details":[]}}
```

Fix: stop the server with `Ctrl+C` and start it again with `LAB_API_KEY=...` in front of the
command, as in [step 1](#step-1-start-the-server-terminal-1).

### `api_key must be at least 8 non-blank characters when set`

Starting the server with `LAB_API_KEY=short` fails before the server starts. The last lines
of the traceback:

```text
  File "/path/to/agentic-ai-engineering-lab/src/agentic_ai_lab/api/main.py", line 54, in <module>
    app = create_app(Settings.from_env())
                     ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/path/to/agentic-ai-engineering-lab/src/agentic_ai_lab/api/settings.py", line 59, in from_env
    return cls(db_path=Path(db_path), api_key=api_key, merchant_service_url=url)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "<string>", line 11, in __init__
  File "/path/to/agentic-ai-engineering-lab/src/agentic_ai_lab/api/settings.py", line 39, in __post_init__
    raise SettingsError("api_key must be at least 8 non-blank characters when set")
agentic_ai_lab.api.settings.SettingsError: api_key must be at least 8 non-blank characters when set
```

Fix: use a key of at least 8 characters, such as `local-demo-key-123`.

### `address already in use` on port 8000

Starting a second server while the first is still running:

```text
INFO:     Started server process [845821]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
ERROR:    [Errno 98] error while attempting to bind on address ('127.0.0.1', 8000): [errno 98] address already in use
INFO:     Waiting for application shutdown.
INFO:     Application shutdown complete.
```

Another process, often a server you started earlier in another terminal, is using port 8000.
Fix: stop the other server with `Ctrl+C` in its terminal, or choose a different port with
`--port 8002` and use that port in your curl commands.

### `Failed to connect to 127.0.0.1 port 8000`

Calling the API when no server is running:

```text
curl: (7) Failed to connect to 127.0.0.1 port 8000 after 0 ms: Could not connect to server
```

Fix: start the server as in [step 1](#step-1-start-the-server-terminal-1) and wait for
`Application startup complete` before sending requests.

### Running the app module as a script does nothing

```bash
LAB_API_KEY=local-demo-key-123 uv run python src/agentic_ai_lab/api/main.py
```

```bash
LAB_API_KEY=local-demo-key-123 uv run python -m agentic_ai_lab.api.main
```

Both commands print nothing and exit at once with exit code 0. No server starts. `main.py`
only builds the `app` object; it has no `if __name__ == "__main__":` block, because serving
the app is Uvicorn's job. Fix: start it with `uv run uvicorn agentic_ai_lab.api.main:app ...`.

### `Import string ... must be in format "<module>:<attribute>"`

Giving Uvicorn a file path instead of a module path:

```bash
LAB_API_KEY=local-demo-key-123 uv run uvicorn src/agentic_ai_lab/api/main.py --port 8000
```

```text
ERROR:    Error loading ASGI app. Import string "src/agentic_ai_lab/api/main.py" must be in format "<module>:<attribute>".
```

Fix: use dots, no `src/` and no `.py`, and name the object after a colon:
`agentic_ai_lab.api.main:app`.

### The merchants endpoint answers 503 `upstream_unavailable`

On a plain local run, no merchant service listens on `http://127.0.0.1:8001`:

```bash
curl -s -H "X-API-Key: local-demo-key-123" "http://127.0.0.1:8000/merchants/Corner%20Grocer"
```

```text
{"ok":false,"error":{"code":"upstream_unavailable","message":"merchant service is unavailable","details":[]}}
```

The server terminal shows the three attempts:

```text
merchant service connect error on attempt 1
merchant service connect error on attempt 2
merchant service connect error on attempt 3
INFO:     127.0.0.1:44796 - "GET /merchants/Corner%20Grocer HTTP/1.1" 503 Service Unavailable
```

This is the expected behaviour, not a bug: the API reports that its upstream is down. The
demo and the tests replace the merchant service with a fake, which is why they show a 200.
Note the `%20` in the URL: a space in the merchant name must be URL encoded for curl.

### A merchant name with unusual characters gives 422

```bash
curl -s -H "X-API-Key: local-demo-key-123" "http://127.0.0.1:8000/merchants/%3Cscript%3E"
```

```text
{"ok":false,"error":{"code":"validation_error","message":"request validation failed","details":[{"row":null,"field":"path.name","reason":"String should match pattern '^[A-Za-z0-9][A-Za-z0-9 &.'-]{0,99}$'"}]}}
```

Merchant names must start with a letter or digit and may then contain letters, digits,
spaces and `& . ' -`, up to 100 characters. The check happens before any upstream call.

## What to try next

These are small local experiments. They change code or data on your machine only; use
`git checkout -- .` to undo code changes when you are done. Some of them will make a test in
`tests/week02/` fail, which is expected: the tests describe the original behaviour.

1. **Retry with different line endings.** Send the `imp-1` import from the interactive run
   again, but with `\r\n` instead of `\n` in the CSV text. Predict the status code before you
   run it, then read `canonical_text` in `service.py` to check your answer.
2. **Run a stand-in merchant service.** In a third terminal, run
   `python3 -m http.server 8001 --bind 127.0.0.1` from an empty folder, then call
   `/merchants/Corner%20Grocer` again. The stand-in answers 404 for every path, so the API now
   returns `merchant_not_found` instead of `upstream_unavailable`. Stop it with `Ctrl+C`.
3. **Change the retry policy.** In `demo.py`, set `upstream_max_attempts=1` and run the demo.
   Count the `log WARNING` lines for `Offline Books`.
4. **Use a dependency override.** In a new test, build an app with `create_app`, set
   `app.dependency_overrides[get_settings]` to return settings with `api_key=None`, and check
   that an import now gives 503. Look at `test_storage_failure_uses_error_envelope` in
   `test_api.py` for the pattern.
5. **Add a field to a response.** Add a field to `HealthData` in `schemas.py`, then run
   `uv run pytest -q tests/week02`. Read why `test_committed_openapi_matches_code` fails, run
   `uv run python -m labs.week02.export_openapi`, and look at `git diff docs/`.
6. **Look inside the database.** After the interactive run, open the SQLite file with
   `uv run python -c "import sqlite3, tempfile, pathlib; db = pathlib.Path(tempfile.gettempdir()) / 'agentic-ai-lab-week02.sqlite3'; print(sqlite3.connect(db).execute('SELECT transaction_id, amount, typeof(amount) FROM transactions').fetchall())"`
   and check that every amount is stored as text.

## Recorded results

A recorded run of the full quality gate for this week, with labels for how each result was
produced, is in [the Week 02 results](../../reports/week02/results.md).
