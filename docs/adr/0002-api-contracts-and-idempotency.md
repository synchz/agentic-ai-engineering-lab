# 0002: API contracts and idempotency

## Status

Proposed

## Context

Week 02 exposes the Week 01 transaction import through a local HTTP API. Clients retry
requests after timeouts and dropped connections, so the same import can arrive more than
once. A retry must not store duplicate transactions, and a client that reuses an id by
mistake must be told instead of silently getting someone else's result.

The importer from Week 01 returns valid rows alongside row errors. That suits reporting, but
an API that stores part of a file leaves the client unsure what was saved. The API also
calls a merchant metadata service that can be slow or down, and clients need to tell those
cases apart.

## Decision

- Every response uses an envelope. Success is `{"ok": true, "data": ...}`. Every error,
  including FastAPI request validation errors, unknown routes and unexpected failures, is
  `{"ok": false, "error": {"code", "message", "details"}}`. An unexpected failure returns a
  generic 500 `internal_error` with no exception details. Error details carry a row, a
  field and a reason, never the rejected value.
- Request models are strict Pydantic models that forbid unknown fields. CSV arrives as text
  inside JSON; local file paths are never accepted.
- The client sends an `import_id`. The server stores it with a sha256 fingerprint of the
  canonical payload (no byte order mark, LF line endings, UTF-8). The parser reads that same
  canonical text, so stored values always match the fingerprint. The first valid import
  returns 201. The same `import_id` with the same fingerprint returns 200 and the stored body.
  The same `import_id` with a different fingerprint returns 409.
- An import is all or nothing. Any invalid row rejects the import with 422 and lists every
  row error. A transaction id that the lookup route could not reach is one of those row
  errors: it must be at most 128 characters and use only letters, digits, `-` and `_`, so it
  always fits in one URL path segment. A transaction id already stored by another import
  rejects it with 409. The
  import row and its transaction rows are written in one SQLite `BEGIN IMMEDIATE`
  transaction, and any failure rolls it back.
- An oversized `csv_text` returns 413 rather than 422, because the request is valid but too
  large to accept.
- SQLite through the standard library `sqlite3` module. Amounts are stored as text.
- The app is built by `create_app(settings)`. The lifespan handler creates the repository and
  the HTTP client and puts them on `app.state`; routes receive them through `Depends`.
- Merchant lookups use `httpx.AsyncClient` with separate connect and read timeouts. Only GET
  requests are retried, only after a connect error, 502 or 503, and at most
  `upstream_max_attempts` times in total. Upstream timeouts map to 504, unavailability to
  503 and unexpected answers to 502. Any other transport error also maps to 503, without a
  retry, because the request may have reached the service.
- Write and merchant endpoints need a shared demo key in `X-API-Key`, read from
  `LAB_API_KEY`. When it is unset, those endpoints return 503 instead of running without a
  check.

## Consequences

- Clients can retry an import safely, and can tell a replay (200) from a first write (201).
- A bad file stores nothing, so clients fix and resend the whole file. A rejected
  `import_id` stays free for that resend.
- Fingerprints depend on the exact CSV text apart from line endings, so reordering rows or
  changing spacing counts as a different payload and returns 409. A CR or CRLF line break
  inside a quoted field is stored as LF.
- `BEGIN IMMEDIATE` serialises writers. That is fine for a local service and keeps the
  duplicate checks consistent, but it limits write throughput.
- The size limit is checked on `csv_text` after the JSON body is parsed. A request body far
  larger than the limit is still read before it is rejected, which is acceptable for a local
  service but needs a body size limit at the server or proxy before any wider deployment.
- The shared key is a demo control, not real authentication. A later week can replace it
  without changing the routes, because the check is a single dependency.
