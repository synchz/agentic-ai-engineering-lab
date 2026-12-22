# Week 04 test plan: LLM APIs and structured responses

This plan lists the tests Week 04 needs before it can be reviewed. It is derived from the
Week 04 implementation brief (tasks LAB-W04-D01 to LAB-W04-D06). The **Status** column says
whether a test file exists and passes locally (`done`) or is still only planned (`planned`).
A row is marked `done` only after the listed tests were written and ran green with the
commands in [Acceptance commands](#acceptance-commands). The recorded run is in the results
report; this file does not repeat its counts. Nothing in this file is a test
result; actual counts and outputs go in [`reports/week04/results.md`](../../reports/week04/results.md).

## Scope

In scope, all offline and on synthetic data:

- A typed asynchronous provider contract (messages, content blocks, request, result, stop
  reasons, usage, errors) and a deterministic scripted mock provider (D01).
- Versioned prompt templates `vague-v1` and `evidence-only-v1`, ten paired prompt cases and a
  scripted comparison (D02), and an optional adapter for the official `anthropic` SDK
  (pinned to 2.23.0), tested offline with SDK-shaped replies served by `httpx2.MockTransport`.
- A strict `Explanation` model, JSON and evidence membership validation, one bounded repair,
  abstention with stable reason codes and one read-only `lookup_evidence` tool (D03).
- Ordered stream events with a terminal boundary, cancellation, and a finite retry policy
  with backoff and a shared call budget and deadline (D04).
- `POST /explain` in the existing FastAPI app, with the existing envelopes (D05).
- One offline demo, the beginner guide, the results report and ADR 0004 (D06).

Out of scope for every test: live model calls, API keys, network access, paid services,
real financial data, timing or latency measurements, and any claim about real model quality.

## Baseline

| Item | Value |
| ---- | ----- |
| Base branch | `main` at `02153c4` (merge of docs PR #6, Week 03 released) |
| Work branch | `feat/w04-llm-structured-responses` |
| Baseline suite | `uv run --locked pytest -q -m 'not live and not slow'` on the base commit: 542 passed |
| Python / tools | Python 3.12, locked uv environment, Ruff line length 100 |

The baseline count is the starting point only. The Week 01 to Week 03 tests must keep passing
unchanged; Week 04 adds tests and changes none of the earlier ones.

## Conventions

- Test files live in `tests/week04/`. Shared helpers go in `tests/week04/week04_support.py`
  and fixtures in `tests/week04/conftest.py`, as in Weeks 02 and 03.
- The test directories have no `__init__.py`, so pytest needs unique file names across
  weeks. `tests/week01/test_demo.py` already exists, so the brief's `test_demo.py` is named
  `tests/week04/test_week04_demo.py`, matching `test_week02_demo.py` and
  `test_week03_demo.py`.
- Models use `ConfigDict(strict=True, extra="forbid", frozen=True)`. Tests check rejection of
  coercion, extra fields, nulls and blank strings, not only the happy path.
- Async code is tested with `asyncio.run(...)` inside plain test functions. No new test
  plugin is added.
- Time never comes from the wall clock in a deterministic test: retry tests inject a fake
  `sleep` that records requested delays and a fake `clock`.
- Assertions check exact scripted order, status, reason codes and call counts. No test
  asserts on latency.
- No test reads `ANTHROPIC_API_KEY` or any other secret. Sentinel strings stand in for
  secrets and raw provider text, and tests assert they never appear in output.

## Acceptance commands

From the brief, section 6. Run from the repository root:

```bash
uv sync --locked
uv run --locked python -m labs.week04.demo
uv run --locked pytest -q tests/week04
uv run ruff check .
uv run ruff format --check .
uv run pytest
# Same invocation as CI
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest -q -m 'not live and not slow'
# Earlier labs still run
uv run --locked python -m labs.week01.demo
uv run --locked python -m labs.week02.demo
uv run --locked python -m labs.week03.demo
```

## Fixture plan

All fixtures are written by hand for this lab, are synthetic and are covered by the
repository license. They live in `fixtures/synthetic/week04/`.

| File | Contents | Used by |
| ---- | -------- | ------- |
| `ledger_facts.json` | Evidence facts with stable IDs `E-001` (imported transaction count), `E-002` (a categorization fact), `E-003` (missing merchant detail), plus a Decimal total and an instruction-like memo kept as data. Count and total are checked against the Week 01 importer by a test. | D01, D03, D05, D06 |
| `provider_responses.json` | Named mock scenarios. Each is an explicit ordered list of steps: a result (content blocks, normalized stop reason, usage), a provider error, or a stream of events. | D01, D03, D04, D05, D06 |
| `prompt_cases.json` | Exactly ten paired cases `P01` to `P10`. Each case names its evidence IDs, the expected outcome per variant (written before running) and the scenario for each variant. | D02, D06 |
| `explain_cases.json` | The case IDs accepted by `POST /explain`, each mapped to evidence IDs and one scenario. | D05, D06 |

Every loader rejects duplicate JSON keys, unknown fields and unknown references (for example
a case that names a missing scenario or evidence ID). A test checks each file's SHA-256 is
the one printed by the demo.

## Offline and no-network strategy

- The mock provider never imports an SDK and never reads environment variables.
- `tests/week04/conftest.py` has an autouse fixture that replaces `socket.socket.connect`,
  `socket.socket.connect_ex`, `socket.create_connection` and `socket.getaddrinfo` with
  functions that fail the test, so any network attempt in a Week 04 test is an error.
  Creating sockets stays allowed because the asyncio event loop uses a local socket pair.
- A subprocess test imports every new module with a blocked socket and no `ANTHROPIC_API_KEY`
  in the environment, and checks the import succeeds.
- The API is exercised with FastAPI's in-process `TestClient`, never a listening server.

## Test matrix

### LAB-W04-D01: provider contracts (`tests/week04/test_provider.py`)

| Acceptance item (brief) | Planned cases | Status |
| ----------------------- | ------------- | ------ |
| Strict types and bounds | `Message`, content blocks, `ProviderRequest`, `Usage`, `ProviderResult` reject extra fields, coercion (`"5"` for an int, `True` for an int), blank model/system/prompt version, empty messages, non-positive or too large `max_tokens` | done |
| Roles and block placement | Only `user`/`assistant`; `tool_use` only in assistant messages; `tool_result` only in user messages and must match the previous assistant `tool_use` id; unknown block type rejected | done |
| Valid stop reason and block ordering | Multi-block result keeps text, tool use and text in order; `tool_use` stop needs a `tool_use` block | done |
| Missing or unknown status | `stop_reason` absent, `None` or an unknown string is rejected, never treated as complete | done |
| Usage provenance | Counts are strict non-negative ints or `None`; source is `mock` or `provider`; `None` is kept, not turned into 0; summing marks `usage_complete=False` when a count is missing | done |
| Errors | Each `ProviderError` code has a fixed message; permanent codes cannot be retryable; configuration errors are permanent; retry hint bounded and finite; no upstream text in `str()` or `repr()` | done |
| Deterministic mock | Two fresh mock instances on one scenario give equal results; state is per instance | done |
| Sequence exhaustion | Calling past the last scripted step raises an explicit exhaustion error, not a fallback | done |
| No key, env or network for mock; no SDK | Mock works with an empty environment; `anthropic` is not imported when the mock is used | done |
| Import without network or key | Subprocess import of all Week 04 modules with sockets blocked | done |
| Protocol | `MockProvider` satisfies the `Provider` protocol (`generate` and `stream`) | done |
| Fixtures | Scenario loader rejects duplicate keys, unknown step kinds and unknown fields; ledger facts match the Week 01 importer | done |

Prompt-case tests live in `test_structured.py` because they run the `explain` pipeline.

### LAB-W04-D02: prompts, ten paired cases, Claude adapter

Prompt tests in `tests/week04/test_structured.py` (prompt cases) and adapter tests in
`tests/week04/test_claude_provider.py`. The adapter tests are **offline SDK mapping tests**:
the real SDK parses SDK-shaped JSON and server-sent events from an in-memory
`httpx2.MockTransport` and raises its real exception classes; the autouse socket block in
`conftest.py` stays active. They are not live-provider evidence (live: NOT_RUN).

| Acceptance item (brief) | Planned cases | Status |
| ----------------------- | ------------- | ------ |
| Ten paired unique scenarios | `prompt_cases.json` has exactly ten unique IDs `P01`..`P10`, each with both variants | done |
| Same evidence per pair | Both variants of a case build requests from the same evidence | done |
| Stable template versions | `vague-v1` and `evidence-only-v1` produce byte-identical requests on repeated builds | done |
| Schema and data separation | Evidence is serialized JSON in the user message, never in the system prompt; instruction-like evidence stays inside the data | done |
| Few-shot IDs not allowlisted | The illustrative IDs in the example are not accepted by the validator | done |
| Counts and denominators | `compare_prompts` returns 20 observations, per-variant counts with denominator 10, no-call (P04) and unknown-usage cases counted correctly; P10 labeled as a semantic limitation | done |
| Deterministic report | Two runs give equal comparisons | done |
| Missing or invalid key/model/timeout | `ClaudeConfig` and `from_env` raise `not_configured` with no value in the message or chain; zero transport calls | done |
| No implicit live call | Construction makes no request; importing the adapter, and building the default app, does not import the SDK (subprocess check); mock path blocks an SDK import | done |
| SDK request shape | System separate from messages; text, `tool_use` and `tool_result` blocks in order; tools schema; model and `max_tokens`; fixed base URL even with `ANTHROPIC_BASE_URL` set; key only in the auth header | done |
| Explicit timeout and `max_retries=0` | Per-request timeout extension equals `timeout_s`; retry-count header 0; one transport attempt for every 4xx/5xx; injected SDK client with retries is refused | done |
| Multi-block response and usage | Text blocks kept in order; tool request mapped; usage present, absent, partial and malformed stay unknown (`None`), cache counts labeled separately | done |
| Every stop reason | `end_turn` complete; `refusal` refusal (even with valid-looking JSON); `max_tokens` and `model_context_window_exceeded` incomplete; `stop_sequence`, `pause_turn`, missing and unknown unsupported; empty content | done |
| Unsupported or malformed blocks | Thinking, server tool and unknown blocks `unsupported`; tool/stop mismatch, bad tool IDs or inputs, too many blocks and malformed success bodies `bad_response` | done |
| Every error class | 400/401/402/403/404/408/413/422/429/500/502/503/504/529, connect/read/protocol errors and timeouts mapped to fixed codes; retry hints bounded; `x-should-retry: false` honored | done |
| No secrets | Key, upstream body text, request ID and SDK exception absent from `repr`, `str`, tracebacks, `__cause__`/`__context__` and logs, including with SDK debug logging requested | done |
| Retry ownership | Through `explain`: 529 then 429 (hint) then valid gives 3 transport calls and fake sleeps `[0.1, 0.3]`; 401 and timeouts make one call | done |
| Stream mapping | SDK events to normalized events; split JSON validates only after `message_stop`; refusal, truncation, unknown stop, missing `message_stop`, tool use, unsupported blocks, out-of-order events, error event after partial output; cancellation and deadline close the SDK stream once | done |
| Lifecycle | `aclose`/context manager closes the HTTP client; calls after close fail without a request | done |

### LAB-W04-D03: structured outputs and the tool (`tests/week04/test_structured.py`)

| Acceptance item (brief) | Planned cases | Status |
| ----------------------- | ------------- | ------ |
| Valid fixture accepted | The brief's teaching example with `E-001`, `E-002` validates | done |
| Unknown evidence rejected | `E-999` fails membership with category `unknown_evidence`; the ID is not in the error message | done |
| Strict schema | Wrong list/string types, `null`, missing field, unknown field, duplicate JSON key, duplicate evidence ID, blank strings, size and count bounds | done |
| Case-sensitive IDs | `e-001` does not match `E-001` | done |
| Context rules | Empty context abstains with `no_evidence` and zero calls; duplicate or malformed fact IDs rejected | done |
| Invalid JSON, prose, fences | Rejected as `invalid_json`, never extracted | done |
| Stop reason before parsing | Valid-looking JSON under `incomplete` or `refusal` abstains without parsing or repair | done |
| Repair paths | Valid first (no repair); invalid then valid (1 repair); invalid then invalid (abstain); unknown ID then repair rechecked; no repair on refusal, incomplete or cancellation | done |
| Tool | Valid request, result correlated by id and appended in order, final validation; unknown tool, invalid args, unknown ID, multiple blocks, repeated tool and tool on repair all rejected without dispatch | done |
| Counts and safety | Attempts, repair and tool counts asserted; no raw invalid response in the public outcome | done |
| Known ID, unsupported claim | Validates structurally and is labeled as a limitation, not semantic success | done |

### LAB-W04-D04: streaming and retry (`tests/week04/test_stream.py`)

| Acceptance item (brief) | Planned cases | Status |
| ----------------------- | ------------- | ------ |
| Split chunks | JSON split across deltas, including inside an escape and a multi-byte character, assembles and validates | done |
| Sequence rules | Empty stream, duplicate start, out-of-order, duplicate or missing sequence, missing or extra terminal, events after terminal, unknown event | done |
| Failure paths | Error before and after partial text; truncation or refusal with valid-looking JSON; malformed final JSON; buffer bound | done |
| Timeout and cancellation | Stalled stream hits the deadline; task cancelled during stream and during backoff sleep propagates `CancelledError`; iterator closed exactly once; no orphan task | done |
| Usage | Usage snapshots replace, not add; missing usage marked incomplete | done |
| Retry | Transient then success; repeated transient stops at the cap; permanent error tried once; missing key makes zero calls; no retry after output or tool; shared budget across tool, repair and retry; no sleep after final failure | done |
| Policy and hints | Invalid policy values rejected; valid `retry_after` honored; too-long hint stops; deadline expiry; fake sleeper records the exact delay sequence | done |
| Outage | Exhausted outage ends with no validated output | done |

### LAB-W04-D05: `POST /explain` (`tests/week04/test_api_llm.py`)

| Acceptance item (brief) | Planned cases | Status |
| ----------------------- | ------------- | ------ |
| Valid case | 200, `status=validated`, explanation present, facts equal the fixture | done |
| Rejections before dispatch | Unknown case 404; malformed body, unknown fields, attempts to send provider, key, model, prompt or tool fields 422; provider factory never called | done |
| Abstentions | No evidence, refusal, incomplete, malformed, unknown evidence, rejected tool: 200 with `status=abstained`, no explanation, facts kept | done |
| Repair and tool | Successful repair; capped failed repair; permitted tool then valid final answer; repeated tool abstains | done |
| Technical errors | Exhausted transient outage 503 `llm_unavailable`; timeout 504 `llm_timeout`; bad response 502 `llm_bad_response`; missing config 503 `llm_not_configured`; permanent provider failure 502; unexpected error 500 | done |
| Usage and counts | Usage source and counts, unknown usage marked incomplete; attempt, repair and tool counts | done |
| Isolation | Independent requests do not share scripted state | done |
| No secrets or raw output | Sentinel raw text and key never appear in bodies or logs | done |
| Existing behavior | `/health` unchanged; protected routes still need `X-API-Key`; imports still work; stored transactions unchanged after LLM errors; `/explain` never calls the merchant upstream | done |
| OpenAPI | `/explain` appears with request, response and error models | done |

### LAB-W04-D06: demo (`tests/week04/test_week04_demo.py`)

| Acceptance item (brief) | Planned cases | Status |
| ----------------------- | ------------- | ------ |
| Default run | Exit 0, every section heading and key outcome label present, no stderr | done |
| Repeatable | Two runs give identical stdout | done |
| No network, no key | Sockets blocked and `ANTHROPIC_API_KEY` unset; demo still exits 0 | done |
| Fixture failures | Missing or corrupt fixture exits 1 with one safe line on stderr and no success banner | done |
| Module entry point | `python -m labs.week04.demo` exits 0 from the repository root | done |
| Docs match output | README and results report embed the exact demo stdout (compared by a test) | done |

## Known gaps

- **Live provider (D02): NOT_RUN.** No request was sent to the real Claude API. A live call
  needs explicit consent and a budget and is not part of acceptance.
