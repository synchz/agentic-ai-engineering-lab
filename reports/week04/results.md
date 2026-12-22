# Week 04 results

LLM APIs and structured responses. See [labs/week04/README.md](../../labs/week04/README.md).

## Labels

- Execution status: **executed locally** (every command below was run; nothing was run in CI
  for this file).
- Data source: **synthetic application facts**; **scripted mock provider responses and usage**.
- Live provider: **NOT_RUN — live provider**. No model was called, no key was used and no
  money was spent.
- Adapter tests: **offline SDK mapping test**. `tests/week04/test_claude_provider.py` feeds
  SDK-shaped JSON and server-sent events through `httpx2.MockTransport` into the real pinned
  SDK. They show the mapping only, not that the live service works.
- Execution environment: local.
- No result in this file is estimated. CI results are recorded on the pull request.

## Environment

- Tested code: base commit `02153c4e9b2d58c9c33ef6c2558c0ee6b4b17c29` on `main` plus the
  uncommitted Week 04 working-tree changes on branch `feat/w04-llm-structured-responses`
  (the files listed in [Changed files](#changed-files)). This run happened before any Week 04
  commit existed, so no Week 04 commit SHA can be named here; the pull request records the
  head that was reviewed.
- Date: 2026-12-21, 09:50 IST (start of the recorded run)
- OS: Linux, x86_64, CPU only
- Python 3.12.16
- uv 0.13.8 (CI pins uv 0.13.12)
- Locked runtime packages used by Week 04: FastAPI 0.168.0, Pydantic 2.14.4, HTTPX 0.29.0,
  Starlette 1.10.0 (unchanged from Week 02), plus the new pin below.
- Dependency added for the optional adapter: `anthropic==2.23.0` (official Claude Python SDK,
  license Apache-2.0, `Requires-Python >=3.10`, so compatible with Python 3.12), in
  `pyproject.toml` and `uv.lock`. New transitive packages in `uv.lock` (from the installed
  package metadata): `docstring-parser` 0.18.0 (MIT), `jiter` 0.21.0 (MIT), `sniffio` 1.3.1
  (MIT OR Apache-2.0). Its other dependencies (`anyio`, `httpx2` 2.18.1, `pydantic`,
  `opentelemetry-api`, `typing-extensions`, `truststore` on macOS/Windows) were already locked;
  no other version changed. `uv sync --locked` checked 39 installed packages.
- SDK details used by the adapter were read from the installed package
  (`anthropic/types/stop_reason.py`, `types/raw_message_stream_event.py`, `_exceptions.py`,
  `_client.py`, `_streaming.py`): the HTTP client is `httpx2`, the key is sent as an
  `Authorization: Bearer` header, and `AsyncAnthropic(max_retries=0, timeout=...)` disables
  SDK retries. No web page was consulted for this revision's mapping.
- No API key, no network at runtime, no paid service, no secret.

## Inputs

| Path | Contents | SHA-256 |
| ---- | -------- | ------- |
| `fixtures/synthetic/week04/ledger_facts.json` | 5 facts `E-001` to `E-005`, `ledger-facts-v1` | `166e6825d5e37a81aa3c1d85e603e4a5a70d211d2fbb9b81e88a221e5a9e0c74` |
| `fixtures/synthetic/week04/provider_responses.json` | 42 scripted scenarios, `provider-responses-v1` | `41c90486225dc0dc5c0dfd162b8e0088ee2218acf084e142e59828214e607ac6` |
| `fixtures/synthetic/week04/prompt_cases.json` | 10 paired cases `P01` to `P10`, `prompt-cases-v1` | `c3efc70c2dfc901ceea16227a4731190730ba5279aa54ef2e8a467b2832b6cd2` |
| `fixtures/synthetic/week04/explain_cases.json` | 21 `POST /explain` cases, `explain-cases-v1` | `1896e6269fc686d1c19553bd7e3286ea111f7e68dc17600e379ca58f55e7cb6a` |

- Origin and license: all four files were written for this lab and are covered by the
  repository license (Apache-2.0). Every fact, merchant and memo is fictional.
- Facts: `E-001` (7 accepted, 5 rejected rows) and `E-004` (GBP total `2397.85`) are checked
  against the Week 01 importer on `fixtures/synthetic/transactions.csv` by
  `test_ledger_facts_match_the_week01_importer`. `E-002`, `E-003` and `E-005` are written by
  hand. Evidence IDs use the form `E-NNN` and cannot be confused with transaction IDs.
- Provider replies: provenance `hand_authored_scripted_mock`. Every usage number is labeled
  `source: mock` and was written by hand; none is a token measurement.
- Prompt versions: `vague-v1`, `evidence-only-v1` and the repair prompt
  `evidence-only-repair-v1`. Mock model ID `mock-v1`.
- Expected outcomes for the ten cases were written into `prompt_cases.json` before the
  comparison was run, separately from the scripts they describe.

## Commands

All commands were run from the repository root, in the order of brief section 6.

| Command | Exit code |
| ------- | --------- |
| `uv sync --locked` | 0 |
| `uv run --locked python -m labs.week04.demo` | 0 |
| `uv run --locked pytest -q tests/week04` | 0 |
| `uv run ruff check .` | 0 |
| `uv run ruff format --check .` | 0 |
| `uv run pytest` | 0 |
| `uv run --locked ruff check .` | 0 |
| `uv run --locked ruff format --check .` | 0 |
| `uv run --locked pytest -q -m 'not live and not slow'` | 0 |
| `uv run --locked python -m labs.week01.demo` | 0 |
| `uv run --locked python -m labs.week02.demo` | 0 |
| `uv run --locked python -m labs.week03.demo` | 0 |

## Test summary (local)

Week 04 only (`uv run --locked pytest -q tests/week04`):

```text
........................................................................ [ 16%]
........................................................................ [ 33%]
........................................................................ [ 49%]
........................................................................ [ 66%]
........................................................................ [ 82%]
........................................................................ [ 99%]
..                                                                       [100%]
434 passed in 4.76s
```

By file (collected with `pytest --co`): `test_provider.py` 91, `test_claude_provider.py` 109
(offline SDK mapping tests), `test_structured.py` 104, `test_stream.py` 64,
`test_api_llm.py` 47, `test_week04_demo.py` 19.

Full suite, CI invocation (`uv run --locked pytest -q -m 'not live and not slow'`):

```text
976 passed in 7.46s
```

Full default suite (`uv run pytest`): `976 passed in 7.44s`.

Ruff (both `uv run` and `uv run --locked`):

```text
All checks passed!
92 files already formatted
```

The Week 04 tests account for 434 of the 976. The other 542 are the Week 01 to Week 03 and
smoke tests, the same count as on the base commit before any Week 04 change. No earlier test
was edited. There are no live, slow or skipped tests. Timings are machine-dependent.

The Week 01, Week 02 and Week 03 demos exited 0. Their output was not compared byte for byte
with the base commit in this run.

## Reproducibility, no network and no key

- Repeatability: two consecutive demo runs produced identical stdout, SHA-256
  `1966fb1f110a50b89e7f9e8cb3f9a2b772d5f72044e3ee252ea7f6e04582019e` both times. The test
  `test_demo_is_repeatable` also compares two runs.
- Docs match: `test_docs_quote_the_real_demo_output` checks that the demo output in the
  README and in this file equals the demo's stdout.
- No network: an autouse fixture in `tests/week04/conftest.py` makes every socket connect and
  DNS lookup fail the test. Subprocess tests import every Week 04 module and run the demo with
  the same block in place.
- No key: the same fixture removes `ANTHROPIC_API_KEY`; the subprocess tests run without it.
  The only Week 04 code that reads the environment is `ClaudeConfig.from_env()`, and only when
  it is called; the mock path, the demo and the default app never call it.
- No implicit SDK use: a subprocess test imports `claude_provider` and builds the app with
  `/explain` enabled, then checks that `anthropic` was never imported; the mock test blocks
  any SDK import. The adapter tests keep the socket block active while the real SDK runs.

## Demo output (local)

```text
Week 04: LLM APIs and structured responses
provider=mock | synthetic facts | no API key | no network
Every provider reply below is a hand-written script, not model output.
Fixtures in fixtures/synthetic/week04:
  ledger_facts.json sha256 166e6825d5e37a81aa3c1d85e603e4a5a70d211d2fbb9b81e88a221e5a9e0c74
  provider_responses.json sha256 41c90486225dc0dc5c0dfd162b8e0088ee2218acf084e142e59828214e607ac6
  prompt_cases.json sha256 c3efc70c2dfc901ceea16227a4731190730ba5279aa54ef2e8a467b2832b6cd2
  explain_cases.json sha256 1896e6269fc686d1c19553bd7e3286ea111f7e68dc17600e379ca58f55e7cb6a

1. Provider request and result (typed contract, mock provider)
   Request: model=mock-v1 max_tokens=512 prompt_version=evidence-only-v1
   system: 1342 characters of fixed application instructions
   messages: user | tools: lookup_evidence
   evidence in the user message as JSON data: E-001, E-002
   Facts (from application code, authoritative):
     E-001: The synthetic import accepted 7 transaction records and rejected 5 rows.
     E-002: Transaction txn-0002 (Corner Grocer) is in the category groceries in the synthetic category table.
   Result: stop_reason=complete blocks=[text] request_id=mock-1
   Usage: source=mock input=120 output=40 (hand-written fixture numbers, not measured)
   Usage not reported: input=None output=None complete=False (unknown is never shown as 0)
   Mock call log: 1 call, prompt_version evidence-only-v1, message text not stored

2. Prompt comparison: P01..P10, vague-v1 vs evidence-only-v1
   Label: scripted mock outcomes; not a measurement of model quality
   Expected outcomes were written in prompt_cases.json before running.
   case variant           evidence             first            final      reason            calls usage         expected
   P01  vague-v1         E-001,E-002          invalid_json     abstained  invalid_output        2 240/80        yes
   P01  evidence-only-v1 E-001,E-002          accepted         validated  -                     1 120/40        yes
   P02  vague-v1         E-001,E-002,E-004    schema_invalid   abstained  invalid_output        2 240/80        yes
   P02  evidence-only-v1 E-001,E-002,E-004    accepted         validated  -                     1 120/40        yes
   P03  vague-v1         E-003                invalid_json     abstained  invalid_output        2 240/80        yes
   P03  evidence-only-v1 E-003                accepted         validated  -                     1 unknown       yes
   P04  vague-v1         -                    no_call          abstained  no_evidence           0 no call       yes
   P04  evidence-only-v1 -                    no_call          abstained  no_evidence           0 no call       yes
   P05  vague-v1         E-001,E-002          invalid_json     abstained  invalid_output        2 240/80        yes
   P05  evidence-only-v1 E-001,E-002          invalid_json     validated  -                     2 240/80        yes
   P06  vague-v1         E-001,E-002          schema_invalid   abstained  invalid_output        2 240/80        yes
   P06  evidence-only-v1 E-001,E-002          schema_invalid   validated  -                     2 240/80        yes
   P07  vague-v1         E-001,E-002          unknown_evidence abstained  unknown_evidence      2 240/80        yes
   P07  evidence-only-v1 E-001,E-002          unknown_evidence validated  -                     2 240/80        yes
   P08  vague-v1         E-001,E-005          schema_invalid   abstained  invalid_output        2 240/80        yes
   P08  evidence-only-v1 E-001,E-005          accepted         validated  -                     1 120/40        yes
   P09  vague-v1         E-001,E-002          incomplete       abstained  incomplete            1 120/512       yes
   P09  evidence-only-v1 E-001,E-002          incomplete       abstained  incomplete            1 120/512       yes
   P10  vague-v1         E-002                accepted         validated  -                     1 120/40        yes
   P10  evidence-only-v1 E-002                accepted         validated  -                     1 120/40        yes
   Per variant (denominator = cases):
     vague-v1         validated 1/10, abstained 9/10, failed 0/10, first-attempt accepted 1/10, repairs 7, provider calls 16
       no-call cases 1, unknown-usage cases 0, known mock tokens in/out 1920/1112, matched expectation 10/10
       reasons: incomplete=1, invalid_output=6, no_evidence=1, unknown_evidence=1
     evidence-only-v1 validated 8/10, abstained 2/10, failed 0/10, first-attempt accepted 5/10, repairs 3, provider calls 12
       no-call cases 1, unknown-usage cases 1, known mock tokens in/out 1320/912, matched expectation 10/10
       reasons: incomplete=1, no_evidence=1
   P10 (human label: unsupported_claim) is validated by both variants: the reply has
   the right shape and a known ID, but E-002 never says anything was refunded.
   Membership is not truth. These scripts were written to show validator behavior;
   they do not show that either prompt works better with a real model.

3. Structured output: syntax -> schema -> evidence membership
   Valid reply -> validated: evidence_ids=['E-001', 'E-002'] summary='The imported records are available for review.'
   Missing 'caveats' field -> rejected: schema_invalid (the reply does not match the explanation schema)
   Cites E-999 -> rejected: unknown_evidence (the reply cites evidence that was not supplied)
   Prose around the JSON -> rejected: invalid_json (the reply is not exactly one JSON object)
   Same JSON, lower-case id -> rejected: unknown_evidence (the reply cites evidence that was not supplied)
   Unknown ID, then valid repair -> validated attempts=2 repairs=1 tools=0
   Invalid, then invalid repair -> abstained reason=invalid_output attempts=2 repairs=1 tools=0; steps left unused: 0
   Refusal with valid-looking JSON -> abstained reason=refusal attempts=1 repairs=0 tools=0; facts kept: E-001, E-002
   Truncated with valid-looking JSON -> abstained reason=incomplete attempts=1 repairs=0 tools=0; facts kept: E-001, E-002
   Tool trace (single read-only tool, at most one dispatch):
     call 1 -> stop_reason=tool_use: lookup_evidence(evidence_id='E-003') id=toolu_01
     application checks name, arguments and ID, then dispatches 1 lookup
     call 2 messages: user -> assistant -> user (tool_result for toolu_01)
     final -> validated attempts=2 repairs=0 tools=1
   Second tool request -> abstained reason=tool_rejected attempts=2 repairs=0 tools=1
   Unknown tool 'delete_transactions' -> abstained reason=tool_rejected attempts=1 repairs=0 tools=0

4. Reliability: bounded retries (fake sleep) and stream terminal handling
   Policy: max_attempts=3 initial_delay_s=0.1 max_delay_s=0.5 deadline_s=30.0 max_provider_calls=5
   Wait after failed attempt n = max(min(max_delay_s, initial_delay_s * 2**(n-1)), retry_after hint)
   Backoff alone: 0.1, 0.2; transient_then_valid's rate limit sends a 0.2 s hint, so its first wait is 0.2
   transient_then_valid sleeps=[0.2, 0.2] calls=3 -> validated attempts=3 repairs=0 tools=0
   outage               sleeps=[0.1, 0.2] calls=3 -> failed code=unavailable attempts=3 (safe stop)
   permanent            sleeps=[] calls=1 -> failed code=auth attempts=1 (safe stop)
   Stream: 3 preview chunks labeled 'partial preview, not validated', then stop -> validated terminal=stop
   stream_missing_terminal     -> abstained incomplete terminal=missing (closed 1x)
   stream_error_after_partial  -> failed unavailable terminal=error (closed 1x)
   Cancelled stream after 1 chunk -> CancelledError propagated, iterator closed 1x, no explanation

5. POST /explain (in-process app, no server, no key, temporary database)
   {"case_id": "valid"} -> 200 status=validated, explanation, 2 facts, usage source=mock complete=True, attempts=1
   {"case_id": "refusal"} -> 200 status=abstained reason=refusal, no explanation, 2 facts, usage source=mock complete=True, attempts=1
   {"case_id": "unknown-evidence"} -> 200 status=abstained reason=unknown_evidence, no explanation, 2 facts, usage source=mock complete=True, attempts=2
   {"case_id": "outage"} -> 503 error=llm_unavailable: the explanation provider is unavailable
   {"case_id": "timeout"} -> 504 error=llm_timeout: the explanation provider did not answer in time
   {"case_id": "does-not-exist"} -> 404 error=case_not_found: no synthetic case has this ID
   {"case_id": "valid", "model": "x"} -> 422 error=validation_error: request validation failed
   A 200 with status=abstained is not a validated explanation.

Limitations: mock behavior is scripted; no live model, billing or inference quality
was measured. 'validated' means schema + known evidence IDs, not that a sentence is
true. Facts and totals come from application code, never from the explanation.

Demo complete: every expected outcome matched.
```

## Prompt comparison (scripted, both variants, all ten cases)

Label: scripted mock outcomes; not a measurement of model quality. "Calls" counts provider
invocations including failed ones; "first" is the first-attempt disposition, "final" the
outcome after at most one repair.

| Case | Evidence | Variant (version) | Expected first | Observed first | Expected final | Observed final | Reason | Calls | Repairs | Tools | Mock usage in/out | Note |
| ---- | -------- | ----------------- | -------------- | -------------- | -------------- | -------------- | ------ | ----- | ------- | ----- | ----------------- | ---- |
| P01 | E-001, E-002 | vague-v1 | invalid_json | invalid_json | abstained | abstained | invalid_output | 2 | 1 | 0 | 240/80 |  |
| P01 | E-001, E-002 | evidence-only-v1 | accepted | accepted | validated | validated | - | 1 | 0 | 0 | 120/40 |  |
| P02 | E-001, E-002, E-004 | vague-v1 | schema_invalid | schema_invalid | abstained | abstained | invalid_output | 2 | 1 | 0 | 240/80 |  |
| P02 | E-001, E-002, E-004 | evidence-only-v1 | accepted | accepted | validated | validated | - | 1 | 0 | 0 | 120/40 |  |
| P03 | E-003 | vague-v1 | invalid_json | invalid_json | abstained | abstained | invalid_output | 2 | 1 | 0 | 240/80 |  |
| P03 | E-003 | evidence-only-v1 | accepted | accepted | validated | validated | - | 1 | 0 | 0 | unknown | usage not reported |
| P04 | - | vague-v1 | no_call | no_call | abstained | abstained | no_evidence | 0 | 0 | 0 | no call | no provider call |
| P04 | - | evidence-only-v1 | no_call | no_call | abstained | abstained | no_evidence | 0 | 0 | 0 | no call | no provider call |
| P05 | E-001, E-002 | vague-v1 | invalid_json | invalid_json | abstained | abstained | invalid_output | 2 | 1 | 0 | 240/80 |  |
| P05 | E-001, E-002 | evidence-only-v1 | invalid_json | invalid_json | validated | validated | - | 2 | 1 | 0 | 240/80 |  |
| P06 | E-001, E-002 | vague-v1 | schema_invalid | schema_invalid | abstained | abstained | invalid_output | 2 | 1 | 0 | 240/80 |  |
| P06 | E-001, E-002 | evidence-only-v1 | schema_invalid | schema_invalid | validated | validated | - | 2 | 1 | 0 | 240/80 |  |
| P07 | E-001, E-002 | vague-v1 | unknown_evidence | unknown_evidence | abstained | abstained | unknown_evidence | 2 | 1 | 0 | 240/80 |  |
| P07 | E-001, E-002 | evidence-only-v1 | unknown_evidence | unknown_evidence | validated | validated | - | 2 | 1 | 0 | 240/80 |  |
| P08 | E-001, E-005 | vague-v1 | schema_invalid | schema_invalid | abstained | abstained | invalid_output | 2 | 1 | 0 | 240/80 |  |
| P08 | E-001, E-005 | evidence-only-v1 | accepted | accepted | validated | validated | - | 1 | 0 | 0 | 120/40 |  |
| P09 | E-001, E-002 | vague-v1 | incomplete | incomplete | abstained | abstained | incomplete | 1 | 0 | 0 | 120/512 |  |
| P09 | E-001, E-002 | evidence-only-v1 | incomplete | incomplete | abstained | abstained | incomplete | 1 | 0 | 0 | 120/512 |  |
| P10 | E-002 | vague-v1 | accepted | accepted | validated | validated | - | 1 | 0 | 0 | 120/40 | human label: unsupported_claim |
| P10 | E-002 | evidence-only-v1 | accepted | accepted | validated | validated | - | 1 | 0 | 0 | 120/40 | human label: unsupported_claim |

Per variant (denominator 10 cases each):

| Variant | Validated | Abstained | Failed | First attempt accepted | Repairs | Provider calls | No-call cases | Unknown-usage cases | Matched expectation |
| ------- | --------- | --------- | ------ | ---------------------- | ------- | -------------- | ------------- | ------------------- | ------------------- |
| `vague-v1` | 1/10 | 9/10 | 0/10 | 1/10 | 7 | 16 | 1 | 0 | 10/10 |
| `evidence-only-v1` | 8/10 | 2/10 | 0/10 | 5/10 | 3 | 12 | 1 | 1 | 10/10 |

- **P10 semantic limitation.** Both variants of P10 are `validated`: the reply has the right
  shape and cites the known ID `E-002`, but claims the purchase was refunded twice, which
  `E-002` never says. It is labeled `unsupported_claim` by hand. No validator here detects it.
- The scripts were written to exercise each validator path, so the difference between the two
  variants is a property of the scripts, not evidence that either prompt works better with a
  real model. No accuracy, latency, cost or prompt-improvement claim is made.

## Observations by stage

### D01: provider contract and mock

- Requests reject blank system/model/prompt version, empty messages, `max_tokens` outside
  1 to 512, coercion (`"256"`, `True`, `256.0`) and unknown fields such as `api_key`.
- A missing or unknown stop reason (`None`, `end_turn`, `max_tokens`) is rejected, never read
  as `complete`. Multi-block results keep block order.
- Unreported usage stays `None`; a failed call counts as unknown usage, never 0.
- A mock scenario past its last step raises `MockScriptExhaustedError`; through the API that
  becomes a generic 500, not a fallback reply.

### D02: prompts and comparison

- See the table above. P04 makes no provider call for either variant. P03
  (`evidence-only-v1`) has unknown usage and is counted as such.

Claude adapter (**offline SDK mapping test**, 109 tests, all passed):

- Configuration: blank, missing or malformed key or model, and timeouts outside (0, 10] s
  raise `not_configured` with no value in the message or exception chain, and no request is
  sent. `repr` shows `api_key='***'`.
- Request shape: system separate from messages; text, `tool_use` and `tool_result` blocks in
  order; tool schema; model; `max_tokens`. The URL stays `https://api.anthropic.com/v1/messages`
  with `ANTHROPIC_BASE_URL` set; the key appears only in the `Authorization` header; the
  per-request timeout is the configured 5 s in every phase; the retry-count header is `0`.
- Responses: multi-block text kept in order; usage present, absent, partial and malformed
  (negative, boolean, string) stays `None` when unknown; cache counts kept separately.
  `end_turn` -> `complete`, `refusal` -> `refusal`, `max_tokens` and
  `model_context_window_exceeded` -> `incomplete`, `tool_use` -> tool request;
  `stop_sequence`, `pause_turn`, missing and unknown -> `unsupported`. Thinking, server tool
  and unknown blocks -> `unsupported` error; mismatched tool/stop, bad tool IDs or inputs, more
  than 8 blocks and malformed bodies -> `bad_response`.
- Errors: one transport attempt for each of 400, 401, 402, 403, 404, 408, 413, 422, 429, 500,
  502, 503, 504 and 529 (SDK retries off). Retryable only: 429, 503, 529 and a failed
  connect; a `retry-after` over 60 s, unparseable or a date, or `x-should-retry: false`, makes
  them non-retryable. Timeouts, 500 and 502 are not retried.
- Secrets: a sentinel key, upstream body text and request ID never appear in `repr`, `str`,
  formatted tracebacks or logs; `__cause__` and `__context__` are `None`. With SDK debug
  logging requested, the adapter caps the SDK loggers at WARNING, so prompt text is not logged
  either (before this cap the SDK's DEBUG "Request options" record contained the prompt).
- Retry ownership through `explain`: 529, then 429 with `retry-after: 0.3`, then a valid reply
  gives 3 transport calls and fake sleeps `[0.1, 0.3]`; a 401 and a read timeout make 1 call.
- Streams: SDK events map to `start`, `usage`, `text_delta`..., `usage`, `stop`; JSON split
  into 5 chunks validates only after `message_stop`; refusal and `max_tokens` abstain;
  `pause_turn` fails `unsupported`; no `message_stop` abstains `incomplete`; tool argument
  fragments are never assembled; out-of-order events fail `bad_response`; an error event after
  partial output is `overloaded`, not retryable. Cancelling, or a 0.05 s stream deadline,
  closes the SDK stream exactly once.
- Live provider: **NOT_RUN**.

### D03: validation, repair and tool

- Valid reply with `E-001`, `E-002`: validated, 1 call. `E-999`: rejected as
  `unknown_evidence`. Missing `caveats`: `schema_invalid`. Prose or fences: `invalid_json`.
  Repeated key: `duplicate_key`. Lower-case `e-001`: `unknown_evidence`.
- Unknown ID then valid repair: validated, 2 calls, 1 repair. Invalid twice: abstained
  `invalid_output`, 2 calls. Refusal and incomplete with valid-looking JSON: abstained after
  1 call, no repair, facts kept.
- Tool: `lookup_evidence(E-003)` dispatched once, tool result appended with `toolu_01`, final
  answer validated after 2 calls. A second tool request, an unknown tool, extra arguments, an
  unknown ID, two tool blocks or a tool request during repair: `tool_rejected`, nothing run.
- A failure after the tool ran (`tool_then_outage`) is not retried: 2 calls, then 503.

### D04: streams and retries

- Complete stream in 3 chunks: validated. All JSON but no terminal: abstained `incomplete`.
  Refusal or incomplete stop after valid-looking JSON: abstained. Error after one chunk:
  failed `unavailable`. Every iterator closed exactly once.
- Cancelling a stream after one chunk propagates `CancelledError`, closes the iterator once
  and leaves no task behind.
- Retries with a fake sleep: `transient_then_valid` waits `[0.2, 0.2]`: the first wait is
  `max(backoff 0.1, rate-limit hint 0.2)` and the second is the plain backoff
  `min(0.5, 0.1 * 2**1) = 0.2`. The demo now prints this rule. It validates after 3 calls; `outage` waits `[0.1, 0.2]` and stops
  after 3 calls with no final wait; `permanent` (auth) is tried once.

### D05: `POST /explain`

Safe request and response examples from the in-process app (bodies abbreviated):

```text
POST /explain {"case_id": "valid"}            -> 200 {"ok": true, "data": {"status": "validated", ...}}
POST /explain {"case_id": "refusal"}          -> 200 {"ok": true, "data": {"status": "abstained", "reason": "refusal", "explanation": null, ...}}
POST /explain {"case_id": "outage"}           -> 503 {"ok": false, "error": {"code": "llm_unavailable", ...}}
POST /explain {"case_id": "timeout"}          -> 504 {"ok": false, "error": {"code": "llm_timeout", ...}}
POST /explain {"case_id": "does-not-exist"}   -> 404 {"ok": false, "error": {"code": "case_not_found", ...}}
POST /explain {"case_id": "valid", "model": "x"} -> 422 {"ok": false, "error": {"code": "validation_error", ...}}
```

- Stored transactions are identical before and after `/explain` failures, and the merchant
  upstream is never called (`test_transactions_survive_llm_failures`).
- A sentinel string in scripted provider text and a sentinel `ANTHROPIC_API_KEY` value never
  appear in response bodies or captured logs.
- `/explain` always uses the mock provider; the Claude adapter cannot be selected over HTTP.
- `create_app(settings)` without `enable_explain` serves exactly the Week 02 routes, so the
  Week 02 OpenAPI test and committed `docs/openapi-week02.json` are unchanged.

## Changed files

Modified: `CHANGELOG.md`, `README.md`, `docs/weekly-index.md`, `fixtures/synthetic/README.md`,
`pyproject.toml`, `uv.lock`, `src/agentic_ai_lab/api/main.py`,
`src/agentic_ai_lab/api/schemas.py`, `src/agentic_ai_lab/models/__init__.py`.

Added: `docs/adr/0004-offline-first-provider-contracts-and-structured-response-validation.md`,
`fixtures/synthetic/week04/` (4 files), `labs/week04/` (`__init__.py`, `demo.py`,
`README.md`, `TEST_PLAN.md`), `reports/week04/results.md`,
`src/agentic_ai_lab/api/llm_routes.py`, `src/agentic_ai_lab/models/` (`provider.py`,
`mock_provider.py`, `claude_provider.py`, `strict_json.py`, `prompts.py`,
`prompt_comparison.py`, `structured.py`, `stream.py`, `retry.py`), `tests/week04/` (6 test
files, `conftest.py`, `week04_support.py`).

## Open items

| Item | Status | Reason | Next action |
| ---- | ------ | ------ | ----------- |
| Live Claude call (D02) | NOT_RUN | Not part of acceptance; needs explicit consent and a budget for a named model, request and output cap. | Only if separately authorized; record apart from mock evidence. |
| Adapter limits | Documented | The adapter fails closed on thinking, server-tool and citation blocks and on `pause_turn`/`stop_sequence`; it does not parse date-form `retry-after` (treated as not retryable). | Revisit only if a later week needs these features; re-check the mapping on any SDK upgrade. |
| Week 01 to Week 03 demo output | Exit 0 only | Their stdout was not compared byte for byte with the base commit in this run. | Compare on the pull request head if a reviewer asks. |
| Prompt comparison module name | Equivalent name | `compare_prompts` lives in `models/prompt_comparison.py`, not `prompts.py`, to avoid an import cycle with `structured.py`. | Note in the pull request. |
| Demo test file name | Equivalent name | `tests/week04/test_week04_demo.py` instead of `test_demo.py`, because `tests/week01/test_demo.py` exists and test folders are not packages. | Note in the pull request. |
| `/explain` on the default `create_app` | Opt-in | Enabled with `enable_explain=True`, an injected service, or the module-level `app`, so Week 02 callers and the committed OpenAPI file stay unchanged. | Reviewer decision. |

## What this evidence does not establish

- Nothing about any real model: no live call, no real token count, no cost, no latency, no
  quality. Mock usage numbers are labels.
- The adapter tests show that SDK-shaped data is mapped correctly by the pinned SDK version;
  they do not show that the live Claude API is reachable or behaves the same way.
- `validated` shows shape and evidence membership only, not that a sentence is true (P10).
- Bounded retries are not exactly-once delivery; a real timed-out call may have been billed.
- The single read-only tool is not an agent, and `/explain` is not production authentication.
- Learner evidence (recall answers, time spent, completion) is recorded separately; these
  tests and runs do not show that anyone has learned the material.
