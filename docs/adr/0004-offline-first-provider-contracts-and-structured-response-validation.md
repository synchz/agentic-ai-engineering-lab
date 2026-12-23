# 0004: Offline-first provider contracts and application-owned structured response validation

## Status

Proposed

## Context

Week 04 asks a language model provider to explain verified synthetic ledger facts. Provider
output is untrusted. A call can succeed at the transport level and still return malformed
JSON, an invented evidence ID, a refusal, a truncated reply, an unexpected tool request or a
broken stream, and the provider itself can be rate limited, overloaded or unavailable. A
well-formed reply can also cite a real evidence ID and still say something false.

The lab must stay reproducible, free and offline: no API key, no network after installation
and identical output on every run. It must also keep the Week 01 to Week 03 code, tests,
demos and the Week 02 API contract unchanged.

## Decision

- **Typed async provider protocol.** `models/provider.py` defines `ProviderRequest` (system
  instruction, alternating `user`/`assistant` messages, ordered `text` / `tool_use` /
  `tool_result` blocks, model, `max_tokens` of at most 512, prompt version, declared tools),
  `ProviderResult` (blocks, one of five normalized stop reasons, usage, model), `Usage` with
  `None` for unreported counts and a `mock`/`provider` source, and `ProviderError` with nine
  fixed codes and fixed messages. Only `rate_limited`, `overloaded` and `unavailable` may be
  retryable; `timeout` is not, because the request may already have been processed.
- **Deterministic mock by default.** `MockProvider` plays explicit, hand-written scenario
  steps (result, error or stream) in order, keeps its state per instance, stores only counts
  and raises an explicit error when a scenario runs out. It reads no environment variable and
  imports no SDK.
- **Pinned optional Claude adapter.** `models/claude_provider.py` maps the contract onto the
  official `anthropic` Python SDK, pinned to `anthropic==2.23.0` (Apache-2.0) in
  `pyproject.toml` and `uv.lock`. `ClaudeConfig(api_key, model, timeout_s)` is explicit and
  validated (no guessed model, timeout at most 10 s, secret-safe repr); the SDK client gets
  `max_retries=0`, a fixed base URL, the explicit timeout and no OpenTelemetry spans, and the
  SDK's DEBUG logging (which would include prompt text) is capped at WARNING. SDK stop reasons
  map explicitly (`end_turn` complete after block checks, `refusal`, `max_tokens` and
  `model_context_window_exceeded` incomplete, `tool_use`; anything else unsupported); SDK
  exceptions map by class and status to fixed `ProviderError` codes, raised without an
  exception chain. The SDK is imported only when the adapter is constructed, never by the
  mock path, the demo or the default app. It is tested offline through `httpx2.MockTransport`;
  a live call was not made (NOT_RUN).
- **Instructions separate from evidence.** Versioned prompts `vague-v1` and
  `evidence-only-v1`; evidence is serialized as JSON inside the user message, never in the
  system instruction. The few-shot example uses an ID that is not a valid evidence ID.
- **Strict Pydantic plus independent membership validation.** A reply must be exactly one
  JSON object with no repeated keys, match the strict `Explanation(summary, findings,
  evidence_ids, caveats)` model, and cite only IDs from this request's context, compared
  exactly. `validated` means only that.
- **Stop reason first.** Refusal and incomplete replies abstain before any parsing, and are
  never repaired. Unknown or unsupported stop reasons fail closed as a technical error.
- **One repair, one read-only tool.** A complete reply that fails a check gets at most one
  repair: a fresh request with the same evidence, a fixed reason category and no tool. The
  single tool `lookup_evidence` reads one fact of the same context by exact ID and runs at most
  once; anything else is rejected without dispatch.
- **Finite shared budget.** `RetryPolicy` defaults: 3 attempts per call, backoff
  `min(0.5, 0.1 * 2 ** (n - 1))` seconds, 10-second per-attempt timeout, 30-second deadline,
  5 provider calls per explanation shared by retries, the tool follow-up and the repair. No
  retry after a tool ran. Provider wait hints longer than the policy allows stop the call.
- **Stream terminal boundary.** Previews are labeled partial and never returned. The text is
  validated only after a `complete` stop; a missing terminal is `incomplete`. The iterator is
  closed exactly once, and cancellation propagates.
- **Deterministic facts and typed API outcomes.** Facts come from committed fixtures checked
  against the Week 01 importer. `POST /explain` accepts only a case ID and returns the existing
  success envelope with `validated` or `abstained`, or the existing error envelope with fixed
  `llm_*` codes (502, 503, 504). The route is enabled with `create_app(...,
  enable_explain=True)` or an injected service, and on the module-level `app`; plain
  `create_app(settings)` keeps the exact Week 02 API and OpenAPI document.
- **Teaching limits.** At most 20 evidence facts, 2048 characters per text field, 32 KiB per
  assembled reply, 10 findings and 10 caveats, 512 output tokens.

## Alternatives considered

- **Calling a provider SDK directly in the route**: simplest, but ties the API to one vendor,
  makes tests depend on SDK internals and puts error translation in the HTTP layer. Rejected.
- **Trusting JSON parsing or a provider's native structured output alone**: guarantees at
  most the shape, not that cited IDs exist in this request. Local validation is kept even if
  native structured output is used later.
- **Unbounded retries or an agent-style tool loop**: hides outages, multiplies cost and makes
  behavior hard to predict. Rejected in favour of one repair, one tool and a shared budget.
- **Live-only acceptance**: needs keys, money and network, and is not reproducible. Rejected;
  a live call stays optional and separately authorized.

## Consequences

- Every required check runs offline and gives the same output every time. In exchange, the
  lab has no evidence about real model quality: scripted replies show validator behavior only.
- Validation rejects unsafe output but cannot prove semantics: a reply can cite a known ID and
  still be false (case P10). Semantic verification would be separate work.
- Explicit bounds reduce availability (a fourth transient failure is not retried) in exchange
  for predictable failure and bounded cost.
- Partial previews give quick feedback but cannot be trusted; the final status arrives only
  with the terminal event.
- A provider-neutral contract hides provider-specific features (caching, batches, files,
  native schemas) until they are mapped deliberately.
- The adapter adds one runtime dependency (`anthropic` 2.23.0 and the transitive packages
  `docstring-parser`, `jiter` and `sniffio`) for code the default lab never runs. In exchange,
  the mapping is tested against the real SDK's parsing and exception classes rather than
  against hand-made stand-ins. Offline mapping tests do not show that the live service
  behaves the same way; an SDK upgrade needs the mapping re-checked.
