# 0007: Offline-first hybrid retrieval, bounded reranking and evidence-validated answers

## Status

Proposed (Week 07 is in review; this record is not yet part of a release).

## Context

Week 06 supplies dense retrieval over the Week 05 synthetic policies with illustrative fixed
vectors, an exact in-memory store, a trusted server-side `RequestContext` and fail-closed
access filtering before any candidate is scored
([ADR 0006](0006-offline-first-vector-retrieval-and-access-filtering.md)). Its 15-case
comparison showed what fixed vectors miss: a query whose words are on no vector axis gets
the reserved vector and an empty result, and exact amounts or names have no direction of
their own. Week 07 must add lexical exact-identifier retrieval, rank fusion, bounded
reranking, context packing and structured grounded answers that cite only evidence retrieved
for the trusted principal, or abstain.

The same constraints as earlier weeks apply: no new dependency, no model download, no paid
or network call at runtime, deterministic tests and demo, and no weakening of the Week 05
and Week 06 boundary. Week 04
([ADR 0004](0004-offline-first-provider-contracts-and-structured-response-validation.md))
already provides the provider contract, the scripted mock provider, strict JSON parsing,
stop-reason handling and bounded retries. Week 05
([ADR 0005](0005-manifest-bound-document-ids-and-structural-chunking.md)) provides the
version-bound chunk IDs a citation needs. Week 03
([ADR 0003](0003-deterministic-cpu-only-tokenization-and-illustrative-vectors.md)) provides
the cosine used for MMR redundancy.

## Decision

- **BM25 with the standard library** (`rag/lexical.py`). Tokenizer
  `bm25-nfc-casefold-joined-alnum-v1`: Unicode NFC, `casefold`, runs of letters or digits,
  runs joined by one `-`, `.`, `/` or `,` kept as one token (so `10,000.00` and
  `INV-2026-0042` stay whole), the Week 05 stop words removed, no stemming. Okapi BM25 with
  the Lucene IDF `ln(1 + (N - df + 0.5) / (df + 0.5))`, `k1 = 1.2`, `b = 0.75`, repeated query
  tokens counted once. The index is built per search from the chunks the trusted scope may
  see, so `N`, `df` and `avgdl` never include a denied chunk. Ties: chunk ID ascending.
- **Hybrid retrieval with RRF** (`rag/hybrid.py`). The Week 06 `RetrievalService` and BM25
  run under the same `AccessScope` and the same `visible_chunks` allowlist; the index
  fingerprint must be unchanged across both branches. Every dense hit and every sparse
  candidate is validated (allowlist, uniqueness, authoritative metadata or chunk equality,
  finite score in range, integer overflow rejected, spec identity) before any sort or cut;
  one failure makes the request unavailable. Fusion uses ranks only: after removing repeats
  inside each list, each list adds `1 / (k + rank)`, `k = 60` (bounded 1 to 1000), branch
  depth 10, exact fractions, ties by chunk ID. Native cosine and BM25 scores are kept for
  explanation and never added or compared. `branches="dense"` and `"sparse"` run the
  vector-only and BM25-only configurations through the same validated path.
- **A reranker protocol with a simulated fixture** (`rag/reranking.py`). `FixtureReranker`
  looks scores up by normalized query and chunk content hash
  (`fixtures/rag/reranker_scores.json`, default 0.0) and declares mode `simulated`. It
  reorders only a bounded pool (default 5) of validated candidates; text is resolved only for
  the pool and checked against the content hash; its complete output (each pool member once,
  matching hash, finite score in the declared range) is validated before ordering. Ties keep
  the fused order.
- **MMR** with relevance `1 / input rank`, redundancy `max (1 + cos) / 2` over already
  selected chunks using Week 06 document vectors of the store's spec and the Week 03 cosine,
  `lambda = 0.7` by default, ties to the better input rank. A missing or invalid vector
  raises `MMRVectorError`; no vector is invented. MMR is off by default in the pipeline.
- **Bounded deterministic query variants** (`rag/query_rewriting.py`). The original query is
  always variant 1; at most 3 fixture variants; every digit-bearing or joined token, every
  English month name and every declared phrase must survive as a contiguous token sequence,
  otherwise the variant is rejected. Every variant runs through the same retriever with the
  identical scope object; results are merged by RRF after scoped retrieval.
- **Character-budget context packing** (`rag/context.py`). Validated candidates only, given
  order kept, repeats removed by chunk ID, content hash and overlapping span, budget 900
  characters (labeled characters, not tokens), at most 5 excerpts, clipping only before
  whitespace when at least 60 characters remain, every excerpt keeping its chunk ID, source,
  locator, tenant, document, version and content hash.
- **Week 04 mock generation and strict validation** (`rag/answer.py`). Prompt
  `grounded-evidence-only-v1` (fixed system instruction, evidence as JSON data), schema
  `grounded-answer-v1` (`abstained`, `answer`, `citations` with `chunk_id` and `quote`).
  The default provider is the Week 04 `MockProvider` with scripted replies chosen by server
  principal and normalized query. Order of checks: stop reason, strict JSON and schema,
  citation membership in this call's evidence pack, exact normalized quote in the excerpt and
  the canonical chunk, every digit-bearing answer token inside a cited quote, then a
  freshness recheck of the snapshot and every cited chunk. Failures of the content checks
  abstain with a reason code; a stale source raises `StaleEvidenceError`; provider failures
  keep the Week 04 codes. Empty evidence abstains without a provider call.
- **API.** `POST /answer` is a separate router, registered only with
  `create_app(..., enable_answer=True)` or an injected service. The body holds only `query`
  and `top_k` (1 to 5). The principal is the server's `retrieve_principal`. Error mapping:
  422 `validation_error`; 403 `retrieval_scope_denied`; one generic 503
  `retrieval_unavailable` for unavailable or inconsistent retrieval, reranking, packing and
  stale evidence; the Week 04 `failure_to_api_error` codes for provider failures; a 200
  abstention with a reason code for invalid model output.
- **No answer, context or prompt cache, and no live provider.**

## Alternatives considered

- **Adding raw scores** (for example cosine plus BM25, or a weighted sum). Rejected: the
  units differ (a cosine is in [-1, 1], a BM25 sum is unbounded and corpus dependent), so any
  weight would be an uncalibrated guess and would change with the corpus. RRF needs no
  calibration.
- **A third-party BM25 package or search engine.** Rejected: a new dependency for about a
  hundred lines of transparent code, and a global index would let hidden documents shape the
  statistics unless filtered with care.
- **A hosted or downloaded cross-encoder.** Rejected for this week: model download, license
  and revision pinning, CPU or GPU variance and network use. A later adapter needs a
  separately approved, pinned, licensed local model with offline evidence.
- **Unrestricted query expansion or LLM rewriting.** Rejected: drift can drop identifiers or
  dates, and a live call breaks the offline rule. Fixture variants with explicit constraint
  checks keep the idea testable.
- **Retrieving without the scope and filtering the final answer.** Rejected: denied text
  would be scored, packed or seen by the model, and denied documents would influence BM25
  statistics and fused ranks.
- **Accepting model citations without validation.** Rejected: a model can cite an invented
  ID, a real chunk it was not given, another tenant's chunk or a real chunk with a wrong
  claim.
- **A tenant-shared answer or context cache.** Rejected: a cached answer can outlive a
  permission change, a new document version or a block, and a shared cache can leak one
  tenant's evidence to another. Provider-side prompt-prefix caching of the fixed system
  instruction would be safe to discuss later; tenant evidence must never cross a cache
  boundary.

## Trade-offs

- The small BM25 is transparent and scope-local but has no stemming, synonyms or spelling
  tolerance; `8000` does not match `8,000.00`, and common words still create false matches
  (in the comparison, `limit` matched the branch cash policy for teller-a).
- RRF avoids score calibration but discards score magnitude: a near tie and a large gap in
  one branch contribute the same rank difference.
- The simulated reranker verifies wiring, pool bounds and failure handling, not model
  quality or latency. It can only reorder its pool.
- MMR can trade the top relevance for diversity; with the fixed vectors many chunks of one
  policy share a direction, so redundancy is coarse.
- Fixture rewrites do not model open-ended rewriting; the constraint check is conservative
  and rejects a subquery that drops a global constraint.
- Character budgets only approximate prompt size.
- Citation, quote, digit and freshness checks prove provenance, not semantic entailment: a
  wrong claim without digits that cites a real retrieved chunk with an exact quote passes
  (a test records this limit).
- The freshness recheck fails closed on any index change after retrieval, even an unrelated
  one, which costs availability for safety.
- No cache avoids permission and version leakage but forgoes cache speedups.

## Consequences

- Recorded settings: tokenizer `bm25-nfc-casefold-joined-alnum-v1`, `k1 = 1.2`, `b = 0.75`;
  RRF `k = 60`, branch depth 10, top 3 in the comparison; rerank pool 5, mode `simulated`;
  MMR `lambda = 0.7`, reciprocal-rank relevance, mapped max cosine redundancy; context budget
  900 characters, at most 5 excerpts, minimum clip 60 characters; prompt
  `grounded-evidence-only-v1`, schema `grounded-answer-v1`.
- On the 20 committed cases, every configuration returned zero forbidden results; hybrid and
  simulated-rerank retrieval found an expected source in 14 of 14 cases against 9 of 14 for
  vector only, but returned something for 5 of 6 expected-empty cases (vector only: 2 of 6).
  The full table is in [reports/week07/results.md](../../reports/week07/results.md). These are
  observations on a tiny synthetic set with illustrative vectors, a simulated reranker and
  scripted answers, not quality or performance results.
- A real cross-encoder or live provider can be added later behind the existing protocols;
  it must keep the same validation, pool and citation contracts and needs its own evidence.
- Week 08 evaluation can reuse `hybrid_experiment.py`, its explicit denominators and its
  reproducible digest.
