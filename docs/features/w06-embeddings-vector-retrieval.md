# W06: Embeddings and vector retrieval

Status: **Released** as [week-06](https://github.com/synchz/agentic-ai-engineering-lab/releases/tag/week-06) (pull request #10, merge commit `44b8453`).

## Summary

Dense retrieval over the Week 05 synthetic policies with an explicit embedding spec,
illustrative fixed vectors, an exact in-memory store and an optional local Chroma store, all
filtered by a trusted server-side scope before any candidate is scored, behind a local
opt-in `POST /retrieve`.

## Requirement

Retrieve ranked, source-referenced chunks of the Week 05 synthetic policies for a query,
using dense vectors, while the application (not the embedding provider, the vector store or
a model) decides what a caller may retrieve. Default mode must be deterministic, offline and
free of new dependencies; a real local persistent vector store (Chroma) must be available as
an optional extra with its own evidence. There is no generation in this week.

## Use cases

- A trusted server, configured for one simulated principal, answers `POST /retrieve` with
  the top permitted chunk and source IDs, cosine scores and metadata, or `no_evidence`.
- Trusted indexing code synchronizes the vector store after a Week 05 update, relabel,
  block or delete, and retrieval refuses to answer from a stale store until then.
- A learner compares the Week 05 keyword baseline and fixed-vector dense retrieval on the
  same 15 labeled cases and sees where each one fails.
- A learner persists the projection in a local Chroma collection, reopens it with a new
  client, retrieves the expected ID, deletes a document and confirms it is gone after reopen.

## Acceptance criteria

- The same input and spec always give the same vector; incompatible specs (including an
  equal dimension with another revision), zero, non-finite, bool, non-numeric and
  wrong-dimension vectors, malformed fixtures and unknown document texts fail explicitly.
- Both stores implement the same upsert, delete and scoped query contract; repeat upsert does
  not duplicate; metadata changes update rows under the same ID; old, blocked and deleted
  rows are removed by sync; a failed sync leaves the store not ready.
- With the extra installed, real Chroma tests show persistence across a fresh client, the
  expected ID and cosine direction, tenant and access predicates with identical text across
  tenants, no stored or returned text, delete then reopen, and refusal of a mismatched spec.
- Ranking is deterministic (cosine descending, chunk ID ascending), `top_k` 1 to 10 and the
  inclusive 0.25 threshold are enforced, and no-evidence is an explicit empty result.
- The trusted scope and the current allowlist reach the store before candidates exist; a
  contract-breaking backend result fails closed before any text is resolved; forbidden IDs,
  counts, text and metadata never appear in responses, errors or logs.
- Every candidate score is a finite cosine in [-1, 1] (within a 1e-5 tolerance), checked by
  the shared candidate contract and again by the service; a malformed or inconsistent Chroma
  result is rejected as a whole, before the threshold, with a typed error.
- Request fields, headers and query parameters cannot change the scope; unknown or missing
  principals get 403; malformed requests get 422; stale or broken indexes get 503.
- Exactly 15 labeled cases run with both methods, with explicit denominators, zero forbidden
  results and a repeatable digest.
- Weeks 01 to 05 tests, demos, routes and the Week 02 OpenAPI document are unchanged.

## What was implemented

- `src/agentic_ai_lab/rag/embeddings.py`: `EmbeddingSpec`, `Embedder` protocol,
  `FixedVectorEmbedder`, vector and query validation, typed errors.
- `src/agentic_ai_lab/rag/vector_store.py`: `RecordMetadata`, `VectorRecord`,
  `VectorCandidate`, `StoreMarker`, `InMemoryVectorStore` and the lazy `ChromaVectorStore`.
- `src/agentic_ai_lab/rag/retrieval.py`: `sync_vector_store`, `RetrievalService` (`sync`,
  `verify`, `retrieve`, `retrieve_context`), `SearchHit`, `RetrievalResult`,
  `lexical_search` and fixture wiring.
- `src/agentic_ai_lab/rag/identity.py`: `RequestContext`, `SIMULATED_PRINCIPALS`,
  `resolve_request_context` (a local simulation, not authentication).
- `src/agentic_ai_lab/rag/retrieval_experiment.py`: case loading and validation and the
  lexical versus dense comparison.
- `src/agentic_ai_lab/api/rag_routes.py` and `api/main.py`: opt-in `POST /retrieve` with
  `enable_retrieve`, `retrieval_service`, `retrieve_principal` and `principal_directory`.
- Fixtures `fixtures/rag/fixed_vectors.json` (built by `labs/week06/build_fixed_vectors.py`)
  and `fixtures/rag/retrieval_dev.jsonl`; the optional extra `chroma = ["chromadb==1.5.9"]`.
- `labs/week06/demo.py` (`--store chroma` optional), the beginner guide, ADR 0006 and the
  Week 06 results.
- Review fixes for pull request #10:
  - B01: `rag/access.py` `visible_chunks` logs only the principal and its visible count;
    hidden-chunk statistics are no longer logged. Filtering and results are unchanged.
  - B02: `is_valid_similarity` and a `VectorCandidate` validator enforce finite cosines in
    [-1, 1]; `RetrievalService` re-checks every candidate's type and score.
  - B03: `ChromaVectorStore.query` validates the complete result before the threshold and
    raises `BackendResultError` with no partial result.
  - N01: `ChromaVectorStore.records` and `projection_problems` reject malformed stored rows
    and invalid vectors with typed errors.
  - N02: `check_min_score` is shared by the stores and the service constructor.
  - B04, N03, N04: status docs show In review; the guide's dense-embedding definition and
    the offline evidence wording were corrected.
- Second-round review fixes for pull request #10 (on top of `3bf6c95`):
  - B03-R2: `VectorStore.query` takes an optional `validate` callable that both stores call
    once with the complete scoped result, before `min_score` and `top_k`. The service passes
    its full authoritative check (Week 05 projection metadata, scope, uniqueness and the exact
    Week 03 cosine), so an inconsistent candidate below the threshold makes retrieval
    unavailable (generic 503) instead of being filtered out. A store that skips the check
    also fails closed. Backend predicates and the 0.25 threshold are unchanged.
  - N06: an integer too large for a float becomes the existing typed error in
    `is_valid_similarity`, `check_min_score` and the Chroma distance conversion, instead of
    an `OverflowError`.

## Out of scope and known limits

- No learned or downloaded embedding model (deferred; NOT_RUN) and no live hosted model.
- No hybrid ranking, reranking, citations, generation or answer evaluation (Week 07 and 08).
- No remote vector database, no second vector store, no ANN recall or latency benchmark.
- The fixed vectors come from a hand-written lexicon by the same author as the queries; they
  illustrate mechanics only. Unlisted queries get a reserved vector and no hit.
- Principals are fixed server configuration, not authentication. Chroma persistence is local
  and single-process, with no transaction across the index and the store.
- The namespace run shows that the Chroma tests and demo succeed with no usable network; it
  does not prove that native code never attempted a connection (no system call tracer was
  available to measure that).

## Tests and evidence

- Tests: `tests/week06/test_embeddings.py`, `test_vector_store.py` (both backends, Chroma
  cases skipped with a reason when the extra is absent), `test_retrieval_api.py`,
  `test_retrieval_logging.py`, `test_retrieval_experiment.py`, `test_week06_demo.py`.
- Recorded locally after the second-round review fixes: default environment 1420 passed and
  93 skipped (all Chroma-only, one reason) for `pytest -q -m 'not live and not slow'`; with
  the extra 288 of 288 Week 06 tests and 1513 tests in total passed, and the default and
  Chroma demos exited 0 with the same output digests as before the fixes. In the first-round
  run, inside a network namespace with only a down loopback interface, 263 Week 06 tests
  passed and the Chroma demo output was byte-identical. The namespace runs were repeated on
  the reviewed head `26c727b` (2026-12-27 23:57 IST): 288 Week 06 tests passed, and the
  Chroma demo exited 0 with output identical to the normal run. A fresh-clone run at tag
  `week-06` (merge commit `44b8453`) repeated both with the same results (288 passed; demo
  exit 0, identical output). These runs show that the tests and the demo succeed without a
  network; native connection attempts were not traced.
- Of the 83 tests added to `test_retrieval_api.py` and `test_vector_store.py` by the review
  fixes, 45 failed against the earlier `vector_store.py` and `retrieval.py`; the 15 logging
  tests all failed against the earlier `access.py`. All pass with the fixes.
- The 25 tests added to `test_vector_store.py` by the second-round fixes (T03-R2 and N06) all
  failed against the `3bf6c95` versions of `vector_store.py` and `retrieval.py`, the 14
  below-threshold inconsistency cases with "DID NOT RAISE", and all pass with the fixes.
- 15-case comparison: lexical source hit@3 11/11, correct abstention 0/4; dense hit@3 9/11,
  correct abstention 2/4; forbidden results 0 for both in 15 cases.
- Evidence and labels: [reports/week06/results.md](../../reports/week06/results.md).
  Design: [ADR 0006](../adr/0006-offline-first-vector-retrieval-and-access-filtering.md).
  Guide: [labs/week06/README.md](../../labs/week06/README.md).

## Follow-ups

- Week 07: hybrid retrieval, reranking and grounded answers on top of `retrieve_context`.
- Week 08: a proper evaluation set with holdout cases and independent labels.
- A pinned local embedding model adapter with its own spec revision and evidence, if the
  budget allows.
- A system call trace of the Chroma runs, if a tracer is available, to measure native
  connection attempts directly.
