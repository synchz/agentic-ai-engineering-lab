# W06: Embeddings and vector retrieval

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

## Out of scope and known limits

- No learned or downloaded embedding model (deferred; NOT_RUN) and no live hosted model.
- No hybrid ranking, reranking, citations, generation or answer evaluation (Week 07 and 08).
- No remote vector database, no second vector store, no ANN recall or latency benchmark.
- The fixed vectors come from a hand-written lexicon by the same author as the queries; they
  illustrate mechanics only. Unlisted queries get a reserved vector and no hit.
- Principals are fixed server configuration, not authentication. Chroma persistence is local
  and single-process, with no transaction across the index and the store.
- The Week 05 access log records visible and hidden chunk counts per principal on the server
  (not in any response); unchanged this week.

## Tests and evidence

- Tests: `tests/week06/test_embeddings.py`, `test_vector_store.py` (both backends, Chroma
  cases skipped with a reason when the extra is absent), `test_retrieval_api.py`,
  `test_retrieval_experiment.py`, `test_week06_demo.py`.
- Recorded locally: default environment 1363 passed and 27 skipped (all Chroma-only) for
  `pytest -q -m 'not live and not slow'`; with the extra 165 of 165 Week 06 tests passed and
  the Chroma demo exited 0, also inside a network namespace with no interface.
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
- A security review of server-side access logging (hidden chunk counts).
