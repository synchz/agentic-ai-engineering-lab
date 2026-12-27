# 0006: Offline-first vector retrieval, versioned embeddings and application-owned access filtering

## Status

Proposed

## Context

Week 05 made the synthetic policy index authoritative: manifest-bound document identity,
version-bound chunk IDs, exact lineage, `active` or `blocked` status, and an `AccessScope`
(tenants and access labels) applied by `visible_chunks` before any text is returned
([ADR 0005](0005-manifest-bound-document-ids-and-structural-chunking.md)). Week 06 adds
dense retrieval over those chunks. Three concerns are distinct and must not be confused:

- **Embedding-space compatibility.** Vectors from different models, revisions or encoder
  settings cannot be compared, even when their dimensions match.
- **Index staleness.** A vector store is a copy. After an update, relabel, block or delete in
  the authoritative index, the copy is wrong until it is synchronized.
- **Authorization.** Which chunks a caller may see is decided by the application, from a
  trusted scope, and must hold before any candidate is scored or any text is touched.

The lab must also stay small and deterministic: free CI with no model download, no GPU and
no network at runtime, during an exam week. Week 03
([ADR 0003](0003-deterministic-cpu-only-tokenization-and-illustrative-vectors.md)) already
established hand-authored illustrative vectors and a stable cosine function.

## Decision

- **Reuse the Week 03 cosine** (`models/similarity.py::cosine_similarity`) for every exact
  score. No second math implementation.
- **An explicit, immutable `EmbeddingSpec`**: model `fixed-policy-vectors`, revision `v1`,
  dimension 11, metric `cosine`, normalization `none`, separate document and query encoder
  IDs and a named query normalization. Its SHA-256 identity
  (`fixed-policy-vectors@v1#91af5043c1ab0691`) is stored with every vector and in the store
  marker. Any difference, including only the revision, raises `IncompatibleEmbeddingError`;
  vectors are never mixed or silently re-embedded on read.
- **Fixed vectors by default.** `FixedVectorEmbedder` looks document vectors up by chunk text
  SHA-256 and query vectors by normalized query text in a committed fixture; an unknown
  document text is a typed error, and an unlisted query gets a reserved vector orthogonal to
  every document vector (fixture behavior only). The vectors are authored openly by
  `labs/week06/build_fixed_vectors.py` and labeled illustrative. A downloadable local model
  adapter is **deferred**: it did not run, and no stub pretends to call one.
- **Two stores, one contract.** `InMemoryVectorStore` (exact kNN) is the default and the
  reference. `ChromaVectorStore` is a real local persistent adapter in the optional extra
  `chroma` (`chromadb==1.5.9`, Apache-2.0), imported only when opened, created with
  `embedding_function=None`, HNSW space `cosine`, `anonymized_telemetry=False`, a local path
  and supplied vectors only. Both store scalar metadata (chunk ID, spec identity, tenant,
  document, version, access label, strategy, hashes, source ID and locator, offsets) and
  never chunk text, titles or headings.
- **Filter before candidates exist, then check again.** The service derives the caller's
  allowlist from `visible_chunks(index, scope)`, and the store applies the allowlist and the
  scope inside the backend: the exact store skips other rows before scoring; Chroma receives
  `ids=<allowlist>` and a `where` conjunction on tenant, access label and spec identity, and
  only `metadatas` and `distances` are requested. Every returned candidate must then be in
  the allowlist, unique, equal to the synchronized metadata and within 1e-5 of the exact
  cosine; any failure makes the whole request unavailable before a hit or text exists.
  There is no unscoped query method and no "fetch everything, filter the response" path.
- **Freshness and complete sync.** `sync_vector_store` clears the ready marker, embeds and
  validates every active current chunk first, deletes rows that should not exist, upserts,
  reads the store back and compares, and only then writes a marker with the Week 05 snapshot
  fingerprint and the spec identity. Each query checks that the current fingerprint and the
  marker still match; otherwise retrieval is unavailable (503), which is distinct from a
  successful `no_evidence`. A reopened Chroma collection is accepted only after `verify()`
  compares every row with the current index.
- **Bounded, explicit results.** Ranking by cosine descending, then chunk ID ascending; an
  inclusive threshold of 0.25 (a fixed teaching value, not calibrated); `top_k` 1 to 10,
  default 3; no padding and no retry with a lower threshold. A result carries chunk ID,
  source ID, source locator, score and safe metadata, or `status: no_evidence` with no hits.
- **A separate lexical comparison** on 15 labeled cases with the Week 05 `keyword_context`
  baseline, reported with explicit denominators and on its own score scale.
- **A server-owned principal.** `POST /retrieve` accepts only `query` and `top_k`. The app is
  built with one principal ID, mapped to an `AccessScope` by the read-only
  `SIMULATED_PRINCIPALS` directory into a `RequestContext`. Body fields, headers and query
  parameters cannot change it; an unknown or missing principal is a 403. The route is
  opt-in (`create_app(..., enable_retrieve=True)`), so earlier factory calls and the Week 02
  OpenAPI document are unchanged. The identity mechanism is a local simulation.

## Alternatives considered

- **Chroma or a model runtime as a required dependency.** More realistic, but adds 56
  packages (Chroma) or model weights and hardware variance (a model) to every CI run. Kept
  Chroma as an opt-in extra with its own recorded local evidence, and deferred the model.
- **Live hosted embeddings only.** Real semantics, but needs a key, money and the network,
  and results drift with the provider. Rejected for the default path; NOT_RUN.
- **A remote vector database.** Out of scope for a local lab and adds credentials and
  network. Rejected.
- **Unfiltered vector search, then filter the final response.** Simple, but forbidden rows
  are scored, can crowd permitted hits out of top-k, and can leak through counts, logs or
  errors. Rejected.
- **Text or permission truth stored only in the vector database.** Convenient for
  stand-alone search, but the copy goes stale and becomes a second source of truth for
  identity and access. Rejected: the store holds metadata projections only, and the Week 05
  index stays authoritative.
- **Reusing vectors across model revisions** because the dimension matches. Rejected: the
  numbers mean different things; the spec identity forces a rebuild.
- **Unbounded retrieval** (no `top_k` limit, no threshold, or lowering the threshold until
  something matches). Rejected: it hides "no evidence" and returns weak, misleading hits.

Trade-offs accepted: fixture reproducibility over realism (no semantic quality can be shown);
exact search for correctness over scalable ANN (Chroma's HNSW is explained, not benchmarked);
the extra keeps default CI light but requires separate local evidence; a stale index is
unavailable until rebuilt (safety over availability); authorization is checked twice (store
filter and service check), which costs some code for defense in depth; the API returns
metadata only, so Week 07 must resolve text through the authorized `retrieve_context` seam.

## Consequences

- Retrieval answers only from a synchronized projection of the current authoritative index;
  every lifecycle change in Week 05 forces an explicit sync before retrieval resumes.
- Changing the lexicon, the chunker, the tokenizer or the query normalization requires a new
  spec revision and a full rebuild; old stores refuse the new spec.
- The fixed vectors make the comparison reproducible (digest recorded in the Week 06
  results) but say nothing about real model behavior; a real model adapter must add its own
  pinned spec and evidence.
- The Chroma adapter is local and single-process; there is no transaction across the index
  and the store, and HNSW recall on larger corpora is not established.
- `RequestContext` is a simulation in server configuration; production authentication and
  per-request identity remain future work.
