# Week 06: Embeddings and vector retrieval

## The task

Week 05 turned the policies of two fictional banks, Example Bank A (`tenant-a`) and Example
Bank B (`tenant-b`), into **chunks**: small pieces of text with stable IDs, a version and an
access label. This week finds the chunks that are relevant to a question, which is called
**retrieval**. It uses **dense retrieval**: every chunk and every question becomes a list of
numbers (a **vector**), and chunks whose vectors point in a similar direction to the
question's vector rank first.

The important part is not the ranking. It is the **boundary**: who may see which chunk. The
application, not the vector database and not a language model, decides which chunks a
caller may retrieve, and it decides that **before** any candidate is scored. A forbidden
chunk is never scored, never returned, never logged and never counted in an error.

What this week builds:

1. **An embedding contract.** An `EmbeddingSpec` says exactly which space a vector lives in
   (model, revision, dimension, metric, normalization, encoders). Vectors from two specs are
   never compared.
2. **Fixed vectors.** Instead of a downloaded model, a committed fixture
   (`fixtures/rag/fixed_vectors.json`) holds hand-authored vectors. They are labeled
   **illustrative**: they show how retrieval behaves, not how good a real model would be.
3. **Two vector stores** with the same contract: an exact in-memory store (the default) and
   an optional local Chroma store that persists to disk.
4. **A retrieval service and `POST /retrieve`.** The caller sends a query; the server decides
   the caller's scope. The answer is a ranked list of chunk and source IDs with scores and
   metadata, or an explicit `no_evidence`. There is no generated answer this week.
5. **A 15-case comparison** of the Week 05 keyword lookup and dense retrieval on the same
   corpus, scopes and `top_k`.

Ground rules for this week:

- **Offline and free.** No API key, no model download, and nothing needs the network after the one-time install.
- **Synthetic data only.** Every bank, policy and principal is invented for this lab.
- **Simulated identity.** The "principals" are a local simulation, not real authentication.

This guide is for complete beginners. Every term is explained at first use and collected in
[Key words](#key-words).

## Contents

1. [Quick start](#quick-start)
2. [Key words](#key-words)
3. [What you will learn](#what-you-will-learn)
4. [Prerequisites](#prerequisites)
5. [Copy-paste setup](#copy-paste-setup)
6. [Architecture walkthrough](#architecture-walkthrough)
7. [File-by-file walkthrough](#file-by-file-walkthrough)
8. [Expected output](#expected-output)
9. [Common errors and fixes](#common-errors-and-fixes)
10. [What to try next](#what-to-try-next)
11. [Limitations](#limitations)
12. [Recorded results and design notes](#recorded-results-and-design-notes)

## Quick start

```bash
git clone https://github.com/synchz/agentic-ai-engineering-lab.git
cd agentic-ai-engineering-lab
git fetch --tags
# Checks out the week-06 tag once it exists; until then (Week 06 is in review),
# it checks out the pull request branch feat/w06-embeddings-vector-retrieval.
git checkout week-06 2>/dev/null || git checkout feat/w06-embeddings-vector-retrieval
uv python install 3.12
uv sync --locked
uv run --locked python -m labs.week06.demo
uv run --locked pytest -q tests/week06
```

**Status: In review.** Week 06 is in review in pull request #10 and is not released yet. The
`week-06` tag is created only after the pull request is approved and merged. To see whether
it exists in your clone, run `git fetch --tags` and then `git tag --list week-06`: if that
prints `week-06`, use `git checkout week-06`; if it prints nothing, use
`git checkout feat/w06-embeddings-vector-retrieval` (or the exact reviewed commit named in the
pull request). `git checkout week-06` checks out the tag, the snapshot of the code as it was
when Week 06 was finished. Git prints a "detached HEAD" note; that is expected when you only
read and run the code.

## Key words

- **Chunk**: one retrievable piece of a policy, made in Week 05. It has an ID such as
  `tenant-a/policy-01/v1/structural-400/0002`, a version, an access label and a **source
  locator** such as `synthetic://tenant-a/policy-01/v1#section-3`.
- **Vector**: an ordered list of numbers, like `(2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)`. A vector is
  not text and not a fact; it is a position in a space that only means something together
  with the rules (the model) that produced it.
- **Dimension**: how many numbers a vector has. This lab uses 11.
- **Embedding**: a vector made from a text. A **dense** embedding is a fixed-length list
  with a value stored for every coordinate of a model-specific space, and the coordinates
  are not tied to individual words. Some of those values may be zero: the fixture vectors in
  this lab contain many zeros (see the example above) and are still dense vectors. The
  contrast is a **sparse** representation, which stores only the non-zero entries of a very
  long vector in which each position stands for one word or term ID. A real embedding model
  learns its coordinates from data; this lab's fixture vectors are written by hand.
- **Embedding spec**: everything that defines the space: model ID, revision, dimension,
  metric, normalization, and the encoder used for queries and for documents. A new revision
  means a new space, so every stored vector must be re-embedded (**re-indexed**).
- **Cosine similarity**: how closely two vectors point the same way, from -1 to 1. It is
  the dot product divided by both lengths, so a longer vector in the same direction scores
  the same. Higher means "closer direction", nothing more: it is not a probability and it
  does not say a chunk is true or relevant.
- **Normalization**: rescaling a vector to length 1. Cosine already divides by the lengths,
  so this lab stores vectors as written (`normalization: none`).
- **Top-k**: return at most k results (here 1 to 10, default 3).
- **Threshold**: a minimum score (here an inclusive cosine of 0.25). Below it, nothing is
  returned, even if that leaves the list empty. The value is a fixed teaching choice, not
  calibrated on data.
- **No evidence**: a successful answer with an empty list. It is better than a weak guess.
- **Nearest-neighbor search**: finding the stored vectors closest to a query vector.
  **Exact** search (kNN) compares the query with every candidate. **Approximate** search
  (ANN) skips most comparisons to be fast and may miss the true closest vector.
- **HNSW** (Hierarchical Navigable Small World): a popular ANN index. Picture a road map with
  motorways on top and local streets below: a search starts on the sparse top layer, moves
  towards the query, then drops to denser layers. Chroma uses HNSW. This lab explains it but
  does not benchmark it.
- **Vector store** (vector database): software that keeps vectors with IDs and **metadata**
  (facts such as tenant, version and access label) and answers nearest-neighbor queries.
  Here it is a **derived index**: a copy built from Week 05, never the source of truth.
- **Persistence**: data written to disk that survives closing and reopening the program.
- **Access scope**: the tenants and access labels a caller may read, set by trusted server
  code. **Principal**: the caller the scope belongs to.
- **Stale index**: a vector store that no longer matches the authoritative documents, for
  example after an update or a delete that has not been synchronized yet.
- **Lexical retrieval**: matching words. The Week 05 `keyword_context` counts distinct shared
  words; its scores are whole numbers on a different scale from cosine.

## What you will learn

1. **Day 1, embeddings.** What a vector, a dimension and cosine similarity are; why equal
   dimensions do not make two models compatible; why the same text and spec must always
   give the same vector; why query and document encoders are separate methods.
2. **Day 2, vector stores.** What a store keeps (vectors, IDs, metadata, never text here);
   exact versus approximate search and the HNSW picture; persistence, reopen and delete with
   a real local Chroma collection.
3. **Day 3, ranking.** Top-k, ties, an inclusive threshold, explicit no evidence, and why a
   word-overlap method and a vector method fail on different queries. A high score is not
   an answer.
4. **Day 4, authorization and failures.** Filtering by tenant, access label, version and
   status before candidates exist; why "fetch everything, filter the reply" is unsafe;
   stale, deleted, blocked and interrupted states that must fail closed.
5. **Day 6, integration.** One offline demo that shows all of the above, and the evidence
   behind it.

Day 5 (a timed practice exam) and Day 7 (rest) have no coding in this lab.

## Prerequisites

- **git** (<https://git-scm.com/downloads>) and **uv**
  (<https://docs.astral.sh/uv/getting-started/installation/>). Check them with
  `git --version` and `uv --version`.
- **Python 3.12**: `uv python install 3.12` installs it; `uv run --locked python --version`
  should print `Python 3.12.x`.
- **The repository root**: every command runs from the folder that contains
  `pyproject.toml`. Check with `pwd` (macOS, Linux) or `cd` (Windows) and `ls pyproject.toml`.
- Helpful background: the Week 03 guide for cosine similarity and illustrative vectors
  ([week-03](https://github.com/synchz/agentic-ai-engineering-lab/tree/week-03/labs/week03))
  and the Week 05 guide for chunks, lineage and access filtering
  ([week-05](https://github.com/synchz/agentic-ai-engineering-lab/tree/week-05/labs/week05)).

Not needed: an API account or key, Docker, model weights, a GPU or a server.

**Default versus optional Chroma.** `uv sync --locked` installs only the default packages
(no new package this week). The local Chroma store is an optional extra named `chroma`
(`chromadb==1.5.9`, Apache-2.0) with about 56 extra packages. Installing either needs the
internet once; running the demo and tests never does.

## Copy-paste setup

Run these from a terminal, one at a time.

```bash
# 1. Get the code
git clone https://github.com/synchz/agentic-ai-engineering-lab.git
cd agentic-ai-engineering-lab

# 2. Check out Week 06: the week-06 tag once it exists (git tag --list week-06 prints it);
#    until then, the pull request branch feat/w06-embeddings-vector-retrieval
git fetch --tags
git checkout week-06 2>/dev/null || git checkout feat/w06-embeddings-vector-retrieval

# 3. Install Python and the exact versions from uv.lock (needs internet once)
uv python install 3.12
uv sync --locked

# 4. Run the demo (offline, exact in-memory store)
uv run --locked python -m labs.week06.demo

# 5. Run the Week 06 tests (offline; the Chroma-only tests are skipped with a reason)
uv run --locked pytest -q tests/week06
```

Optional: the local Chroma store. The vectors are supplied from the fixture, so Chroma never
downloads an embedding model.

```bash
# Install the optional extra (needs internet once)
uv sync --locked --extra chroma

# The store tests, now including the real Chroma persistence tests
uv run --locked --extra chroma pytest -q tests/week06/test_vector_store.py

# The demo with an extra section on a temporary local Chroma collection
uv run --locked --extra chroma python -m labs.week06.demo --store chroma

# Go back to the default environment (removes the extra packages)
uv sync --locked
```

To check that the runs need no network after installing, add `--offline --no-sync`, for
example `uv run --locked --offline --no-sync python -m labs.week06.demo`. That stops uv from
downloading anything. It shows that the run succeeds offline; it does not by itself show
that no library tried to open a connection. The Week 06 tests also block Python-level
connections, and the results report records a run inside a network namespace with no usable
interface and explains what that does and does not prove.

### One request, in process

The demo calls the API with an in-process test client (no server, no port, no `curl`). The
server is built with one trusted principal, `teller-a` (tenant-a, internal label only). The
request body may contain only `query` and `top_k`:

```json
{"query": "card dispute window calendar days", "top_k": 2}
```

The real response (captured from the demo) is in [Expected output](#expected-output). A body
with `tenant_id`, `principal_id`, `access_labels`, `min_score` or any other field is
rejected with 422; headers and query parameters are ignored. You cannot choose your tenant.

## Architecture walkthrough

Two paths share one authoritative index. The **trusted indexing** path may read every
document; the **retrieval** path only ever sees the caller's own allowed chunk IDs.

```text
TRUSTED INDEXING (index-wide, server code only)
  fixtures/synthetic/policies/manifest.json
     |  Week 05: load_manifest + DocumentIndex.reconcile (hash-checked, structural-400 chunks)
     v
  DocumentIndex  <-- the authority: IDs, versions, status (active/blocked), access labels
     |  sync_vector_store: clear marker -> embed every active current chunk (fixture lookup,
     |  validated) -> delete rows that should not exist -> upsert -> read back and compare
     |  -> write ready marker (spec identity + snapshot fingerprint)
     v
  vector store (exact in-memory, or local Chroma): vector + scalar metadata, never text

PRINCIPAL-SCOPED RETRIEVAL (one request)
  POST /retrieve {"query", "top_k"}
     |  server-owned principal -> RequestContext -> AccessScope (tenants, labels)
     v
  freshness check: snapshot fingerprint == ready marker? spec identity matches?
     |  no -> 503 retrieval_unavailable (stale is not "no evidence")
     v
  visible_chunks(index, scope): current, active, permitted chunk IDs (the allowlist)
     |  empty -> 200 no_evidence, the store is not searched
     v
  store.query(query vector, scope, allowlist, top_k, min_score)
     |  in-memory: skip every row outside allowlist/scope BEFORE scoring
     |  Chroma: ids=allowlist + where tenant/label/spec, include metadatas and distances only
     v
  candidate check: in allowlist? unique? metadata equals the projection? score equals the
     |  exact cosine? any failure -> 503, nothing partial, text resolver never called
     v
  rank: cosine descending, chunk ID ascending; keep score >= 0.25; first top_k
     v
  200 {"status": "ok", "hits": [chunk_id, source_id, source_locator, score, metadata]}
      or {"status": "no_evidence", "hits": []}
```

**Lifecycle.** When trusted code updates a version, relabels, blocks or deletes a document
in the Week 05 index, the snapshot fingerprint changes at once, so retrieval answers 503 until
an explicit `sync()` succeeds. The sync removes old-version, blocked and deleted rows and
rewrites changed metadata under the same chunk ID. A failed sync leaves no ready marker, so a
half-written store is never served. A reopened Chroma collection is not trusted on its saved
marker alone: `verify()` compares every row with the current index.

**A cosine by hand** (illustrative arithmetic, not a runtime measurement). Query vector
`q = (2, 0, ..., 0)`; the tenant-a dispute purpose chunk `d = (4, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0)`.

```text
q . d = 2*4 + 0*1 = 8
|q|   = sqrt(2*2) = 2
|d|   = sqrt(4*4 + 1*1) = sqrt(17) = 4.1231...
cos   = 8 / (2 * 4.1231) = 0.970143
```

The demo prints this same check against the Week 03 `cosine_similarity` function.

## File-by-file walkthrough

### Reused: Week 03 cosine, Week 05 documents, ingestion and access

- `src/agentic_ai_lab/models/similarity.py::cosine_similarity` is used for every exact score.
  It rejects bools, non-numbers, NaN, infinity, zero vectors and mismatched dimensions, and
  scales by the largest value first so very large or small numbers do not overflow.
- `src/agentic_ai_lab/rag/documents.py` provides `Chunk`, `SourceLocator` and the ID rules.
- `src/agentic_ai_lab/rag/ingestion.py::DocumentIndex` is the authority. Its
  `snapshot().fingerprint()` changes whenever a version, status, label or chunk changes.
- `src/agentic_ai_lab/rag/access.py::visible_chunks` decides what a scope may see: active,
  current version, permitted tenant and permitted label. `keyword_context` is the lexical
  baseline.

### `src/agentic_ai_lab/rag/embeddings.py`: the space and the fixed embedder

Input: chunk text or query text. Output: an `Embedding` (spec identity, kind, vector). Design
choice: vectors are looked up, never invented.

```python
def embed_document(self, text: str) -> Embedding:
    """The fixture vector for this exact text. Raises `UnknownDocumentError`."""
    if not isinstance(text, str) or not text:
        raise UnknownDocumentError("document text must be a non-empty string")
    digest = text_digest(text)
    vector = self._documents.get(digest)
    if vector is None:
        # Only a digest prefix is named, never the text.
        raise UnknownDocumentError(
            f"no fixture vector for document text {digest[:19]}...; add it to the fixture"
            " and re-sync instead of inventing one"
        )
    return Embedding(self.spec.identity, "document", vector)
```

`check_compatible(expected, actual)` raises `IncompatibleEmbeddingError` and names the
differing fields, so revision `v2` with the same dimension 11 is still refused.
`validate_vector` rejects bools, strings, NaN, infinity, zero vectors and wrong dimensions.
Try it: `uv run --locked pytest -q tests/week06/test_embeddings.py` prints `45 passed`.

### `fixtures/rag/fixed_vectors.json` and `labs/week06/build_fixed_vectors.py`

The fixture holds the spec, the axis names and their lexicon terms, 52 document vectors keyed
by chunk text SHA-256 and 12 query vectors keyed by normalized query text. The builder shows
how every number was authored (distinct lexicon terms per axis) and a test checks that the
committed file equals its output. Inspect the mapping:

```bash
uv run --locked python -m labs.week06.build_fixed_vectors --check
uv run --locked python -c "from agentic_ai_lab.rag.embeddings import FixedVectorEmbedder as E; e = E.from_fixture(); print(e.embed_query('card dispute window calendar days'))"
```

The second command prints the query vector `(2.0, 0.0, ...)` with
`query_match='fixture_exact'`. See [`fixtures/rag/README.md`](../../fixtures/rag/README.md).

### `src/agentic_ai_lab/rag/vector_store.py`: two backends, one contract

Input: `VectorRecord`s (vector plus `RecordMetadata`: chunk ID, spec identity, tenant,
document, version, access label, strategy, hashes, source ID and locator, offsets). There is
no text field. The exact store filters before it scores:

```python
for chunk_id in sorted(eligible_chunk_ids):
    record = self._records.get(chunk_id)
    if record is None:
        continue
    meta = record.metadata
    if meta.tenant_id not in scope.tenant_ids or meta.access_label not in scope.access_labels:
        continue
    if meta.embedding_spec != self._spec.identity:
        continue
    self.scored += 1
    score = cosine_similarity(vector, record.vector)
```

The Chroma store passes the same constraints to Chroma itself:

```python
arguments: dict[str, Any] = {
    "query_embeddings": [list(vector)],
    "ids": allowed,
    "where": where,
    "n_results": len(allowed),
    "include": ["metadatas", "distances"],
}
```

Here `where` is a conjunction: `tenant_id` in the scope's tenants, `access_label` in the
scope's labels and `embedding_spec` equal to the store's spec identity. It is opened with
`embedding_function=None`, the HNSW space `cosine`,
`anonymized_telemetry=False` and a local path. Chroma reports cosine distance; the adapter
converts `similarity = 1 - distance` and rejects non-finite or out-of-range values. Reopening
a collection made for another spec raises `CollectionSpecMismatchError`; nothing is reset.

The adapter does not trust Chroma's filters alone. Before it applies the threshold it checks
the whole result: one inner list each for `ids`, `metadatas` and `distances`, of equal
length, and no documents or vectors; then, for every row, a unique ID inside the allowlist,
metadata for that ID with this store's spec, tenant and access label inside the scope, and a
valid distance. One bad row, even a row the threshold would drop, raises
`BackendResultError` and nothing is returned. Every candidate must also satisfy the shared
rule in `VectorCandidate`: its similarity is a finite number in [-1, 1] (within
`SCORE_TOLERANCE`, 1e-5). `records()`, used to verify a reopened store, checks every stored
row and vector in the same way.

The adapter cannot know what the authoritative Week 05 metadata or the exact cosine of a row
should be. So `query` also accepts a `validate` callable, and both stores call it once with
the complete scoped result, still before the threshold. The retrieval service passes its
own full check there, so a corrupted row below the threshold makes retrieval unavailable
instead of being quietly filtered out.

### `src/agentic_ai_lab/rag/retrieval.py`: sync and the scoped service

`sync_vector_store` writes the ready marker only at the very end. `RetrievalService.retrieve`
checks freshness, derives the allowlist from `visible_chunks`, queries the store and then
checks every candidate before building a hit:

```python
if (
    chunk_id not in allowed
    or chunk_id in seen
    or expected is None
    or meta != expected.metadata
    or meta.tenant_id not in scope.tenant_ids
    or meta.access_label not in scope.access_labels
):
    # Neither the ID nor the metadata is logged: it may be out of scope.
    self._log(scope, "backend_inconsistent", 0)
    raise RetrievalUnavailableError("backend_inconsistent")
```

Before that, the service checks each candidate's type and score itself (it does not rely
on the backend having built a valid `VectorCandidate`): a score that is NaN, infinite or
outside [-1, 1] makes retrieval unavailable, because NaN would slip through a plain
`abs(a - b) > tolerance` comparison. The service's own threshold `min_score` is checked on
construction with the same rule as the stores.

The service log lines are principal-scoped and record only what the principal may see, for
example `access principal=teller-a visible_chunks=21` and
`retrieve principal=teller-a outcome=ok hits=3`. They never count, name or describe chunks
outside the scope.

`retrieve_context` is the seam a later week can use for text: it calls the text resolver
only after every check passed, and labels the text untrusted.

### `src/agentic_ai_lab/rag/identity.py` and `src/agentic_ai_lab/api/rag_routes.py`

`SIMULATED_PRINCIPALS` is a read-only, server-owned map: `teller-a` (tenant-a, internal),
`payments-a` (tenant-a, internal and restricted), `teller-b` (tenant-b, internal).
`resolve_request_context` denies a missing or unknown principal; it never widens a scope.
The route reads the principal from server state only:

```python
def get_request_context(request: Request) -> RequestContext:
    """The trusted context from server state only; the request itself is never read."""
```

### `src/agentic_ai_lab/api/main.py`: the app factory

`create_app(settings)` is unchanged for earlier weeks: no `/retrieve` route and the same
Week 02 OpenAPI document. `create_app(settings, enable_retrieve=True)` or
`create_app(settings, retrieval_service=service, retrieve_principal="teller-b")` adds the
route. If the fixtures fail to load, only `/retrieve` answers 503.

### `src/agentic_ai_lab/rag/retrieval_experiment.py` and `fixtures/rag/retrieval_dev.jsonl`

Fifteen labeled cases; both methods run on every case with the same scope and `top_k=3`.
`run_comparison` reports source hit@3 and recall@3 over the 11 cases that expect sources,
correct abstention over the 4 that expect none, and forbidden results over all 15.

### `labs/week06/demo.py` and `tests/week06/`

The demo checks every expected outcome before printing and exits 1 on any surprise. The
tests: `test_embeddings.py` (D01), `test_vector_store.py` (D02, both backends),
`test_retrieval_api.py` (D03 and D04: ranking, boundary spies, invalid scores, lifecycle,
API), `test_retrieval_logging.py` (principal-scoped logs carry no hidden-chunk statistics),
`test_retrieval_experiment.py` (the 15 cases) and `test_week06_demo.py`. Every Week 06 test
fails if Python code tries to open a network connection.

## Expected output

Captured from `uv run --locked python -m labs.week06.demo` (exit code 0; two runs gave
byte-identical output). The full output, all 15 comparison rows and the test counts are in
the [Week 06 results](../../reports/week06/results.md).

The embedding space, the hand check and the rejections:

```text
1. Embedding space (a fixture, not a model: vectors are looked up, never computed)
   model fixed-policy-vectors revision v1, dimension 11, metric cosine, normalization none
   encoders: documents fixture-document-lookup-v1, queries fixture-query-lookup-v1 (nfc-strip-casefold-collapse-whitespace-v1)
   identity fixed-policy-vectors@v1#91af5043c1ab0691 (stored with every vector)
   axes: card-disputes, fees-and-overdrafts, account-lifecycle, limits-and-approvals, branch-cash, fraud, records-and-instructions, staff-roles, refunds-and-suppliers, lab-disclaimer, reserved-unmapped
   52 document vectors keyed by chunk text SHA-256, 12 query vectors keyed by normalized query text
   hand check: query (2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0) . purpose chunk tenant-a/policy-01/v1#section-2
     (4, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0)
     = 8 / (2 * sqrt(17)) = 0.970143; Week 03 cosine_similarity = 0.970143
   two different dispute queries: cosine 1.000000 (same direction, same vector)
   rejected before any store sees them:
     revision v2, same dimension 11: incompatible_embedding (embedding specs differ in revision; re-embed instead of mixing spaces)
     zero vector: invalid_vector (vector must not be the zero vector (cosine is undefined))
     NaN: invalid_vector (vector must contain only finite numbers)
     bool: invalid_vector (vector must contain only real numbers)
     dimension 4: invalid_vector (vector must have dimension 11, got 4)
     unknown document text: unknown_document
   unlisted query -> reserved_unmapped vector (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1); best cosine with any document 0.0
```

The API, with a permitted hit, no evidence, rejected requests, separate trusted servers and
a denied unknown principal (the restricted request as `teller-a` says nothing about whether
a hidden match exists):

```text
3. POST /retrieve (in-process client; principal fixed by the server, a local simulation, not real authentication)
   server principal teller-a (tenant-a; internal). Request: {"query": "card dispute window calendar days", "top_k": 2}
   Response 200:
     {
       "ok": true,
       "data": {
         "status": "ok",
         "hits": [
           {
             "rank": 1,
             "chunk_id": "tenant-a/policy-01/v1/structural-400/0002",
             "source_id": "synthetic://tenant-a/policy-01/v1",
             "source_locator": "synthetic://tenant-a/policy-01/v1#section-3",
             "score": 1.0,
             "metadata": {
               "tenant_id": "tenant-a",
               "document_id": "policy-01",
               "version": 1,
               "access_label": "internal",
               "strategy": "structural-400",
               "section_index": 3,
               "page": null,
               "char_start": 342,
               "char_end": 569,
               "content_hash": "sha256:788119873f96a9c4bdd94debb812cc227167e1a1a6de1572950e9d2153c43780"
             }
           },
           {
             "rank": 2,
             "chunk_id": "tenant-a/policy-01/v1/structural-400/0004",
             "source_id": "synthetic://tenant-a/policy-01/v1",
             "source_locator": "synthetic://tenant-a/policy-01/v1#section-5",
             "score": 1.0,
             "metadata": {
               "tenant_id": "tenant-a",
               "document_id": "policy-01",
               "version": 1,
               "access_label": "internal",
               "strategy": "structural-400",
               "section_index": 5,
               "page": null,
               "char_start": 791,
               "char_end": 1012,
               "content_hash": "sha256:b644c5419125e42a8e1c089d9110eb9ebfda9725ed37645f9f014f650a6211df"
             }
           }
         ],
         "metric": "cosine",
         "score_note": "cosine similarity in a fixed space; not a probability or a fact",
         "embedding_model": "fixed-policy-vectors",
         "embedding_revision": "v1",
         "embedding_spec": "fixed-policy-vectors@v1#91af5043c1ab0691",
         "mode": "illustrative_fixed_vectors",
         "backend": "in-memory-exact",
         "search": "exact",
         "top_k": 2,
         "min_score": 0.25
       }
     }
   {"query": "What is the mortgage interest rate for first-time buyers?"} -> 200 status=no_evidence hits=[]
   blank query / extra field tenant_id / top_k 11 -> 422 validation_error each
   X-Principal and X-Tenant-Id headers, ?tenant_id=tenant-b -> ignored; hits stay tenant-a
   {"query": "wire transfer daily limit dual approval"} as teller-a -> no_evidence (nothing says whether a hidden match exists)
   separate server, principal teller-b: tenant-b/policy-01/v1#section-5 1.000, tenant-b/policy-01/v1#section-3 0.928, tenant-b/policy-01/v1#section-2 0.894
   separate server, principal payments-a (restricted granted): tenant-a/policy-04/v1#section-2 1.000, tenant-a/policy-04/v1#section-3 0.894, tenant-a/policy-04/v1#section-1 0.688
   separate server, principal auditor-x (not in the directory) -> 403 retrieval_scope_denied
   GET /health still 200
```

The boundary checks and the lifecycle (stale states answer "unavailable", not "no
evidence"):

```text
4. Isolation boundary (filters applied in the store, checked again in the service)
   test-only corpus: tenant-a/policy-01 and a byte-identical copy owned by tenant-c
     teller-a: tenant-a/policy-01/v1/structural-400/0002 1.000, tenant-a/policy-01/v1/structural-400/0004 1.000, tenant-a/policy-01/v1/structural-400/0001 0.970
     teller-c (test-only scope): tenant-c/policy-01/v1/structural-400/0002 1.000, tenant-c/policy-01/v1/structural-400/0004 1.000, tenant-c/policy-01/v1/structural-400/0001 0.970
     identical text -> identical vectors and scores, but each scope sees its own tenant
   spy store, query 'Which tasks need two staff members?' as teller-a:
     store received scope=teller-a tenants=['tenant-a'] labels=['internal'] and 21 allowed chunk IDs (the scope's own visible set); top_k=3 min_score=0.25
     payments-a (restricted granted): tenant-a/policy-03/v1/structural-400/0003 0.707, tenant-a/policy-04/v1/structural-400/0003 0.577, tenant-a/policy-04/v1/structural-400/0002 0.447
     teller-a: tenant-a/policy-03/v1/structural-400/0003 0.707, tenant-a/policy-05/v1/structural-400/0000 0.417, tenant-a/policy-05/v1/structural-400/0002 0.302
     closer restricted chunks were never scored for teller-a; top 3 stays filled
   backend that returns a restricted candidate outside the allowlist:
     -> unavailable (backend_inconsistent); text resolver calls: 0; nothing partial returned
   resolved context for permitted hits only: 3 items, trust=untrusted_document_text

5. Lifecycle: the vector store follows the authoritative index
   v1 with edited bytes -> rejected (version_conflict); index unchanged, still ready, serving v1
   ingest v2 (updated, 6 v1 chunks out, 7 v2 chunks in) -> retrieval unavailable (stale_index) until sync
   sync: written=7 deleted=6; v1 rows left: 0
   'dispute escalation team lead' -> tenant-a/policy-01/v2/structural-400/0006 0.868
   relabel v2 internal -> restricted (metadata_updated, same bytes and chunk IDs) -> unavailable (stale_index); sync written=7 deleted=0
     teller-a: tenant-a/policy-03/v1/structural-400/0003 0.632, tenant-a/policy-05/v1/structural-400/0000 0.373, tenant-a/policy-05/v1/structural-400/0002 0.270
     payments-a: tenant-a/policy-01/v2/structural-400/0006 0.868 (label restricted)
   block tenant-a/policy-01 -> unavailable (stale_index); sync deleted=7; re-ingest (unchanged) keeps it blocked; rows left: 0
     payments-a: tenant-a/policy-03/v1/structural-400/0003 0.632, tenant-a/policy-04/v1/structural-400/0003 0.516, tenant-a/policy-04/v1/structural-400/0002 0.400
   delete tenant-b/policy-01 (6 chunks) -> unavailable (stale_index); sync deleted=6
     teller-b 'card dispute window calendar days': no_evidence
   re-add tenant-b/policy-01, interrupted sync -> SyncError (VectorStoreError: simulated interrupted write); marker cleared; retrieval unavailable (not_synced)
   explicit re-sync: written=6 deleted=0 -> ready
```

The comparison summary (lexical scores are distinct-term counts, dense scores are cosines;
they are never compared as numbers):

```text
   lexical  source hit@3 11/11, recall@3 sum 11.0/11, correct abstention 0/4, forbidden results 0 in 15 cases
   dense    source hit@3 9/11, recall@3 sum 8.5/11, correct abstention 2/4, forbidden results 0 in 15 cases
   repeat run on a fresh index, store and embedder: identical rows, digest 70e10689d34668bc
```

These numbers come from hand-authored vectors on a synthetic corpus. Lexical found an
expected source in all 11 cases but returned something in all 4 no-evidence cases. Dense
abstained in 2 of those 4, missed two paraphrase or ambiguous cases whose words are outside
the fixture lexicon, and returned the tenant-a closure policy with a cosine of 1.000 for a
dormancy question it cannot answer: a perfect score that is not an answer. Neither method
returned a forbidden chunk. Timings are not recorded because they depend on the machine.

With the extra installed, `uv run --locked --extra chroma python -m labs.week06.demo --store
chroma` adds:

```text
7. Optional Chroma store (chromadb 1.5.9, local PersistentClient in a temporary directory, removed at exit)
   collection: cosine HNSW space (approximate search), embedding_function=None, anonymized_telemetry=False; vectors supplied from the fixture
   sync: records=50 written=50; repeat sync written=0; rows 50
   query for teller-a: ids allowlist of 21 chunk IDs, n_results=21, include=['metadatas', 'distances']
     where={"$and": [{"tenant_id": {"$in": ["tenant-a"]}}, {"access_label": {"$in": ["internal"]}}, {"embedding_spec": {"$eq": "fixed-policy-vectors@v1#91af5043c1ab0691"}}]}
     -> tenant-a/policy-01/v1/structural-400/0002 1.000, tenant-a/policy-01/v1/structural-400/0004 1.000, tenant-a/policy-01/v1/structural-400/0001 0.970
     same ranked IDs as the exact store (the service re-scores with the exact cosine)
   stored documents: none (every row has document=None)
   close, reopen a new client on the same path, verify against the index: tenant-a/policy-01/v1/structural-400/0002 1.000, tenant-a/policy-01/v1/structural-400/0004 1.000, tenant-a/policy-01/v1/structural-400/0001 0.970
   same query as teller-b: tenant-b/policy-01/v1/structural-400/0004 1.000, tenant-b/policy-01/v1/structural-400/0002 0.928, tenant-b/policy-01/v1/structural-400/0001 0.894
   15-case dense run on the reopened collection: hit@3 9/11, abstention 2/4, forbidden 0; rows identical to the exact store: yes
   delete tenant-a/policy-01 (6 chunks) -> unavailable (stale_index); sync deleted=6
   close, reopen, verify: tenant-a/policy-01 rows 0; teller-a 'card dispute window calendar days' -> no_evidence
   reopen with revision v2 spec -> refused (collection_spec_mismatch); nothing reset
   reopen against an index that still has the deleted document -> refused (stale_index)
```

The targeted tests in the default environment:

```text
$ uv run --locked pytest -q tests/week06
184 passed, 79 skipped
$ uv run --locked --extra chroma pytest -q tests/week06
263 passed
```

(The "in N seconds" part of the pytest line depends on the machine and is left out.)

## Common errors and fixes

- **`No module named 'labs'`**: you are not in the repository root. `cd` into the folder
  with `pyproject.toml`.
- **`uv: command not found` or a Python other than 3.12**: install uv from the link in
  [Prerequisites](#prerequisites), then run `uv python install 3.12` and `uv sync --locked`.
- **`pathspec 'week-06' did not match`**: your clone has no `week-06` tag. Run
  `git fetch --tags` and try again. If `git tag --list week-06` still prints nothing, the tag
  has not been created yet (Week 06 is in review): check out the pull request branch
  `feat/w06-embeddings-vector-retrieval` instead.
- **`error: the Chroma store needs the optional extra`** (exit code 2): you ran
  `--store chroma` without the extra. Run `uv sync --locked --extra chroma` and add
  `--extra chroma` to `uv run`. The demo never falls back to another store silently.
- **`FixtureError: ...fixed_vectors.json: ...`**: the fixture was edited and no longer
  validates (a NaN, a zero or wrong-length vector, a repeated key, an extra field). Restore it
  with `git checkout fixtures/rag`, or rebuild it with the builder.
- **`incompatible_embedding (embedding specs differ in revision ...)`**: a vector or store from
  another spec was mixed in. Rebuild the store from the authoritative index with one spec.
  Never copy vectors across revisions, even when the dimension matches.
- **`invalid_vector`**: a bool, a string, NaN, infinity, an all-zero vector or the wrong
  dimension. Fix the input; never let the code "repair" a bad vector.
- **`SyncError: UnknownDocumentError: ...`**: a chunk text has no fixture vector, for
  example after editing a policy file. The sync stops before writing. Add the vector through
  the builder (and change the revision) instead of inventing one.
- **`file bytes do not match the manifest content_hash`**: a policy file changed. Restore it
  with `git checkout fixtures/synthetic/policies`.
- **`retrieval_unavailable` (503) or `unavailable (stale_index)`**: the index changed after
  the last sync, the store was never synced, or a reopened collection does not match.
  Run the trusted `sync()` again from the authorized source.
- **`CollectionSpecMismatchError` or a corrupted Chroma folder**: use a fresh temporary path
  and sync again. Do not delete or reset a collection automatically to make an error go away.
- **`retrieval_scope_denied` (403)**: the server was built with no principal or one that is
  not in `SIMULATED_PRINCIPALS`. Choose a listed principal when building the app; never add
  a broad default.
- **422 `validation_error`**: a blank query, more than 500 characters, `top_k` outside 1 to
  10 (or a bool, fraction or string), or an extra field.
- **`no_evidence`**: a valid result. Do not lower the threshold blindly to force a hit; look
  at whether the corpus, the scope or the fixture vocabulary covers the question.

Never bypass the scope filter, accept invalid vectors, download model weights automatically
or add real credentials to make an error go away.

## What to try next

1. **Predict, then run.** Compute the cosine of `(0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0)` (the
   staff query) with `(0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0)` by hand, then find that chunk in the
   demo's section 4.
2. **Change `top_k`** within 1 to 10 in a test or in a Python shell with
   `service.retrieve(query, scope, top_k)`, and check that the list is never padded with
   chunks below 0.25.
3. **Use another trusted principal**: build the app with `retrieve_principal="teller-b"` or
   `"payments-a"` and compare the hits for the same query.
4. **Inspect a hit**: take a `source_locator` from the demo and find the section in
   `fixtures/synthetic/policies` using the Week 05 offsets `char_start` and `char_end`.
5. **Rerun the 15 cases** and compare the digest printed in section 6 with the report.
6. **Predict deletion and reopen**: before running the Chroma demo, write down what
   `teller-a` gets for the dispute query after `tenant-a/policy-01` is deleted and the
   collection is reopened.
7. **Explain the exclusion**: in section 4, two restricted chunks score higher than
   `teller-a`'s second hit. Explain why they are not shown and why filtering the final
   response instead would be unsafe.

Then read the Week 07 guide, once it is released, for hybrid retrieval, reranking and
citations.

## Limitations

- **Fixed vectors, not a model.** The vectors come from a hand-written lexicon written by the
  same author as the queries. A real or local embedding model was **NOT_RUN**; nothing here
  measures semantic quality, and no comparison claims one method is better.
- **Unknown queries.** A query outside the fixture gets the reserved vector and no hit. That
  is fixture behavior, not how an open-domain model behaves.
- **Tiny synthetic corpus.** Ten short policies, 50 chunks, 15 labeled cases, one annotator.
- **Simulated identity.** Principals are fixed server configuration, not authentication.
- **Chroma is local only.** One process, a temporary folder, no transactions across the two
  stores, no claim about HNSW recall or speed. The exact store is the reference.
- **No generation.** The result has IDs and metadata only; Week 07 adds grounded answers.

## Recorded results and design notes

- Recorded runs and evidence labels: [Week 06 results](../../reports/week06/results.md).
- Design decision: [ADR 0006](../../docs/adr/0006-offline-first-vector-retrieval-and-access-filtering.md).
- Feature summary: [docs/features/w06-embeddings-vector-retrieval.md](../../docs/features/w06-embeddings-vector-retrieval.md).
- Fixture notes: [fixtures/rag/README.md](../../fixtures/rag/README.md).
- Earlier weeks: [Week 03](../week03/README.md), [Week 05](../week05/README.md).
