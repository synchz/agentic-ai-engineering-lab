"""Weeks 05 to 07: ingestion, chunking, scoped retrieval and grounded answers.

Week 05, synthetic banking policies:

- `errors.py`: typed ingestion errors with stable codes and content-free messages.
- `documents.py`: `Document`, `Chunk`, the policy manifest, stable IDs and source locators.
- `parsing.py`: text, Markdown and minimal text-layer PDF parsers with Unicode normalization.
- `chunking.py`: fixed-size (with overlap) and structural chunkers, measured in characters.
- `ingestion.py`: an in-memory index with deduplication, update, delete and reconciliation.
- `access.py`: tenant and access-label filtering before any chunk text is returned.

Week 06, embeddings and vector retrieval:

- `embeddings.py`: the embedding spec, vector validation and the fixed-vector embedder.
- `vector_store.py`: metadata-only vector records, the exact in-memory store and the optional
  local Chroma store (imported only when opened).
- `retrieval.py`: trusted sync from the Week 05 index and the scoped `RetrievalService`.
- `identity.py`: `RequestContext` and the server-owned simulated principals.
- `retrieval_experiment.py`: the 15-case lexical versus dense comparison.

Week 07, hybrid retrieval, reranking and grounded answers:

- `lexical.py`: the documented tokenizer and a scope-local standard-library BM25.
- `hybrid.py`: dense plus BM25 under one trusted scope, fused by reciprocal rank fusion.
- `reranking.py`: the reranker contract, the SIMULATED fixture reranker and MMR selection.
- `query_rewriting.py`: bounded fixture query variants that keep required constraints.
- `context.py`: deterministic context packing within a character budget.
- `answer.py`: evidence-only prompts, Week 04 mock generation and citation validation.
- `hybrid_experiment.py`: the 20-case vector-only, BM25, hybrid and rerank comparison.

Every module here imports without reading files or using the network.
"""
