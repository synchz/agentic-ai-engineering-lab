"""Weeks 05 and 06: document ingestion, chunking and scoped vector retrieval.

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

Every module here imports without reading files or using the network.
"""
