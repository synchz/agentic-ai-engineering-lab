"""Week 05: document ingestion and chunking for synthetic banking policies.

- `errors.py`: typed ingestion errors with stable codes and content-free messages.
- `documents.py`: `Document`, `Chunk`, the policy manifest, stable IDs and source locators.
- `parsing.py`: text, Markdown and minimal text-layer PDF parsers with Unicode normalization.
- `chunking.py`: fixed-size (with overlap) and structural chunkers, measured in characters.
- `ingestion.py`: an in-memory index with deduplication, update, delete and reconciliation.
- `access.py`: tenant and access-label filtering before any chunk text is returned.

Every module here imports without reading files or using the network.
"""
