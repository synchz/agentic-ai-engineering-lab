# Architecture decision records

An ADR is a short note that records one design decision: the context, the choice made and its consequences.

- Files are numbered and named `NNNN-title.md`, for example `0001-use-uv.md`.
- Start from `0000-template.md`.
- Each ADR has a status line: Proposed, Accepted, Superseded by NNNN, or Rejected.
- Do not rewrite history: supersede an old ADR with a new one instead.

## Records

- [0001: Python package layout and money model](0001-python-package-and-money-model.md)
- [0002: API contracts and idempotency](0002-api-contracts-and-idempotency.md)
- [0003: Deterministic CPU-only tokenization and illustrative vector experiments](0003-deterministic-cpu-only-tokenization-and-illustrative-vectors.md)
- [0004: Offline-first provider contracts and application-owned structured response validation](0004-offline-first-provider-contracts-and-structured-response-validation.md)
- [0005: Manifest-bound document IDs, version-bound chunk IDs and structural chunking](0005-manifest-bound-document-ids-and-structural-chunking.md)
- [0006: Offline-first vector retrieval, versioned embeddings and application-owned access filtering](0006-offline-first-vector-retrieval-and-access-filtering.md)
- [0007: Offline-first hybrid retrieval, bounded reranking and evidence-validated answers](0007-hybrid-retrieval-reranking-and-grounded-answers.md) (Proposed)
- [0008: Offline-first RAG evaluation dataset and deterministic release gate](0008-rag-evaluation-dataset-and-release-gate.md) (Proposed)
