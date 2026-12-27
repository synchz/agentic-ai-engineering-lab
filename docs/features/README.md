# Feature notes

One note per delivered feature: the requirement, its use cases and acceptance criteria, what
was implemented, what is out of scope, the tests and evidence, and follow-ups. Notes describe
delivered work only.

| Note | Week | Summary |
| ---- | ---- | ------- |
| [w06-embeddings-vector-retrieval.md](w06-embeddings-vector-retrieval.md) | 06 (released as [week-06](https://github.com/synchz/agentic-ai-engineering-lab/releases/tag/week-06)) | Fixed-vector embeddings, exact and optional Chroma vector stores, scoped `POST /retrieve` and a 15-case lexical versus dense comparison |
| [w07-hybrid-retrieval-reranking-grounded-answers.md](w07-hybrid-retrieval-reranking-grounded-answers.md) | 07 (released as [week-07](https://github.com/synchz/agentic-ai-engineering-lab/releases/tag/week-07)) | Scope-local BM25, RRF hybrid retrieval, a simulated fixture reranker with MMR, bounded query variants, character-budget context packing and an opt-in `POST /answer` with validated citations or abstention |
| [w08-rag-evaluation-release-gate.md](w08-rag-evaluation-release-gate.md) | 08 (released as [week-08](https://github.com/synchz/agentic-ai-engineering-lab/releases/tag/week-08)) | A 30-case synthetic evaluation dataset with a frozen holdout, standard-library retrieval and answer metrics with explicit denominators, a same-input baseline versus candidate runner over the Week 07 pipeline and a deterministic release gate with hard access and answer-safety invariants |
