# agentic-ai-engineering-lab

A hands-on engineering lab for building production-oriented LLM applications, RAG systems, AI agents, MCP integrations, evaluation frameworks and reliable AI infrastructure.

Each week will add runnable code, synthetic fixtures, tests, a short README and an honestly labelled result. As each week is completed, a Git tag from week-01 to week-24 will allow a reader to reproduce earlier snapshots. All data is synthetic.

## Status

Week 01 delivers a typed Python transaction lab with validated immutable records, exact `Decimal` money, strict CSV import with per-row errors, and simulated async lookups with timeouts and clean cancellation. Run it with `uv run python -m labs.week01.demo`. See [labs/week01/README.md](labs/week01/README.md).

Week 02 builds on it with a typed local FastAPI service: strict request models, one error envelope for every failure, all or nothing SQLite imports with idempotent retries, and an HTTPX merchant client with timeouts and capped retries. Run it with `uv run python -m labs.week02.demo`. See [labs/week02/README.md](labs/week02/README.md).

Weeks 01 to 08 are released as [week-01](https://github.com/synchz/agentic-ai-engineering-lab/releases/tag/week-01), [week-02](https://github.com/synchz/agentic-ai-engineering-lab/releases/tag/week-02), [week-03](https://github.com/synchz/agentic-ai-engineering-lab/releases/tag/week-03), [week-04](https://github.com/synchz/agentic-ai-engineering-lab/releases/tag/week-04), [week-05](https://github.com/synchz/agentic-ai-engineering-lab/releases/tag/week-05), [week-06](https://github.com/synchz/agentic-ai-engineering-lab/releases/tag/week-06), [week-07](https://github.com/synchz/agentic-ai-engineering-lab/releases/tag/week-07) and [week-08](https://github.com/synchz/agentic-ai-engineering-lab/releases/tag/week-08). Progress is tracked in the [weekly index](docs/weekly-index.md).

Week 03 (released as [week-03](https://github.com/synchz/agentic-ai-engineering-lab/releases/tag/week-03)) covers ML intuition, transformers and embeddings on one synthetic merchant matching problem: a fixed rule baseline with a group-level train, validation and test split, cosine similarity and a stable softmax, a local WordPiece tokenizer with a hand-written vocabulary, one fixed attention head with a causal mask, and lexical vs hand-authored vector ranking. It runs on the CPU with no model and no network. Run it with `uv run python -m labs.week03.demo`. See [labs/week03/README.md](labs/week03/README.md).

Week 04 (released as [week-04](https://github.com/synchz/agentic-ai-engineering-lab/releases/tag/week-04)) covers LLM APIs and structured responses: a typed provider contract with a deterministic scripted mock provider, an optional Claude adapter over the pinned official `anthropic` SDK (tested offline only), versioned prompts compared on ten paired synthetic cases, strict validation of a generated explanation against the evidence IDs the application supplied, one bounded repair and one read-only tool, stream handling with a terminal boundary, bounded retries, and a local mock-only `POST /explain` endpoint. It needs no API key and no network. Run it with `uv run python -m labs.week04.demo`. See [labs/week04/README.md](labs/week04/README.md).

Week 05 (released as [week-05](https://github.com/synchz/agentic-ai-engineering-lab/releases/tag/week-05)) covers document ingestion and chunking for fictional banking policies of two tenants: a hash-checked versioned manifest as the only source of document identity, Markdown, text and minimal text-layer PDF parsers with visible Unicode normalization and typed failures, fixed-size and structural chunkers with exact source offsets and stable version-bound chunk IDs, an in-memory index with deduplication, update, delete and reconciliation, and tenant and access-label filtering before any text is returned. Run it with `uv run python -m labs.week05.demo`. See [labs/week05/README.md](labs/week05/README.md).

Week 06 (released as [week-06](https://github.com/synchz/agentic-ai-engineering-lab/releases/tag/week-06)) covers embeddings and vector retrieval over the Week 05 policies: an explicit embedding spec with revision checks, deterministic illustrative fixed vectors (no model, no download), an exact in-memory vector store and an optional local persistent Chroma store (`uv sync --locked --extra chroma`), filtering by a trusted server-side scope before any candidate is scored, fail-closed handling of stale indexes, a local opt-in `POST /retrieve` that returns IDs, cosine scores and metadata or an explicit `no_evidence`, and a 15-case lexical versus dense comparison. The principals are a local simulation, not authentication. Run it with `uv run python -m labs.week06.demo`. See [labs/week06/README.md](labs/week06/README.md).

Week 07 (released as [week-07](https://github.com/synchz/agentic-ai-engineering-lab/releases/tag/week-07)) covers hybrid retrieval, reranking and grounded answers over the same policies: a documented standard-library BM25 whose statistics come only from the chunks the trusted scope may see, dense plus BM25 retrieval under one server-side scope fused by reciprocal rank fusion (ranks only, native scores never added), a reranker contract with a deterministic SIMULATED fixture reranker over a bounded candidate pool, MMR selection, bounded fixture query variants that keep identifiers and months, character-budget context packing, and an opt-in `POST /answer` that uses the Week 04 scripted mock provider and returns an answer only when every citation resolves to retrieved, authorized, current evidence with an exact quote, otherwise an explicit abstention. A 20-case comparison runs vector-only, BM25-only, hybrid and simulated-rerank configurations on identical cases. No model, no key and no network. Run it with `uv run python -m labs.week07.demo`. See [labs/week07/README.md](labs/week07/README.md).

Week 08 (released as [week-08](https://github.com/synchz/agentic-ai-engineering-lab/releases/tag/week-08)) adds an offline RAG evaluation and a deterministic release gate for the Week 07 pipeline: a versioned 30-case synthetic dataset (direct, paraphrase, multi-document, version-conflict, unanswerable and unauthorized cases) with labels written from the source text before any run, a deterministic group-aware 21/9 development and holdout split and a frozen holdout digest; standard-library Recall@k, Precision@k, MRR, hit rate and nDCG with explicit numerators, denominators and a separate cohort for expected-empty cases; deterministic citation, abstention and exact-fact checks that prove provenance, not semantic entailment; a same-input baseline versus candidate runner; and a gate with hard access and answer-safety invariants and frozen non-regression thresholds. On the frozen holdout the gate fails the named candidate (one ranking regression), and the demo reports that with exit status 3. No model, judge, key or network. Run it with `uv run python -m labs.week08.demo`. See [labs/week08/README.md](labs/week08/README.md).

## Requirements

- Python 3.12
- [uv](https://docs.astral.sh/uv/)

## Quick start

```bash
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
```

The default pytest run excludes tests marked `live`. To opt in to those tests, run `uv run pytest -m live`.

Once a week is delivered, its demo runs with `uv run python -m labs.weekNN.demo`.

## Layout

```text
src/agentic_ai_lab/   shared package code
labs/                 weekly lab entry points
tests/                test suite
fixtures/synthetic/   synthetic data only
fixtures/rag/         synthetic retrieval cases, fixed vectors, Week 07 and Week 08 fixtures
reports/              per-week results
docs/                 weekly index, ADRs, feature notes and architecture notes
```

## Weekly structure

Each week delivers:

- `labs/weekNN/README.md`
- `labs/weekNN/demo.py`
- `tests/weekNN/`
- `reports/weekNN/results.md`
- an ADR or design note
- updates to the weekly index and CHANGELOG
- the tag `week-NN` on the merged commit

Work lands through a focused PR into `main` with CI passing.

## Principles

- A deterministic fake provider will be the default when provider integrations are introduced.
- No paid API calls in tests or CI.
- Live runs are opt-in and documented.
- No secrets in the repo.
- Synthetic data only.
- Results are labelled by how they were produced.

## License

Apache-2.0. See [LICENSE](LICENSE).
