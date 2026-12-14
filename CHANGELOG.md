# Changelog

All notable changes to this project are documented here.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- Project skeleton with tooling (uv, ruff, pytest) and CI.
- Week 01: typed `Transaction` model with validation, exact `Decimal` amount parsing and per-currency totals.
- Week 01: strict CSV import that returns valid records alongside per-row errors, with duplicate id detection.
- Week 01: simulated async merchant lookup with per-call timeouts, `TaskGroup` fan-out and clean cancellation.
- Week 01: demo (`uv run python -m labs.week01.demo`), synthetic transactions fixture, lab README and results.
- ADR 0001: Python package layout and money model.
- Week 02: typed FastAPI service (`agentic_ai_lab.api`) with `GET /health`,
  `POST /transactions/import`, `GET /transactions/{transaction_id}` and `GET /merchants/{name}`,
  strict Pydantic models and one documented error envelope for every error.
- Week 02: SQLite repository with one atomic transaction per import, sha256 payload
  fingerprints, idempotent retries (201, then 200) and 409 conflicts.
- Week 02: HTTPX merchant client with connect and read timeouts and capped retries for GET on
  connect errors, 502 and 503, mapped to 503 and 504 responses.
- Week 02: demo API key check through `LAB_API_KEY` and `X-API-Key`; protected endpoints
  return 503 when it is unset.
- Week 02: demo (`uv run python -m labs.week02.demo`), generated `docs/openapi-week02.json`,
  lab README, results and ADR 0002 on API contracts and idempotency.
- `parse_transactions_csv(text)`, the single CSV parser used by `load_transactions(path)`.
- Runtime dependencies: FastAPI, Pydantic, HTTPX and Uvicorn.
- Week 03 (in review): `agentic_ai_lab.models` with a labeled synthetic merchant pairs
  fixture, a seeded group-level train, validation and test split, a fixed normalized
  equality rule and confusion matrix metrics that report undefined precision or recall as
  undefined.
- Week 03 (in review): pure Python Jaccard overlap, overflow-safe cosine similarity, a stable
  softmax and seeded sampling, with a NumPy cosine for comparison.
- Week 03 (in review): a local WordPiece tokenizer `lab-wordpiece-v1` built from a
  hand-written vocabulary with `labs/week03/build_tokenizer.py`, committed as
  `fixtures/synthetic/week03/tokenizer.json` with a pinned SHA-256 digest.
- Week 03 (in review): NumPy scaled dot-product attention with an optional causal mask on
  fixed matrices.
- Week 03 (in review): lexical vs hand-authored illustrative vector ranking with hit@k,
  precision@k and recall@k, and a deliberately misleading near match.
- Week 03 (in review): demo (`uv run python -m labs.week03.demo`), lab README, results and
  ADR 0003 on deterministic CPU-only tokenization and illustrative vectors.
- Runtime dependencies: `tokenizers` and `numpy`.

### Changed

- Default pytest runs exclude tests marked `live`; opt in with `uv run pytest -m live`.
- Week 01 models and CSV parsing moved to `agentic_ai_lab.foundations`. The `labs.week01`
  modules re-export them, so existing imports keep working.
