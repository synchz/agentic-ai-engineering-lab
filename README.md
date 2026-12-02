# agentic-ai-engineering-lab

A cumulative engineering lab for building agentic AI systems in Python. Each week adds runnable code, synthetic fixtures, tests, a short README and an honestly labelled result. Weekly git tags `week-01` to `week-24` let a reader reproduce earlier snapshots. All data is synthetic.

## Status

Just starting. Week 01 begins 7 Dec 2026. Nothing beyond the skeleton exists yet.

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

Once a week is delivered, its demo runs with `uv run python -m labs.weekNN.demo`.

## Layout

```text
src/agentic_ai_lab/   shared package code
labs/                 weekly lab entry points
tests/                test suite
fixtures/synthetic/   synthetic data only
reports/              per-week results
docs/                 weekly index and ADRs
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

- A deterministic fake provider is the default.
- No paid API calls in tests or CI.
- Live runs are opt-in and documented.
- No secrets in the repo.
- Synthetic data only.
- Results are labelled by how they were produced.

## License

Apache-2.0. See [LICENSE](LICENSE).
