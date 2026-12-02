# Contributing

## Setup

Install Python 3.12 and uv, then run `uv sync --locked`.

## Checks

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
```

## Branches and pull requests

Branch from `main`, keep each PR focused, and open it against `main`. CI must pass before merging.

## Rules

- Tests are required for new behaviour.
- Keep tests deterministic: no network, no clock or randomness without control.
- No secrets and no real data. Use synthetic fixtures only.
