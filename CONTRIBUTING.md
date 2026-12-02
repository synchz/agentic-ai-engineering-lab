# Contributing

## Setup

Install Python 3.12 and uv, then run `uv sync --locked`.

## Checks

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
```

The default pytest run excludes tests marked `live`. To opt in to those tests, run `uv run pytest -m live`.

## Branches and pull requests

Use short-lived feature branches into `main`. There is no permanent beta branch. Merge with a merge commit. Keep each PR focused, and open it against `main`. CI must pass before merging.

## Rules

- Tests are required for new behaviour.
- Keep tests deterministic: no network, no clock or randomness without control.
- No secrets and no real data. Use synthetic fixtures only.
