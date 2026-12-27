<!--
Keep each section short. The sections match the feature notes in docs/features/.
Write "None" when a section does not apply. Record only results that were actually run.
-->

## Summary

<!-- One or two sentences: what this pull request changes and why. -->

## Requirement

<!-- The requirement or brief this change implements. -->

## Use cases

-

## Acceptance criteria

- [ ]

## What was implemented

<!-- Main modules, fixtures, routes, demos and documents, with paths. -->

-

## Out of scope and known limits

-

## Tests and evidence

<!-- Exact commands with their real outcomes (counts, skips and reasons, exit codes). -->

| Command | Outcome |
| ------- | ------- |
| `uv run --locked ruff check .` | |
| `uv run --locked ruff format --check .` | |
| `uv run --locked pytest -q -m 'not live and not slow'` | |

Results report:

## Follow-ups

-

## Checklist

- [ ] Feature note added or updated in `docs/features/` and listed in `docs/features/README.md`.
- [ ] `CHANGELOG.md` updated under `[Unreleased]`.
- [ ] Status docs (`README.md`, `docs/weekly-index.md`) show the true state: In review until
      the release is verified.
- [ ] Earlier weeks' tests and demos still pass.
- [ ] No secrets, keys or real personal data; synthetic fixtures only.
