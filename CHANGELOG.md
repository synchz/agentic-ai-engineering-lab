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

### Changed

- Default pytest runs exclude tests marked `live`; opt in with `uv run pytest -m live`.
