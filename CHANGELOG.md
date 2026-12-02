# Changelog

All notable changes to this project are documented here.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- Project skeleton with tooling (uv, ruff, pytest) and CI.

### Changed

- Default pytest runs exclude tests marked `live`; opt in with `uv run pytest -m live`.
