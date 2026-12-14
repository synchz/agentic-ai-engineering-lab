from __future__ import annotations

import time

import pytest

from labs.week02 import demo
from labs.week02.export_openapi import OPENAPI_PATH, render_openapi


def test_committed_openapi_matches_code() -> None:
    committed = OPENAPI_PATH.read_text(encoding="utf-8")
    assert committed == render_openapi(), "run: uv run python -m labs.week02.export_openapi"


def test_demo_main_output(capsys: pytest.CaptureFixture[str]) -> None:
    start = time.monotonic()
    assert demo.main() == 0
    elapsed = time.monotonic() - start
    out = capsys.readouterr().out

    assert "GET /health: 200\n" in out
    assert "First import: 201, 3 transactions" in out
    assert "Identical retry: 200, same body" in out
    assert "Same import_id, changed payload: 409 import_id_conflict" in out
    assert "Import without a key: 401 unauthorized" in out
    assert "GET /transactions/demo-0001: 200" in out
    assert "2026-12-08 GBP -42.10 Corner Grocer" in out
    assert "GET /transactions/demo-9999: 404 transaction_not_found" in out
    assert "GET /merchants/Corner Grocer: 200" in out
    assert "GET /merchants/Offline Books: 503 upstream_unavailable" in out
    assert "GET /merchants/Slow Books: 504 upstream_timeout" in out
    assert "acct-" not in out
    assert elapsed < 3.0
