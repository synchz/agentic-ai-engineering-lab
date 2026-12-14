"""Shared helpers for the Week 02 tests. All data is synthetic."""

from __future__ import annotations

from pathlib import Path

import httpx

from agentic_ai_lab.api.settings import Settings
from agentic_ai_lab.foundations.csv_import import EXPECTED_HEADER

TEST_KEY = "test-key-not-secret"
HEADER = ",".join(EXPECTED_HEADER)
AUTH = {"X-API-Key": TEST_KEY}


def csv_row(
    transaction_id: str,
    amount: str = "10.50",
    merchant: str = "Corner Grocer",
    posted_date: str = "2026-12-01",
) -> str:
    return f"{transaction_id},acct-demo-1,{posted_date},{amount},GBP,{merchant},"


def csv_text(*rows: str) -> str:
    return "\n".join([HEADER, *rows]) + "\n"


def merchant_ok(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200, json={"name": "Corner Grocer", "category": "groceries", "country": "GB"}
    )


def make_settings(tmp_path: Path, **overrides: object) -> Settings:
    values: dict[str, object] = {
        "db_path": tmp_path / "lab.sqlite3",
        "api_key": TEST_KEY,
        "max_csv_bytes": 4096,
        "merchant_service_url": "http://merchants.test",
        "upstream_retry_delay_s": 0.0,
    }
    values.update(overrides)
    return Settings(**values)  # type: ignore[arg-type]
