from __future__ import annotations

import time

import pytest

from labs.week01 import demo
from labs.week01.csv_import import EXPECTED_HEADER, parse_transactions_csv


@pytest.mark.parametrize(
    ("count", "expected_row", "expected_record"),
    [
        (0, "0 rows", "0 records"),
        (1, "1 row", "1 record"),
        (2, "2 rows", "2 records"),
        (5, "5 rows", "5 records"),
    ],
)
def test_plural(count: int, expected_row: str, expected_record: str) -> None:
    assert demo.plural(count, "row", "rows") == expected_row
    assert demo.plural(count, "record", "records") == expected_record


def test_demo_uses_singular_for_one(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    text = (
        ",".join(EXPECTED_HEADER)
        + "\ntxn-1,acct-demo-1,2026-12-01,1.00,GBP,Corner Grocer,"
        + "\ntxn-2,acct-demo-1,2026-12-01,x,GBP,Corner Grocer,\n"
    )
    monkeypatch.setattr(demo, "load_transactions", lambda path: parse_transactions_csv(text))
    assert demo.main() == 0
    out = capsys.readouterr().out
    assert "Loaded 1 record from " in out
    assert "Rejected 1 row:\n" in out


def test_demo_main_output(capsys: pytest.CaptureFixture[str]) -> None:
    start = time.monotonic()
    assert demo.main() == 0
    elapsed = time.monotonic() - start
    out = capsys.readouterr().out

    assert "Loaded 7 records" in out
    assert "Rejected 5 rows:" in out
    assert "row 7: transaction_id: duplicate of row 3, first occurrence kept" in out
    assert "row 8: amount:" in out
    assert "row 9: posted_date:" in out
    assert "row 10: transaction_id:" in out
    assert "row 11: amount:" in out
    assert "  EUR 0.30\n" in out
    assert "  GBP 2397.85\n" in out
    assert "Corner Grocer: found" in out
    assert "Sample Books: timed_out" in out
    assert "Active lookups after run: 0" in out
    assert "acct-" not in out
    assert elapsed < 2.0
