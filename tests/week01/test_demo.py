from __future__ import annotations

import time

import pytest

from labs.week01 import demo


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
