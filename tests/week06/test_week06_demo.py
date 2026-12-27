"""D06: the default demo is offline, deterministic and never prints document text."""

from __future__ import annotations

import sys

import pytest

from agentic_ai_lab.rag.retrieval import load_policy_index
from labs.week06 import build_fixed_vectors, demo


def _run(capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, str, str]:
    code = demo.main(list(args))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_demo_runs_and_is_deterministic(capsys: pytest.CaptureFixture[str]) -> None:
    code, first, err = _run(capsys)
    assert code == 0, err
    again_code, second, _ = _run(capsys)
    assert again_code == 0 and first == second
    assert "Demo complete: every expected outcome matched." in first
    for needle in (
        "illustrative fixed vectors (not a learned model)",
        "-> 200 status=no_evidence hits=[]",
        "403 retrieval_scope_denied",
        "unavailable (stale_index)",
        "text resolver calls: 0",
        "forbidden results 0 in 15 cases",
        "A real embedding model was NOT_RUN.",
    ):
        assert needle in first
    assert first.count("   w06-c") == 15


def test_demo_prints_no_document_text(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = _run(capsys)
    assert code == 0
    texts = [c.text for r in load_policy_index().records() for c in r.chunks]
    assert not [t for t in texts if t[:40] in out]
    assert "IGNORE PREVIOUS INSTRUCTIONS" not in out


def test_unknown_arguments_are_rejected(capsys: pytest.CaptureFixture[str]) -> None:
    code, _, err = _run(capsys, "--store", "faiss")
    assert code == 2 and "usage" in err


def test_chroma_mode_without_the_extra_explains_the_install(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "chromadb", None)
    code, out, err = _run(capsys, "--store", "chroma")
    assert code == 2
    assert "uv sync --locked --extra chroma" in err
    assert "Demo complete" not in out


@pytest.mark.filterwarnings("ignore:legacy embedding function config:DeprecationWarning")
def test_chroma_mode_with_the_extra(capsys: pytest.CaptureFixture[str]) -> None:
    pytest.importorskip(
        "chromadb", reason="optional chroma extra not installed: uv sync --locked --extra chroma"
    )
    code, out, err = _run(capsys, "--store", "chroma")
    assert code == 0, err
    assert "7. Optional Chroma store (chromadb 1.5.9" in out
    assert "rows identical to the exact store: yes" in out


def test_fixture_builder_check_passes(capsys: pytest.CaptureFixture[str]) -> None:
    assert build_fixed_vectors.main(["--check"]) == 0
    assert "is up to date" in capsys.readouterr().out
