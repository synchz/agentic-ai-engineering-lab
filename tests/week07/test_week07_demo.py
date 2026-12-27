"""D06: the demo is offline, deterministic outside its timing section and scope-safe."""

from __future__ import annotations

import pytest

from agentic_ai_lab.rag.access import visible_chunks
from agentic_ai_lab.rag.identity import SIMULATED_PRINCIPALS
from agentic_ai_lab.rag.retrieval import load_policy_index
from labs.week07 import demo


def _run(capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, str, str]:
    code = demo.main(list(args))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_demo_is_deterministic_without_timings(capsys: pytest.CaptureFixture[str]) -> None:
    code, first, err = _run(capsys, "--no-timings")
    assert code == 0, err
    again, second, _ = _run(capsys, "--no-timings")
    assert again == 0 and first == second
    assert "9. Measured local wall time" not in first
    for needle in (
        "SIMULATED reranker (fixture scores, not a model)",
        "illustrative fixed vectors (not a learned model)",
        "scripted mock generation",
        "Reranking: mode simulated, reranker fixture-reranker-v1, real model: no",
        "reason no_evidence, provider calls 0",
        "invented ID: abstained, reason unknown_citation",
        "real but not retrieved: abstained, reason unknown_citation",
        "restricted for teller-a: abstained, reason unknown_citation",
        "wrong number, real quote: abstained, reason unsupported_claim",
        "StaleEvidenceError (fail closed, nothing returned)",
        "default create_app(settings): POST /answer -> 404",
        "no server principal -> 403 retrieval_scope_denied",
        "forbidden 0 in 20",
        "repeat run identical: yes",
        "A real cross-encoder was NOT_RUN. A live provider was NOT_RUN.",
        "Demo complete: every expected outcome matched.",
    ):
        assert needle in first, needle
    assert first.count("   w07-c") == 20


def test_default_run_adds_only_the_timing_section(capsys: pytest.CaptureFixture[str]) -> None:
    code, timed, err = _run(capsys)
    assert code == 0, err
    _, plain, _ = _run(capsys, "--no-timings")
    head, _, timing = timed.partition("\n\n9. Measured local wall time")
    assert head + "\n" == plain
    assert "not model, cross-encoder or production latency" in timing
    for stage in ("dense_branch", "bm25_branch", "hybrid_rrf", "simulated_rerank_pool5"):
        assert stage in timing


def test_demo_prints_no_text_outside_the_scopes_it_uses(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, out, _ = _run(capsys, "--no-timings")
    assert code == 0
    index = load_policy_index()
    visible = {
        c.chunk_id
        for name in ("teller-a", "teller-b", "payments-a")
        for c in visible_chunks(index, SIMULATED_PRINCIPALS[name])
    }
    hidden_texts = [c.text for r in index.records() for c in r.chunks if c.chunk_id not in visible]
    assert not [t for t in hidden_texts if t[:40] in out]
    assert "IGNORE PREVIOUS INSTRUCTIONS" not in out
    # Whole chunk texts are never printed; only short validated quotes and answers.
    assert not [
        c.text for r in index.records() for c in r.chunks if len(c.text) > 80 and c.text in out
    ]


def test_unknown_arguments_are_rejected(capsys: pytest.CaptureFixture[str]) -> None:
    code, _, err = _run(capsys, "--store", "chroma")
    assert code == 2 and "usage" in err
