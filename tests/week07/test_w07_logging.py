"""Principal-scoped Week 07 logs never carry hidden-chunk counts, names or statistics.

Applies the Week 06 review lesson to every new path: BM25, hybrid retrieval, simulated
reranking, context packing, answer generation (answered, abstained, no evidence, rejected
citations) and the API. Every record is captured at DEBUG level and checked:

- no record mentions hidden or denied data at all, and no out-of-scope chunk ID appears;
- each principal-scoped record has exactly one of the expected formats; and
- the principal-scoped records stay byte-identical when only out-of-scope documents
  change, so nothing about hidden data can be inferred from them.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from typing import Any

import pytest
from fastapi.testclient import TestClient
from week07_support import (
    CONFLICT_QUERY,
    DISPUTE_QUERY,
    MORTGAGE_QUERY,
    TELLER_A,
    WIRE_QUERY,
    Scripted,
    answer_reply,
    answer_service,
    cid,
    context,
    dense_service,
    reply_step,
    run,
)

from agentic_ai_lab.rag.access import visible_chunks
from agentic_ai_lab.rag.answer import PipelineConfig
from agentic_ai_lab.rag.context import pack_context
from agentic_ai_lab.rag.embeddings import FixedVectorEmbedder
from agentic_ai_lab.rag.hybrid import HybridRetriever
from agentic_ai_lab.rag.ingestion import DocumentIndex
from agentic_ai_lab.rag.lexical import bm25_search
from agentic_ai_lab.rag.reranking import FixtureReranker, rerank
from agentic_ai_lab.rag.retrieval import load_policy_index

P = r"(?P<principal>[a-z][a-z0-9-]*)"
FORMATS = [
    re.compile(rf"^access principal={P} visible_chunks=\d+$"),
    re.compile(
        rf"^retrieve principal={P} outcome=(ok|no_evidence|backend_inconsistent|backend_error)"
        r" hits=\d+$"
    ),
    re.compile(
        rf"^bm25 principal={P} outcome=(ok|no_evidence|sparse_failed|sparse_inconsistent)"
        r" hits=\d+$"
    ),
    re.compile(
        rf"^hybrid principal={P} outcome=(ok|no_evidence|stale_index|dense_unavailable|"
        r"dense_inconsistent) candidates=\d+$"
    ),
    re.compile(rf"^rerank principal={P} outcome=[a-z_]+ pool=\d+$"),
    re.compile(
        rf"^context principal={P} outcome=(ok|empty|unknown_candidate|text_mismatch)"
        r" excerpts=\d+$"
    ),
    re.compile(
        rf"^answer principal={P} outcome=(answered|abstained|stale_index|provider_error)"
        r" reason=[a-z_]+ citations=\d+$"
    ),
    re.compile(rf"^rewrite principal={P} variants=\d+ outcome=(ok|no_evidence) candidates=\d+$"),
]
FORBIDDEN_WORDS = ("hidden", "denied", "forbidden", "withheld", "total", "corpus")


def _messages(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records]


def _scoped(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [m for m in _messages(caplog) if "principal=" in m]


def _check(caplog: pytest.LogCaptureFixture, index: DocumentIndex) -> list[str]:
    scoped = _scoped(caplog)  # taken first: the lines below log an access record themselves
    messages = _messages(caplog)
    hidden = {c.chunk_id for r in index.records() for c in r.chunks} - {
        c.chunk_id for c in visible_chunks(index, TELLER_A)
    }
    assert scoped, "expected principal-scoped log records"
    for message in messages:
        lowered = message.lower()
        assert not any(word in lowered for word in FORBIDDEN_WORDS), message
        assert not any(chunk_id in message for chunk_id in hidden), message
    for message in scoped:
        match = next((f.match(message) for f in FORMATS if f.match(message)), None)
        assert match is not None, f"unexpected principal-scoped log format: {message}"
        assert match["principal"] == "teller-a"
    return scoped


def _hidden_only_changed(index: DocumentIndex) -> DocumentIndex:
    before = visible_chunks(index, TELLER_A)
    index.block("tenant-a", "policy-04")
    index.delete("tenant-b", "policy-01")
    index.block("tenant-b", "policy-02")
    assert visible_chunks(index, TELLER_A) == before
    return index


def _all_paths(index: DocumentIndex, fixed: FixedVectorEmbedder) -> None:
    """Every Week 07 path for teller-a, including no-evidence and rejected outcomes."""
    for query in (DISPUTE_QUERY, WIRE_QUERY, MORTGAGE_QUERY, "limit of 10,000.00"):
        bm25_search(index, TELLER_A, query)
    retriever = HybridRetriever(dense_service(index, fixed))
    reranker = FixtureReranker.from_fixture()
    for query in (DISPUTE_QUERY, WIRE_QUERY, MORTGAGE_QUERY):
        scoped = retriever.retrieve_scoped(query, TELLER_A)
        rerank(scoped, query, reranker, pool_size=3, top_k=3)
        pack_context(
            [c.chunk_id for c in scoped.result.candidates], scoped.chunks, principal_id="teller-a"
        )
    service = answer_service(retriever)
    for query in (DISPUTE_QUERY, WIRE_QUERY, MORTGAGE_QUERY, CONFLICT_QUERY):
        run(service.answer(query, context(TELLER_A), PipelineConfig()))
    invented = answer_reply("60 days.", [(cid("a", "04", 1), "limited to 10,000.00")])
    rejecting = answer_service(retriever, provider_factory=Scripted(reply_step(invented)))
    run(rejecting.answer(DISPUTE_QUERY, context(TELLER_A)))


def test_week07_paths_log_only_scope_safe_records(
    caplog: pytest.LogCaptureFixture, index: DocumentIndex, fixed: FixedVectorEmbedder
) -> None:
    caplog.set_level(logging.DEBUG)
    _all_paths(index, fixed)
    scoped = _check(caplog, index)
    for prefix in ("bm25 ", "hybrid ", "rerank ", "context ", "answer "):
        assert any(m.startswith(prefix) for m in scoped), prefix
    assert any("reason=no_evidence" in m for m in scoped)
    assert any("reason=unknown_citation" in m for m in scoped)
    assert any("reason=model_abstained" in m for m in scoped)


def test_scoped_logs_do_not_change_when_only_hidden_documents_change(
    caplog: pytest.LogCaptureFixture, fixed: FixedVectorEmbedder
) -> None:
    caplog.set_level(logging.DEBUG)
    _all_paths(load_policy_index(), fixed)
    before = _scoped(caplog)
    changed = _hidden_only_changed(load_policy_index())
    caplog.clear()
    _all_paths(changed, fixed)
    after = _check(caplog, changed)
    assert after == before


def test_api_logs_are_scope_safe(
    caplog: pytest.LogCaptureFixture,
    make_client: Callable[..., TestClient],
    index: DocumentIndex,
    fixed: FixedVectorEmbedder,
) -> None:
    caplog.set_level(logging.DEBUG)
    service = answer_service(HybridRetriever(dense_service(index, fixed)))
    client = make_client(answer_service=service)
    for body in ({"query": DISPUTE_QUERY}, {"query": WIRE_QUERY}, {"query": MORTGAGE_QUERY}):
        assert client.post("/answer", json=body).status_code == 200
    index.block("tenant-a", "policy-02")  # stale: a generic 503
    response: Any = client.post("/answer", json={"query": DISPUTE_QUERY})
    assert response.status_code == 503
    assert "tenant-" not in json.dumps(response.json())
    _check(caplog, index)
    assert any(m == "answer unavailable: stage=HybridUnavailableError" for m in _messages(caplog))
