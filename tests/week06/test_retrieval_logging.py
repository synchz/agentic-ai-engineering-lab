"""D04 (T01): principal-scoped logs never carry statistics about chunks outside the scope.

Every retrieval path that runs for one principal (dense retrieval, the Week 05 lexical
baseline and each no-evidence outcome) logs only what that principal may see. These tests
capture every log record at DEBUG level and check three things:

- no record mentions hidden or denied chunks at all,
- each principal-scoped record has exactly the expected fields, and
- the principal-scoped records stay byte-identical when only out-of-scope documents change,
  so no count, ID or other statistic about hidden data can be inferred from them.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable

import pytest
from fastapi.testclient import TestClient
from week06_support import (
    DISPUTE_QUERY,
    PAYMENTS_A,
    STAFF_QUERY,
    TELLER_A,
    TELLER_C,
    UNMAPPED_QUERY,
    WIRE_QUERY,
)

from agentic_ai_lab.rag.access import AccessScope, visible_chunks
from agentic_ai_lab.rag.embeddings import FixedVectorEmbedder
from agentic_ai_lab.rag.ingestion import DocumentIndex
from agentic_ai_lab.rag.retrieval import RetrievalService, lexical_search, load_policy_index
from agentic_ai_lab.rag.vector_store import InMemoryVectorStore

ACCESS_LINE = re.compile(r"^access principal=(?P<principal>[a-z][a-z0-9-]*) visible_chunks=\d+$")
RETRIEVE_LINE = re.compile(
    r"^retrieve principal=(?P<principal>[a-z][a-z0-9-]*) "
    r"outcome=(ok|no_evidence|backend_inconsistent|backend_error) hits=\d+$"
)
FORBIDDEN_WORDS = ("hidden", "denied", "forbidden", "withheld", "total", "corpus")


def _scoped(caplog: pytest.LogCaptureFixture) -> list[str]:
    """Every captured message that is bound to a principal."""
    return [r.getMessage() for r in caplog.records if "principal=" in r.getMessage()]


def _assert_scoped_only(caplog: pytest.LogCaptureFixture, scope: AccessScope) -> list[str]:
    messages = _scoped(caplog)
    assert messages, "expected principal-scoped log records"
    for message in (r.getMessage() for r in caplog.records):
        lowered = message.lower()
        assert not any(word in lowered for word in FORBIDDEN_WORDS), message
    for message in messages:
        match = ACCESS_LINE.match(message) or RETRIEVE_LINE.match(message)
        assert match is not None, f"unexpected principal-scoped log format: {message}"
        assert match["principal"] == scope.principal_id
    return messages


def _hidden_only_changed(index: DocumentIndex) -> DocumentIndex:
    """Remove documents teller-a can never see: tenant-a's restricted playbook and two
    tenant-b documents. Nothing inside teller-a's scope changes."""
    before = visible_chunks(index, TELLER_A)
    index.block("tenant-a", "policy-04")
    index.delete("tenant-b", "policy-01")
    index.block("tenant-b", "policy-02")
    assert visible_chunks(index, TELLER_A) == before
    return index


def _service(index: DocumentIndex, fixed: FixedVectorEmbedder) -> RetrievalService:
    service = RetrievalService(index, InMemoryVectorStore(fixed.spec), fixed)
    service.sync()
    return service


def test_visible_chunks_logs_only_the_visible_count(
    index: DocumentIndex, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    visible = visible_chunks(index, TELLER_A)
    messages = _assert_scoped_only(caplog, TELLER_A)
    assert messages == [f"access principal=teller-a visible_chunks={len(visible)}"]


@pytest.mark.parametrize(
    ("query", "scope", "status"),
    [
        (DISPUTE_QUERY, TELLER_A, "ok"),
        (STAFF_QUERY, PAYMENTS_A, "ok"),
        (WIRE_QUERY, TELLER_A, "no_evidence"),  # the matching document is restricted
        (UNMAPPED_QUERY, TELLER_A, "no_evidence"),  # below the threshold everywhere
        (DISPUTE_QUERY, TELLER_C, "no_evidence"),  # an empty allowlist: no search at all
    ],
)
def test_dense_retrieval_logs_have_no_hidden_chunk_statistics(
    index: DocumentIndex,
    fixed: FixedVectorEmbedder,
    caplog: pytest.LogCaptureFixture,
    query: str,
    scope: AccessScope,
    status: str,
) -> None:
    service = _service(index, fixed)
    caplog.set_level(logging.DEBUG)
    result = service.retrieve(query, scope)
    assert result.status == status
    messages = _assert_scoped_only(caplog, scope)
    assert messages[-1].startswith(f"retrieve principal={scope.principal_id} outcome={status} ")


@pytest.mark.parametrize(
    ("query", "scope", "expect_hits"),
    [
        (DISPUTE_QUERY, TELLER_A, True),
        ("zebra quartz", TELLER_A, False),  # no shared term: lexical no evidence
        (DISPUTE_QUERY, TELLER_C, False),  # nothing visible at all
    ],
)
def test_lexical_retrieval_logs_have_no_hidden_chunk_statistics(
    index: DocumentIndex,
    caplog: pytest.LogCaptureFixture,
    query: str,
    scope: AccessScope,
    expect_hits: bool,
) -> None:
    caplog.set_level(logging.DEBUG)
    hits = lexical_search(index, scope, query)
    assert bool(hits) is expect_hits
    _assert_scoped_only(caplog, scope)


@pytest.mark.parametrize(
    "query",
    [DISPUTE_QUERY, WIRE_QUERY, UNMAPPED_QUERY],
    ids=["dense-ok", "dense-restricted-no-evidence", "dense-unmapped-no-evidence"],
)
def test_dense_logs_do_not_change_when_only_hidden_documents_change(
    fixed: FixedVectorEmbedder,
    index: DocumentIndex,
    caplog: pytest.LogCaptureFixture,
    query: str,
) -> None:
    full = _service(index, fixed)
    caplog.set_level(logging.DEBUG)
    full_result = full.retrieve(query, TELLER_A)
    full_logs = _scoped(caplog)
    caplog.clear()

    reduced = _service(_hidden_only_changed(load_policy_index()), fixed)
    caplog.clear()
    reduced_result = reduced.retrieve(query, TELLER_A)
    assert reduced_result == full_result
    assert _scoped(caplog) == full_logs


@pytest.mark.parametrize("query", [DISPUTE_QUERY, "zebra quartz"])
def test_lexical_logs_do_not_change_when_only_hidden_documents_change(
    index: DocumentIndex, caplog: pytest.LogCaptureFixture, query: str
) -> None:
    caplog.set_level(logging.DEBUG)
    full_hits = lexical_search(index, TELLER_A, query)
    full_logs = _scoped(caplog)
    caplog.clear()
    reduced = _hidden_only_changed(load_policy_index())
    caplog.clear()
    assert lexical_search(reduced, TELLER_A, query) == full_hits
    assert _scoped(caplog) == full_logs


def test_api_no_evidence_logs_have_no_hidden_chunk_statistics(
    make_client: Callable[..., TestClient],
    service: RetrievalService,
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = make_client(retrieval_service=service)
    caplog.set_level(logging.DEBUG)
    response = client.post("/retrieve", json={"query": WIRE_QUERY})
    assert response.status_code == 200
    assert response.json()["data"]["status"] == "no_evidence"
    _assert_scoped_only(caplog, TELLER_A)
