"""D06: opt-in POST /answer, strict requests, trusted context and backward compatibility."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest
from fastapi.testclient import TestClient
from week07_support import (
    API_KEY,
    DISPUTE_QUERY,
    MORTGAGE_QUERY,
    REPO_ROOT,
    WIRE_QUERY,
    Scripted,
    answer_service,
    cid,
)

from agentic_ai_lab.api import main as api_main
from agentic_ai_lab.api import rag_routes
from agentic_ai_lab.models.mock_provider import MockProvider
from agentic_ai_lab.rag.answer import GroundedAnswerService
from agentic_ai_lab.rag.hybrid import HybridRetriever
from agentic_ai_lab.rag.reranking import RerankScore

Factory = Callable[..., TestClient]
WEEK02_OPENAPI = REPO_ROOT / "docs" / "openapi-week02.json"


def _post(client: TestClient, body: Any, **kwargs: Any) -> Any:
    return client.post("/answer", json=body, **kwargs)


# --- opt-in and backward compatibility ---------------------------------------------------


def test_the_default_app_has_no_answer_route(make_client: Factory) -> None:
    client = make_client()
    assert _post(client, {"query": DISPUTE_QUERY}).status_code == 404
    paths = set(client.get("/openapi.json").json()["paths"])
    assert "/answer" not in paths and "/retrieve" not in paths
    committed = json.loads(WEEK02_OPENAPI.read_text(encoding="utf-8"))
    assert paths == set(committed["paths"])


def test_the_module_level_app_is_unchanged() -> None:
    paths = set(api_main.app.openapi()["paths"])
    assert "/explain" in paths and "/answer" not in paths and "/retrieve" not in paths


def test_enabling_answer_does_not_enable_retrieve(
    make_client: Factory, answers: GroundedAnswerService
) -> None:
    client = make_client(answer_service=answers)
    assert client.post("/retrieve", json={"query": DISPUTE_QUERY}).status_code == 404
    assert _post(client, {"query": DISPUTE_QUERY}).status_code == 200


def test_retrieve_and_earlier_routes_keep_working(
    make_client: Factory, answers: GroundedAnswerService
) -> None:
    client = make_client(
        answer_service=answers, retrieval_service=answers.retriever.dense, enable_explain=True
    )
    retrieved = client.post("/retrieve", json={"query": DISPUTE_QUERY}).json()["data"]
    assert retrieved["metric"] == "cosine" and retrieved["hits"][0]["chunk_id"] == cid("a", "01", 2)
    assert client.get("/health").status_code == 200
    assert client.get("/transactions/T-1", headers={"X-API-Key": API_KEY}).status_code == 404
    assert client.post("/explain", json={"case_id": "missing-case"}).status_code in (404, 422)
    paths = set(client.get("/openapi.json").json()["paths"])
    assert {"/answer", "/retrieve", "/explain", "/health"} <= paths


def test_enable_answer_loads_the_committed_fixtures(make_client: Factory) -> None:
    client = make_client(enable_answer=True)
    body = _post(client, {"query": DISPUTE_QUERY}).json()["data"]
    assert body["abstained"] is False and body["citations"][0]["chunk_id"] == cid("a", "01", 2)


# --- happy, abstain and strict requests ------------------------------------------------------


def test_a_grounded_answer(make_client: Factory, answers: GroundedAnswerService) -> None:
    response = _post(make_client(answer_service=answers), {"query": DISPUTE_QUERY})
    assert response.status_code == 200
    data = response.json()["data"]
    assert data["abstained"] is False and data["reason"] is None
    assert data["citations"] == [
        {
            "chunk_id": cid("a", "01", 2),
            "source_id": "synthetic://tenant-a/policy-01/v1",
            "source_locator": "synthetic://tenant-a/policy-01/v1#section-3",
            "quote": "within 60 calendar days of the statement date on which it first appears",
        }
    ]
    assert data["retrieval"]["mode"] == "hybrid_rerank"
    assert data["retrieval"]["reranker_mode"] == "simulated"
    assert data["retrieval"]["real_reranker_model"] is False
    assert data["generation"]["mode"] == "scripted_mock"
    assert data["generation"]["schema_version"] == "grounded-answer-v1"
    assert data["context"]["budget_unit"] == "characters"
    assert "text" not in json.dumps(data["context"])


def test_no_evidence_is_a_200_abstention(
    make_client: Factory, answers: GroundedAnswerService
) -> None:
    data = _post(make_client(answer_service=answers), {"query": MORTGAGE_QUERY}).json()["data"]
    assert data["abstained"] is True and data["reason"] == "no_evidence"
    assert data["answer"] == "" and data["citations"] == []


@pytest.mark.parametrize(
    "body",
    [
        {"query": DISPUTE_QUERY, "tenant_id": "tenant-b"},
        {"query": DISPUTE_QUERY, "principal_id": "payments-a"},
        {"query": DISPUTE_QUERY, "access_labels": ["restricted"]},
        {"query": DISPUTE_QUERY, "allowed_chunk_ids": [cid("a", "04", 1)]},
        {"query": DISPUTE_QUERY, "model": "claude"},
        {"query": DISPUTE_QUERY, "provider": "live"},
        {"query": DISPUTE_QUERY, "evidence": ["x"]},
        {"query": DISPUTE_QUERY, "citations": []},
        {"query": "   "},
        {"query": ""},
        {"query": "x" * 501},
        {"query": DISPUTE_QUERY, "top_k": 6},
        {"query": DISPUTE_QUERY, "top_k": 0},
        {"query": DISPUTE_QUERY, "top_k": "3"},
        {"query": 42},
        {},
        [],
    ],
)
def test_strict_request_validation(
    make_client: Factory, answers: GroundedAnswerService, body: Any
) -> None:
    response = _post(make_client(answer_service=answers), body)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_headers_and_query_strings_cannot_change_the_scope(
    make_client: Factory, answers: GroundedAnswerService
) -> None:
    client = make_client(answer_service=answers)
    response = client.post(
        "/answer?principal=payments-a&tenant_id=tenant-a",
        json={"query": WIRE_QUERY},
        headers={"X-Principal": "payments-a", "X-Tenant-Id": "tenant-a", "X-API-Key": API_KEY},
    )
    data = response.json()["data"]
    assert data["abstained"] is True
    assert not any(
        i.startswith("tenant-a/policy-04/") for i in data["context"]["excerpt_chunk_ids"]
    )
    assert not any(
        i.startswith("tenant-a/policy-04/") for i in data["retrieval"]["candidate_chunk_ids"]
    )


def test_the_server_principal_decides(make_client: Factory, answers: GroundedAnswerService) -> None:
    payments = make_client(answer_service=answers, retrieve_principal="payments-a")
    data = _post(payments, {"query": WIRE_QUERY}).json()["data"]
    assert data["abstained"] is False
    assert {c["source_id"] for c in data["citations"]} == {"synthetic://tenant-a/policy-04/v1"}
    for principal in (None, "unknown-principal"):
        client = make_client(answer_service=answers, retrieve_principal=principal)
        response = _post(client, {"query": DISPUTE_QUERY})
        assert response.status_code == 403
        assert response.json()["error"]["code"] == "retrieval_scope_denied"


def test_top_k_is_a_bounded_non_security_option(
    make_client: Factory, answers: GroundedAnswerService
) -> None:
    data = _post(make_client(answer_service=answers), {"query": DISPUTE_QUERY, "top_k": 1})
    assert data.json()["data"]["retrieval"]["selected_chunk_ids"] == [cid("a", "01", 2)]


# --- errors use the existing envelopes --------------------------------------------------------


def _generic_503(response: Any) -> None:
    assert response.status_code == 503
    body = response.json()
    assert body["error"]["code"] == "retrieval_unavailable"
    assert body["error"]["message"] == "the retrieval index is not available"
    assert "tenant-" not in json.dumps(body)


def test_broken_fixtures_give_a_503(make_client: Factory, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rag_routes, "build_fixture_service", _raise)
    client = make_client(enable_answer=True)
    _generic_503(_post(client, {"query": DISPUTE_QUERY}))
    assert client.get("/health").status_code == 200


def _raise(*args: Any, **kwargs: Any) -> Any:
    raise OSError("fixture detail")


def test_a_stale_index_gives_a_503(make_client: Factory, answers: GroundedAnswerService) -> None:
    client = make_client(answer_service=answers)
    answers.retriever.index.block("tenant-a", "policy-02")
    _generic_503(_post(client, {"query": DISPUTE_QUERY}))


def test_invalid_reranker_output_gives_a_503(make_client: Factory, hybrid: HybridRetriever) -> None:
    class Duplicating:
        name = "broken"
        mode = "simulated"
        score_range = (0.0, 1.0)

        def score(self, query: str, pool: Any) -> Any:
            first = RerankScore(pool[0].chunk_id, pool[0].content_hash, 0.5)
            return [first] * len(pool)

    service = answer_service(hybrid, reranker=Duplicating())
    _generic_503(_post(make_client(answer_service=service), {"query": DISPUTE_QUERY}))


def test_a_source_changed_during_generation_gives_a_503(
    make_client: Factory, hybrid: HybridRetriever
) -> None:
    class Mutating(MockProvider):
        async def generate(self, request: Any) -> Any:
            hybrid.index.delete("tenant-a", "policy-01")
            return await super().generate(request)

    service = answer_service(hybrid, provider_factory=lambda scenario: Mutating(scenario))
    _generic_503(_post(make_client(answer_service=service), {"query": DISPUTE_QUERY}))


@pytest.mark.parametrize(
    ("code", "status", "error_code"),
    [
        ("unavailable", 503, "llm_unavailable"),
        ("timeout", 504, "llm_timeout"),
        ("bad_response", 502, "llm_bad_response"),
        ("auth", 502, "llm_provider_error"),
    ],
)
def test_provider_failures_use_the_week04_mapping(
    make_client: Factory, hybrid: HybridRetriever, code: str, status: int, error_code: str
) -> None:
    steps = [{"kind": "error", "code": code, "retryable": False}]
    service = answer_service(hybrid, provider_factory=Scripted(*steps))
    response = _post(make_client(answer_service=service), {"query": DISPUTE_QUERY})
    assert response.status_code == status and response.json()["error"]["code"] == error_code


def test_invalid_model_output_is_a_safe_abstention(
    make_client: Factory, hybrid: HybridRetriever
) -> None:
    invented = {
        "abstained": False,
        "answer": "60 calendar days.",
        "citations": [{"chunk_id": cid("a", "04", 1), "quote": "limited to 10,000.00"}],
    }
    step = {
        "kind": "result",
        "content": [{"type": "text", "text": json.dumps(invented)}],
        "stop_reason": "complete",
        "usage": {"input_tokens": None, "output_tokens": None, "source": "mock"},
    }
    service = answer_service(hybrid, provider_factory=Scripted(step))
    response = _post(make_client(answer_service=service), {"query": DISPUTE_QUERY})
    data = response.json()["data"]
    assert response.status_code == 200
    assert data["abstained"] is True and data["reason"] == "unknown_citation"
    assert data["answer"] == "" and data["citations"] == []
    assert cid("a", "04", 1) not in json.dumps(data)
