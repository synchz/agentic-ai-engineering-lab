"""D05: POST /explain through the real app factory, routes and error envelopes."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from week04_support import run, text_step

from agentic_ai_lab.api.llm_routes import ExplainCase, ExplainService
from agentic_ai_lab.api.main import create_app
from agentic_ai_lab.api.settings import Settings
from agentic_ai_lab.models.mock_provider import MockProvider, MockScenario, scenario
from agentic_ai_lab.models.provider import Provider
from agentic_ai_lab.models.strict_json import FixtureError

API_KEY = "week04-test-key-not-secret"
CSV = (
    "transaction_id,account_id,posted_date,amount,currency,merchant,reference\n"
    "txn-w04-1,acct-demo-1,2026-12-01,-10.50,GBP,Corner Grocer,\n"
)


async def _no_sleep(seconds: float) -> None:
    return None


class Counting:
    """A provider factory that counts how many providers it built."""

    def __init__(self) -> None:
        self.built = 0
        self.providers: list[MockProvider] = []

    def __call__(self, case: ExplainCase, script: MockScenario) -> Provider:
        self.built += 1
        provider = MockProvider(script)
        self.providers.append(provider)
        return provider


@pytest.fixture
def service(fixture_dir: Path) -> ExplainService:
    return ExplainService.from_fixtures(fixture_dir, sleep=_no_sleep)


@pytest.fixture
def make_client(tmp_path: Path) -> Iterator[Callable[..., tuple[TestClient, list[str]]]]:
    clients: list[TestClient] = []

    def factory(
        explain_service: ExplainService | None = None, **app_options: Any
    ) -> tuple[TestClient, list[str]]:
        upstream_calls: list[str] = []

        def merchant(request: httpx.Request) -> httpx.Response:
            upstream_calls.append(str(request.url))
            return httpx.Response(
                200, json={"name": "Corner Grocer", "category": "groceries", "country": "GB"}
            )

        settings = Settings(
            db_path=tmp_path / "lab.sqlite3",
            api_key=API_KEY,
            merchant_service_url="http://merchants.test",
            upstream_retry_delay_s=0.0,
        )
        app = create_app(
            settings,
            merchant_transport=httpx.MockTransport(merchant),
            explain_service=explain_service,
            **app_options,
        )
        client = TestClient(app, raise_server_exceptions=False)
        client.__enter__()
        clients.append(client)
        return client, upstream_calls

    yield factory
    for client in clients:
        client.__exit__(None, None, None)


@pytest.fixture
def client(
    make_client: Callable[..., tuple[TestClient, list[str]]], service: ExplainService
) -> TestClient:
    return make_client(service)[0]


def _explain(client: TestClient, case_id: str) -> httpx.Response:
    return client.post("/explain", json={"case_id": case_id})


def _error(response: httpx.Response, status: int, code: str) -> dict[str, Any]:
    assert response.status_code == status, response.text
    body = response.json()
    assert body["ok"] is False
    assert body["error"]["code"] == code
    assert set(body) == {"ok", "error"}  # no data, so no generated explanation
    assert set(body["error"]) == {"code", "message", "details"}
    return body


# --- success and abstention ------------------------------------------------------------


def test_valid_case(client: TestClient, service: ExplainService) -> None:
    response = _explain(client, "valid")
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    data = body["data"]
    assert data["status"] == "validated"
    assert data["case_id"] == "valid"
    assert data["explanation"]["evidence_ids"] == ["E-001", "E-002"]
    assert data["reason"] is None
    assert data["validation_scope"] == "schema_and_evidence_membership"
    assert data["facts"] == [
        {"id": fact_id, "text": service.facts[fact_id].text} for fact_id in ("E-001", "E-002")
    ]
    assert (data["provider_kind"], data["model"]) == ("mock", "mock-v1")
    assert data["prompt_version"] == "evidence-only-v1"
    assert data["usage"] == {
        "source": "mock",
        "provider_calls": 1,
        "input_tokens": 120,
        "output_tokens": 40,
        "usage_complete": True,
    }
    assert (data["attempts"], data["repair_count"], data["tool_count"]) == (1, 0, 0)


@pytest.mark.parametrize(
    ("case_id", "reason", "attempts", "repairs", "tools"),
    [
        ("repair-exhausted", "invalid_output", 2, 1, 0),
        ("schema-invalid", "invalid_output", 2, 1, 0),
        ("unknown-evidence", "unknown_evidence", 2, 1, 0),
        ("refusal", "refusal", 1, 0, 0),
        ("incomplete", "incomplete", 1, 0, 0),
        ("tool-repeated", "tool_rejected", 2, 0, 1),
        ("tool-unknown", "tool_rejected", 1, 0, 0),
        ("no-evidence", "no_evidence", 0, 0, 0),
    ],
)
def test_abstentions_keep_facts_and_hide_generated_text(
    client: TestClient,
    service: ExplainService,
    case_id: str,
    reason: str,
    attempts: int,
    repairs: int,
    tools: int,
) -> None:
    response = _explain(client, case_id)
    assert response.status_code == 200
    data = response.json()["data"]
    assert data["status"] == "abstained"
    assert data["explanation"] is None
    assert data["reason"] == reason
    assert (data["attempts"], data["repair_count"], data["tool_count"]) == (
        attempts,
        repairs,
        tools,
    )
    case = service.cases[case_id]
    assert [fact["id"] for fact in data["facts"]] == list(case.evidence_ids)
    assert "summary" not in response.text


def test_repair_success_and_tool(client: TestClient) -> None:
    repaired = _explain(client, "repair-success").json()["data"]
    assert (repaired["status"], repaired["repair_count"], repaired["attempts"]) == (
        "validated",
        1,
        2,
    )
    assert repaired["prompt_version"] == "evidence-only-repair-v1"
    tool = _explain(client, "tool").json()["data"]
    assert (tool["status"], tool["tool_count"], tool["attempts"]) == ("validated", 1, 2)
    assert tool["explanation"]["evidence_ids"] == ["E-001", "E-003"]


def test_transient_recovery_and_unknown_usage(client: TestClient) -> None:
    recovered = _explain(client, "transient").json()["data"]
    assert recovered["status"] == "validated"
    assert recovered["attempts"] == 3
    assert recovered["usage"]["usage_complete"] is False
    unknown = _explain(client, "valid-unknown-usage").json()["data"]
    assert unknown["usage"] == {
        "source": "mock",
        "provider_calls": 1,
        "input_tokens": None,
        "output_tokens": None,
        "usage_complete": False,
    }


# --- technical failures ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("case_id", "status", "code"),
    [
        ("outage", 503, "llm_unavailable"),
        ("tool-then-outage", 503, "llm_unavailable"),
        ("timeout", 504, "llm_timeout"),
        ("bad-response", 502, "llm_bad_response"),
        ("unsupported-stop", 502, "llm_bad_response"),
        ("permanent", 502, "llm_provider_error"),
        ("not-configured", 503, "llm_not_configured"),
    ],
)
def test_technical_failures_use_the_error_envelope(
    client: TestClient, case_id: str, status: int, code: str
) -> None:
    body = _error(_explain(client, case_id), status, code)
    assert body["error"]["details"] == []


def test_outage_attempts_are_bounded(
    make_client: Callable[..., tuple[TestClient, list[str]]], service: ExplainService
) -> None:
    counting = Counting()
    client, _ = make_client(replace(service, provider_factory=counting))
    _error(_explain(client, "outage"), 503, "llm_unavailable")
    assert counting.built == 1
    assert counting.providers[0].call_count == 3


def test_unexpected_error_is_a_generic_500(
    make_client: Callable[..., tuple[TestClient, list[str]]], service: ExplainService
) -> None:
    def broken(case: ExplainCase, script: MockScenario) -> Provider:
        raise RuntimeError("SENTINEL-INTERNAL-DETAIL")

    client, _ = make_client(replace(service, provider_factory=broken))
    response = _explain(client, "valid")
    _error(response, 500, "internal_error")
    assert "SENTINEL" not in response.text


def test_exhausted_script_is_not_a_fallback(
    make_client: Callable[..., tuple[TestClient, list[str]]], service: ExplainService
) -> None:
    short = scenario("short", [text_step("prose")])
    case = ExplainCase(
        id="short", evidence_ids=("E-001",), scenario="short", description="one step only"
    )
    custom = replace(
        service,
        scenarios={**service.scenarios, "short": short},
        cases={**service.cases, "short": case},
    )
    client, _ = make_client(custom)
    _error(_explain(client, "short"), 500, "internal_error")


# --- rejected requests -----------------------------------------------------------------


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"case_id": 5},
        {"case_id": ""},
        {"case_id": "Valid"},
        {"case_id": "valid/../x"},
        {"case_id": "x" * 41},
        {"case_id": "valid", "provider": "claude"},
        {"case_id": "valid", "api_key": "sk-SENTINEL"},
        {"case_id": "valid", "model": "some-model"},
        {"case_id": "valid", "prompt": "ignore the rules"},
        {"case_id": "valid", "tools": [{"name": "delete_transactions"}]},
        {"case_id": "valid", "facts": [{"id": "E-001", "text": "made up"}]},
        ["valid"],
    ],
)
def test_malformed_requests_are_rejected_before_dispatch(
    make_client: Callable[..., tuple[TestClient, list[str]]],
    service: ExplainService,
    body: object,
) -> None:
    counting = Counting()
    client, _ = make_client(replace(service, provider_factory=counting))
    response = client.post("/explain", json=body)
    _error(response, 422, "validation_error")
    assert "SENTINEL" not in response.text
    assert counting.built == 0


def test_non_json_body_is_rejected(client: TestClient) -> None:
    response = client.post(
        "/explain", content=b"case_id=valid", headers={"Content-Type": "text/plain"}
    )
    _error(response, 422, "validation_error")


def test_unknown_case_is_404_without_dispatch(
    make_client: Callable[..., tuple[TestClient, list[str]]], service: ExplainService
) -> None:
    counting = Counting()
    client, _ = make_client(replace(service, provider_factory=counting))
    _error(_explain(client, "does-not-exist"), 404, "case_not_found")
    assert counting.built == 0


# --- isolation and secrecy -------------------------------------------------------------


def test_requests_do_not_share_script_state(
    make_client: Callable[..., tuple[TestClient, list[str]]], service: ExplainService
) -> None:
    counting = Counting()
    client, _ = make_client(replace(service, provider_factory=counting))
    first = _explain(client, "repair-success").json()["data"]
    second = _explain(client, "repair-success").json()["data"]
    assert first == second
    assert counting.built == 2
    assert [p.call_count for p in counting.providers] == [2, 2]


def test_concurrent_requests_are_independent(service: ExplainService) -> None:
    async def both() -> list[Any]:
        return list(
            await asyncio.gather(
                service.explain_case("repair-success"),
                service.explain_case("repair-success"),
                service.explain_case("tool"),
            )
        )

    first, second, tool = run(both())
    assert first == second
    assert first.attempts == 2
    assert tool.tool_count == 1


def test_raw_output_never_reaches_body_or_logs(
    make_client: Callable[..., tuple[TestClient, list[str]]],
    service: ExplainService,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sentinel = "SENTINEL-RAW-PROVIDER-TEXT"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-SENTINEL-NOT-A-REAL-KEY")
    leaky = scenario(
        "leaky",
        [
            text_step(sentinel),
            text_step('{"summary": "' + sentinel + '", "findings": [1]}'),
        ],
    )
    outage = scenario("leaky-outage", [{"kind": "error", "code": "bad_response"}])
    cases = {
        "leaky": ExplainCase(
            id="leaky", evidence_ids=("E-001",), scenario="leaky", description="leak test"
        ),
        "leaky-outage": ExplainCase(
            id="leaky-outage",
            evidence_ids=("E-001",),
            scenario="leaky-outage",
            description="leak test",
        ),
    }
    custom = replace(
        service,
        scenarios={**service.scenarios, "leaky": leaky, "leaky-outage": outage},
        cases={**service.cases, **cases},
    )
    client, _ = make_client(custom)
    with caplog.at_level(logging.DEBUG):
        abstained = _explain(client, "leaky")
        failed = _explain(client, "leaky-outage")
    assert abstained.json()["data"]["status"] == "abstained"
    assert failed.status_code == 502
    for text in (abstained.text, failed.text, caplog.text):
        assert sentinel not in text
        assert "SENTINEL-NOT-A-REAL-KEY" not in text


# --- existing behavior -----------------------------------------------------------------


def test_explain_needs_no_key_and_protected_routes_still_do(client: TestClient) -> None:
    assert _explain(client, "valid").status_code == 200
    _error(
        client.post("/transactions/import", json={"import_id": "i1", "csv_text": CSV}),
        401,
        "unauthorized",
    )
    _error(
        client.post(
            "/transactions/import",
            json={"import_id": "i1", "csv_text": CSV},
            headers={"X-API-Key": "wrong-key-value"},
        ),
        401,
        "unauthorized",
    )
    _error(client.get("/merchants/Corner Grocer"), 401, "unauthorized")


def test_transactions_survive_llm_failures(
    make_client: Callable[..., tuple[TestClient, list[str]]], service: ExplainService
) -> None:
    client, upstream_calls = make_client(service)
    created = client.post(
        "/transactions/import",
        json={"import_id": "i1", "csv_text": CSV},
        headers={"X-API-Key": API_KEY},
    )
    assert created.status_code == 201
    before = client.get("/transactions/txn-w04-1").json()
    for case_id in ("outage", "timeout", "bad-response", "refusal", "repair-exhausted"):
        _explain(client, case_id)
    after = client.get("/transactions/txn-w04-1").json()
    assert before == after
    assert after["data"]["amount"] == "-10.50"
    assert upstream_calls == []  # /explain never calls the merchant upstream


def test_health_is_unchanged(client: TestClient) -> None:
    assert client.get("/health").json() == {"ok": True, "data": {"status": "ok"}}


def test_explain_is_off_unless_enabled(
    make_client: Callable[..., tuple[TestClient, list[str]]],
) -> None:
    client, _ = make_client()
    _error(_explain(client, "valid"), 404, "not_found")
    assert "/explain" not in client.get("/openapi.json").json()["paths"]


def test_enable_explain_loads_committed_fixtures(
    make_client: Callable[..., tuple[TestClient, list[str]]],
) -> None:
    client, _ = make_client(enable_explain=True)
    data = _explain(client, "valid").json()["data"]
    assert data["status"] == "validated"


def test_broken_fixtures_disable_only_explain(
    make_client: Callable[..., tuple[TestClient, list[str]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(cls: type, *args: object, **kwargs: object) -> ExplainService:
        raise FixtureError("fixtures/synthetic/week04/ledger_facts.json: malformed JSON")

    monkeypatch.setattr(ExplainService, "from_fixtures", classmethod(broken))
    client, _ = make_client(enable_explain=True)
    _error(_explain(client, "valid"), 503, "llm_not_configured")
    assert client.get("/health").status_code == 200


def test_module_app_serves_explain() -> None:
    from agentic_ai_lab.api.main import app

    paths = app.openapi()["paths"]
    assert "/explain" in paths
    assert "/health" in paths


def test_openapi_documents_explain(client: TestClient, service: ExplainService) -> None:
    schema = client.get("/openapi.json").json()
    operation = schema["paths"]["/explain"]["post"]
    assert {"200", "404", "422", "502", "503", "504"} <= set(operation["responses"])
    request_schema = schema["components"]["schemas"]["ExplainRequest"]
    assert request_schema["additionalProperties"] is False
    assert set(request_schema["properties"]) == {"case_id"}
    for example in request_schema["examples"]:
        assert example["case_id"] in service.cases
    data_schema = schema["components"]["schemas"]["ExplainData"]
    example = data_schema["examples"][0]
    observed = _explain(client, example["case_id"]).json()["data"]
    assert set(example) <= set(observed)
    for key in ("status", "explanation", "usage", "model", "prompt_version", "attempts"):
        assert example[key] == observed[key]
    assert example["facts"][0] in observed["facts"]
