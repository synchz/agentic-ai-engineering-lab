from __future__ import annotations

import logging
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest
from conftest import ClientFactory
from fastapi.testclient import TestClient
from week02_support import AUTH, TEST_KEY, csv_row, csv_text, make_settings

from agentic_ai_lab.api.main import create_app
from agentic_ai_lab.api.repository import RepositoryError, StoredImport
from agentic_ai_lab.api.routes import REPLAY_HEADER, get_repository
from agentic_ai_lab.api.schemas import TRANSACTION_ID_MAX_LENGTH
from agentic_ai_lab.api.settings import Settings, SettingsError
from agentic_ai_lab.foundations.models import Transaction

VALID = csv_text(csv_row("txn-1", "10.50"), csv_row("txn-2", "-3.25"))


def post_import(
    client: TestClient, import_id: str, text: str, headers: dict[str, str] | None = None
) -> httpx.Response:
    return client.post(
        "/transactions/import",
        json={"import_id": import_id, "csv_text": text},
        headers=AUTH if headers is None else headers,
    )


def assert_error(response: httpx.Response, status: int, code: str) -> dict[str, Any]:
    assert response.status_code == status, response.text
    body = response.json()
    assert body["ok"] is False
    assert body["error"]["code"] == code
    assert isinstance(body["error"]["message"], str)
    assert isinstance(body["error"]["details"], list)
    return body


def count_rows(db_path: Path, table: str) -> int:
    with sqlite3.connect(db_path) as connection:
        (count,) = connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
    return int(count)


# schema and health


def test_openapi_lists_routes(client: TestClient) -> None:
    response = client.get("/openapi.json")
    assert response.status_code == 200
    paths = response.json()["paths"]
    assert set(paths) == {
        "/health",
        "/transactions/import",
        "/transactions/{transaction_id}",
        "/merchants/{name}",
    }
    import_responses = paths["/transactions/import"]["post"]["responses"]
    assert {"200", "201", "401", "409", "413", "422", "503"} <= set(import_responses)


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"ok": True, "data": {"status": "ok"}}


def test_unknown_route_uses_error_envelope(client: TestClient) -> None:
    assert_error(client.get("/nope"), 404, "not_found")


# import happy path and idempotency


def test_first_import_created_and_transaction_readable(client: TestClient) -> None:
    response = post_import(client, "imp-1", VALID)
    assert response.status_code == 201
    body = response.json()
    assert body["ok"] is True
    assert body["data"]["import_id"] == "imp-1"
    assert body["data"]["transaction_count"] == 2
    assert body["data"]["transaction_ids"] == ["txn-1", "txn-2"]
    assert len(body["data"]["fingerprint"]) == 64
    assert REPLAY_HEADER not in response.headers

    fetched = client.get("/transactions/txn-2")
    assert fetched.status_code == 200
    assert fetched.json()["data"] == {
        "transaction_id": "txn-2",
        "import_id": "imp-1",
        "account_id": "acct-demo-1",
        "posted_date": "2026-12-01",
        "amount": "-3.25",
        "currency": "GBP",
        "merchant": "Corner Grocer",
        "reference": None,
        "source_row": 2,
    }


def test_identical_retry_returns_200_same_body_no_duplicates(
    client: TestClient, tmp_path: Path
) -> None:
    first = post_import(client, "imp-1", VALID)
    second = post_import(client, "imp-1", VALID)
    assert first.status_code == 201
    assert second.status_code == 200
    assert second.json() == first.json()
    assert second.headers[REPLAY_HEADER] == "true"
    assert count_rows(tmp_path / "lab.sqlite3", "transactions") == 2
    assert count_rows(tmp_path / "lab.sqlite3", "imports") == 1


def test_retry_with_crlf_line_endings_is_identical(client: TestClient) -> None:
    assert post_import(client, "imp-1", VALID).status_code == 201
    assert post_import(client, "imp-1", VALID.replace("\n", "\r\n")).status_code == 200


def test_line_endings_inside_quoted_field_are_stored_as_fingerprinted(
    client: TestClient,
) -> None:
    def quoted(newline: str) -> str:
        row = f'txn-1,acct-demo-1,2026-12-01,10.50,GBP,"Corner{newline}Grocer",'
        return csv_text(row)

    first = post_import(client, "imp-1", quoted("\r\n"))
    assert first.status_code == 201
    stored = client.get("/transactions/txn-1").json()["data"]["merchant"]
    assert stored == "Corner\nGrocer"

    # Same fingerprint, so this is a replay, and the stored value matches what it sends.
    replay = post_import(client, "imp-1", quoted("\n"))
    assert replay.status_code == 200
    assert replay.json() == first.json()


def test_same_import_id_different_payload_conflicts(client: TestClient, tmp_path: Path) -> None:
    assert post_import(client, "imp-1", VALID).status_code == 201
    changed = csv_text(csv_row("txn-1", "10.51"), csv_row("txn-2", "-3.25"))
    assert_error(post_import(client, "imp-1", changed), 409, "import_id_conflict")
    assert client.get("/transactions/txn-1").json()["data"]["amount"] == "10.50"


def test_transaction_id_stored_by_other_import_conflicts(
    client: TestClient, tmp_path: Path
) -> None:
    assert post_import(client, "imp-1", VALID).status_code == 201
    clash = csv_text(csv_row("txn-3"), csv_row("txn-2"))
    body = assert_error(post_import(client, "imp-2", clash), 409, "transaction_id_conflict")
    assert body["error"]["details"] == [
        {"row": 2, "field": "transaction_id", "reason": "already stored by another import"}
    ]
    assert count_rows(tmp_path / "lab.sqlite3", "transactions") == 2
    assert_error(client.get("/transactions/txn-3"), 404, "transaction_not_found")


# invalid input


def test_malformed_json_body(client: TestClient) -> None:
    response = client.post(
        "/transactions/import",
        content=b'{"import_id": "imp-1", "csv_text": ',
        headers={**AUTH, "Content-Type": "application/json"},
    )
    assert_error(response, 422, "validation_error")


@pytest.mark.parametrize(
    "payload",
    [
        {"import_id": "imp-1"},
        {"import_id": "imp-1", "csv_text": 42},
        {"import_id": "bad id with spaces", "csv_text": VALID},
        {"import_id": "imp-1", "csv_text": VALID, "path": "/etc/passwd"},
        {"import_id": 7, "csv_text": VALID},
    ],
)
def test_invalid_request_fields(client: TestClient, payload: dict[str, object]) -> None:
    response = client.post("/transactions/import", json=payload, headers=AUTH)
    body = assert_error(response, 422, "validation_error")
    assert body["error"]["details"]
    assert "/etc/passwd" not in response.text


def test_invalid_rows_reject_whole_import(client: TestClient, tmp_path: Path) -> None:
    text = csv_text(
        csv_row("txn-1"),
        csv_row("txn-2", amount="1e3"),
        csv_row("txn-3", posted_date="2026-02-30"),
    )
    response = post_import(client, "imp-1", text)
    body = assert_error(response, 422, "invalid_rows")
    assert [(d["row"], d["field"]) for d in body["error"]["details"]] == [
        (2, "amount"),
        (3, "posted_date"),
    ]
    assert "1e3" not in response.text
    assert count_rows(tmp_path / "lab.sqlite3", "transactions") == 0
    assert_error(client.get("/transactions/txn-1"), 404, "transaction_not_found")


def test_bad_header_rejected(client: TestClient) -> None:
    response = post_import(client, "imp-1", "id,amount\n1,2\n")
    assert_error(response, 422, "invalid_csv")


def test_header_only_rejected(client: TestClient) -> None:
    assert_error(post_import(client, "imp-1", csv_text()), 422, "empty_import")


def test_rejected_import_id_can_be_reused(client: TestClient) -> None:
    bad = csv_text(csv_row("txn-1", amount="x"))
    assert post_import(client, "imp-1", bad).status_code == 422
    assert post_import(client, "imp-1", VALID).status_code == 201


def test_oversized_payload_413(make_client: ClientFactory, tmp_path: Path) -> None:
    client = make_client(max_csv_bytes=200)
    rows = [csv_row(f"txn-{n}") for n in range(10)]
    response = post_import(client, "imp-1", csv_text(*rows))
    assert_error(response, 413, "payload_too_large")
    assert count_rows(tmp_path / "lab.sqlite3", "transactions") == 0


def test_transaction_id_over_lookup_limit_rejected_at_import(
    client: TestClient, tmp_path: Path
) -> None:
    longest = "t" * TRANSACTION_ID_MAX_LENGTH
    too_long = "t" * (TRANSACTION_ID_MAX_LENGTH + 1)
    text = csv_text(csv_row("txn-1"), csv_row(too_long), csv_row("txn-3", amount="x"))
    response = post_import(client, "imp-1", text)
    body = assert_error(response, 422, "invalid_rows")
    assert [(d["row"], d["field"]) for d in body["error"]["details"]] == [
        (2, "transaction_id"),
        (3, "amount"),
    ]
    assert too_long not in response.text
    assert count_rows(tmp_path / "lab.sqlite3", "transactions") == 0

    assert post_import(client, "imp-2", csv_text(csv_row(longest))).status_code == 201
    assert client.get(f"/transactions/{longest}").status_code == 200


@pytest.mark.parametrize(
    "bad_id",
    ["txn/0001", "txn 0001", "txn?1", "txn%2F1", "txn#1", "txn.1", "txné1"],
)
def test_url_unsafe_transaction_id_rejected_at_import(
    client: TestClient, tmp_path: Path, bad_id: str
) -> None:
    text = csv_text(csv_row("txn-1"), csv_row(bad_id))
    response = post_import(client, "imp-1", text)
    body = assert_error(response, 422, "invalid_rows")
    assert body["error"]["message"] == "1 row is invalid, nothing was imported"
    [detail] = body["error"]["details"]
    assert (detail["row"], detail["field"]) == (2, "transaction_id")
    assert detail["reason"] == "must contain only letters, digits, '-' and '_'"
    assert bad_id not in response.text
    assert count_rows(tmp_path / "lab.sqlite3", "transactions") == 0
    assert count_rows(tmp_path / "lab.sqlite3", "imports") == 0
    assert_error(client.get("/transactions/txn-1"), 404, "transaction_not_found")


def test_url_safe_transaction_ids_import_and_can_be_fetched(client: TestClient) -> None:
    ids = ["txn-0001", "try-0001", "txn-1", "TXN_2", "9", "a_b-C_9"]
    response = post_import(client, "imp-1", csv_text(*(csv_row(i) for i in ids)))
    assert response.status_code == 201, response.text
    assert response.json()["data"]["transaction_ids"] == ids
    for transaction_id in ids:
        fetched = client.get(f"/transactions/{transaction_id}")
        assert fetched.status_code == 200, transaction_id
        assert fetched.json()["data"]["transaction_id"] == transaction_id


@pytest.mark.parametrize(
    ("bad_rows", "message"),
    [
        (1, "1 row is invalid, nothing was imported"),
        (2, "2 rows are invalid, nothing was imported"),
        (3, "3 rows are invalid, nothing was imported"),
    ],
)
def test_invalid_rows_message_is_pluralized(
    client: TestClient, bad_rows: int, message: str
) -> None:
    rows = [csv_row(f"txn-{n}", amount="x") for n in range(bad_rows)]
    response = post_import(client, "imp-1", csv_text(csv_row("txn-ok"), *rows))
    body = assert_error(response, 422, "invalid_rows")
    assert body["error"]["message"] == message
    assert len(body["error"]["details"]) == bad_rows


def test_missing_transaction_404(client: TestClient) -> None:
    assert_error(client.get("/transactions/txn-404"), 404, "transaction_not_found")


# storage failure


class FailingRepository:
    """Repository whose write fails, as a database error in the middle of an insert would."""

    def initialize(self) -> None:
        return None

    def get_import(self, import_id: str) -> StoredImport | None:
        return None

    def save_import(
        self, import_id: str, fingerprint: str, transactions: Sequence[Transaction]
    ) -> StoredImport:
        raise RepositoryError("could not store the import")

    def get_transaction(self, transaction_id: str) -> None:
        return None


def test_storage_failure_uses_error_envelope(client: TestClient) -> None:
    client.app.dependency_overrides[get_repository] = FailingRepository  # type: ignore[attr-defined]
    response = post_import(client, "imp-1", VALID)
    assert_error(response, 500, "storage_error")


class ExplodingRepository(FailingRepository):
    """Repository that fails with an error no handler knows about."""

    def get_transaction(self, transaction_id: str) -> None:
        raise RuntimeError("unexpected failure for acct-demo-1")


def test_unexpected_error_uses_generic_error_envelope(tmp_path: Path) -> None:
    app = create_app(make_settings(tmp_path))
    app.dependency_overrides[get_repository] = ExplodingRepository
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get("/transactions/txn-1")
    body = assert_error(response, 500, "internal_error")
    assert body["error"] == {
        "code": "internal_error",
        "message": "the request could not be completed",
        "details": [],
    }
    assert "acct-demo-1" not in response.text
    assert "RuntimeError" not in response.text


# API key


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong-key-value"}])
def test_missing_or_wrong_key_401(client: TestClient, headers: dict[str, str]) -> None:
    assert_error(post_import(client, "imp-1", VALID, headers=headers), 401, "unauthorized")
    assert_error(client.get("/merchants/Corner Grocer", headers=headers), 401, "unauthorized")


def test_unset_key_disables_protected_endpoints(make_client: ClientFactory) -> None:
    client = make_client(api_key=None)
    assert_error(post_import(client, "imp-1", VALID), 503, "api_key_not_configured")
    assert_error(
        client.get("/merchants/Corner Grocer", headers=AUTH), 503, "api_key_not_configured"
    )
    assert client.get("/health").status_code == 200


def test_read_endpoint_needs_no_key(client: TestClient) -> None:
    assert post_import(client, "imp-1", VALID).status_code == 201
    assert client.get("/transactions/txn-1").status_code == 200


# logging


def test_logs_never_contain_payload_or_key(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    marker = "Sensitive Marker Shop"
    text = csv_text(csv_row("txn-1", merchant=marker))
    caplog.set_level(logging.DEBUG)
    assert post_import(client, "imp-1", text).status_code == 201
    assert post_import(client, "imp-1", text).status_code == 200
    bad = csv_text(csv_row("txn-9", amount="x", merchant=marker))
    assert post_import(client, "imp-2", bad).status_code == 422
    wrong = post_import(client, "imp-3", text, headers={"X-API-Key": "wrong-key-value"})
    assert wrong.status_code == 401
    assert caplog.records, "expected the service to log outcomes"
    assert marker not in caplog.text
    assert "acct-demo-1" not in caplog.text
    assert TEST_KEY not in caplog.text
    assert "wrong-key-value" not in caplog.text


# settings and module app


def test_settings_from_env(tmp_path: Path) -> None:
    db_path = tmp_path / "env.sqlite3"
    settings = Settings.from_env({"LAB_DB_PATH": str(db_path), "LAB_API_KEY": "env-key-1234"})
    assert settings.db_path == db_path
    assert settings.api_key == "env-key-1234"
    assert "env-key-1234" not in repr(settings)
    assert Settings.from_env({}).api_key is None


@pytest.mark.parametrize("api_key", ["", "   ", "short"])
def test_settings_reject_weak_key(tmp_path: Path, api_key: str) -> None:
    with pytest.raises(SettingsError):
        make_settings(tmp_path, api_key=api_key)


def test_module_app_is_built_without_side_effects() -> None:
    from agentic_ai_lab.api import main

    assert main.app.title.startswith("Agentic AI Lab")


def test_create_app_does_not_touch_disk_before_startup(tmp_path: Path) -> None:
    db_path = tmp_path / "nested" / "lab.sqlite3"
    app = create_app(make_settings(tmp_path, db_path=db_path))
    assert not db_path.exists()
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
    assert db_path.exists()
