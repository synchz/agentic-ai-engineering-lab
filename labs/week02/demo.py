"""Week 02 demo: drive the local transactions API in process.

Run with: uv run python -m labs.week02.demo
Uses a temporary SQLite file, a demo key set in process and a mocked merchant service, so
no network access happens. Account ids and the key are never printed.
"""

import logging
import secrets
import sys
import tempfile
import warnings
from pathlib import Path

import httpx

from agentic_ai_lab.api.main import create_app
from agentic_ai_lab.api.settings import Settings

with warnings.catch_warnings():
    # Starlette prefers the httpx2 package for its test client; httpx works the same here.
    warnings.filterwarnings("ignore", message="Using `httpx` with `starlette.testclient`")
    from fastapi.testclient import TestClient

HEADER = "transaction_id,account_id,posted_date,amount,currency,merchant,reference"
FIRST_CSV = (
    f"{HEADER}\n"
    "demo-0001,acct-demo-1,2026-12-08,-42.10,GBP,Corner Grocer,\n"
    "demo-0002,acct-demo-1,2026-12-09,1250.00,GBP,Example Payroll,salary\n"
    "demo-0003,acct-demo-2,2026-12-10,0.30,EUR,Sample Books,\n"
)
CHANGED_CSV = FIRST_CSV.replace("-42.10", "-42.11")


def _merchant_service(request: httpx.Request) -> httpx.Response:
    """Fake merchant service: one healthy merchant, one outage and one slow answer."""
    name = request.url.path.rsplit("/", 1)[-1]
    if name == "Corner Grocer":
        return httpx.Response(
            200, json={"name": "Corner Grocer", "category": "groceries", "country": "GB"}
        )
    if name == "Offline Books":
        return httpx.Response(503)
    raise httpx.ReadTimeout("simulated slow answer", request=request)


def _line(label: str, response: httpx.Response) -> str:
    body = response.json()
    if body["ok"]:
        return f"{label}: {response.status_code}"
    return f"{label}: {response.status_code} {body['error']['code']}"


def main() -> int:
    print("Week 02 transactions API demo (synthetic data, in process, no network)")
    api_key = secrets.token_urlsafe(16)
    with tempfile.TemporaryDirectory() as directory:
        settings = Settings(
            db_path=Path(directory) / "demo.sqlite3",
            api_key=api_key,
            upstream_max_attempts=3,
            upstream_retry_delay_s=0.0,
        )
        app = create_app(settings, merchant_transport=httpx.MockTransport(_merchant_service))
        auth = {"X-API-Key": api_key}
        with TestClient(app) as client:
            print(_line("GET /health", client.get("/health")))

            payload = {"import_id": "demo-import-1", "csv_text": FIRST_CSV}
            first = client.post("/transactions/import", json=payload, headers=auth)
            data = first.json()["data"]
            print(f"{_line('First import', first)}, {data['transaction_count']} transactions")
            print(f"  fingerprint {data['fingerprint'][:16]}...")

            retry = client.post("/transactions/import", json=payload, headers=auth)
            same = "same body" if retry.json() == first.json() else "different body"
            print(f"{_line('Identical retry', retry)}, {same}")

            changed = {"import_id": "demo-import-1", "csv_text": CHANGED_CSV}
            conflict = client.post("/transactions/import", json=changed, headers=auth)
            print(_line("Same import_id, changed payload", conflict))

            no_key = client.post("/transactions/import", json=payload)
            print(_line("Import without a key", no_key))

            fetched = client.get("/transactions/demo-0001")
            txn = fetched.json()["data"]
            print(_line("GET /transactions/demo-0001", fetched))
            print(f"  {txn['posted_date']} {txn['currency']} {txn['amount']} {txn['merchant']}")
            print(_line("GET /transactions/demo-9999", client.get("/transactions/demo-9999")))

            for name in ("Corner Grocer", "Offline Books", "Slow Books"):
                response = client.get(f"/merchants/{name}", headers=auth)
                print(_line(f"GET /merchants/{name}", response))
    return 0


if __name__ == "__main__":
    # Show the API's own warnings inline. They never contain payloads or keys.
    logging.basicConfig(
        level=logging.WARNING, stream=sys.stdout, format="  log %(levelname)s: %(message)s"
    )
    raise SystemExit(main())
