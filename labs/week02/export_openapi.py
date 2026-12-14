"""Write the Week 02 OpenAPI document to docs/openapi-week02.json.

Run with: uv run python -m labs.week02.export_openapi
The app is built but never started, so no database file is created and no network is used.
A test checks that the committed file matches the code.
"""

import json
from pathlib import Path

from agentic_ai_lab.api.main import create_app
from agentic_ai_lab.api.settings import Settings

REPO_ROOT = Path(__file__).resolve().parents[2]
OPENAPI_PATH = REPO_ROOT / "docs" / "openapi-week02.json"


def render_openapi() -> str:
    app = create_app(Settings(db_path=Path("unused.sqlite3")))
    return json.dumps(app.openapi(), indent=2, sort_keys=True) + "\n"


def main() -> int:
    OPENAPI_PATH.write_text(render_openapi(), encoding="utf-8")
    print(f"Wrote {OPENAPI_PATH.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
