"""D06: the default offline demo. Named test_week04_demo.py because tests/week01 already has
a test_demo.py and the test folders are not packages."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from week04_support import REPO_ROOT

from labs.week04 import demo


def _run(
    capsys: pytest.CaptureFixture[str], fixture_dir: Path | None = None
) -> tuple[int, str, str]:
    code = demo.main() if fixture_dir is None else demo.main(fixture_dir)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _copy_fixtures(source: Path, target: Path, skip: str | None = None) -> None:
    for item in source.iterdir():
        if item.name != skip:
            shutil.copy(item, target / item.name)


def test_demo_runs_all_sections(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = _run(capsys)
    assert code == 0
    assert err == ""
    for heading in (
        "Week 04: LLM APIs and structured responses",
        "provider=mock | synthetic facts | no API key | no network",
        "1. Provider request and result",
        "2. Prompt comparison: P01..P10, vague-v1 vs evidence-only-v1",
        "3. Structured output: syntax -> schema -> evidence membership",
        "4. Reliability: bounded retries (fake sleep) and stream terminal handling",
        "5. POST /explain",
        "Limitations: mock behavior is scripted",
        "Demo complete: every expected outcome matched.",
    ):
        assert heading in out


def test_demo_key_outcomes(capsys: pytest.CaptureFixture[str]) -> None:
    _, out, _ = _run(capsys)
    for case in (f"P{i:02d}" for i in range(1, 11)):
        assert out.count(f"   {case}  ") == 2  # both variants of every case
    assert "matched expectation 10/10" in out
    assert "Cites E-999 -> rejected: unknown_evidence" in out
    assert "Missing 'caveats' field -> rejected: schema_invalid" in out
    assert "Refusal with valid-looking JSON -> abstained reason=refusal" in out
    assert "lookup_evidence(evidence_id='E-003') id=toolu_01" in out
    assert "Second tool request -> abstained reason=tool_rejected" in out
    assert "transient_then_valid sleeps=[0.2, 0.2] calls=3 -> validated" in out
    assert "outage               sleeps=[0.1, 0.2] calls=3 -> failed code=unavailable" in out
    assert "stream_missing_terminal     -> abstained incomplete terminal=missing" in out
    assert "Cancelled stream after 1 chunk -> CancelledError propagated" in out
    assert '{"case_id": "valid"} -> 200 status=validated' in out
    assert '{"case_id": "outage"} -> 503 error=llm_unavailable' in out
    assert '{"case_id": "timeout"} -> 504 error=llm_timeout' in out
    assert "P10 (human label: unsupported_claim) is validated by both variants" in out


def test_demo_is_repeatable(capsys: pytest.CaptureFixture[str]) -> None:
    _, first, _ = _run(capsys)
    _, second, _ = _run(capsys)
    assert first == second


def test_demo_prints_the_fixture_digests(
    capsys: pytest.CaptureFixture[str], fixture_dir: Path
) -> None:
    import hashlib

    _, out, _ = _run(capsys)
    for name in demo.FIXTURE_FILES:
        digest = hashlib.sha256((fixture_dir / name).read_bytes()).hexdigest()
        assert f"{name} sha256 {digest}" in out


def test_demo_has_no_time_or_random_output(capsys: pytest.CaptureFixture[str]) -> None:
    _, out, _ = _run(capsys)
    assert not re.search(r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}", out)
    assert "/tmp" not in out
    assert "seconds" not in out


@pytest.mark.parametrize("missing", demo.FIXTURE_FILES)
def test_demo_fails_cleanly_on_missing_fixture(
    tmp_path: Path, fixture_dir: Path, capsys: pytest.CaptureFixture[str], missing: str
) -> None:
    _copy_fixtures(fixture_dir, tmp_path, skip=missing)
    code, out, err = _run(capsys, tmp_path)
    assert code == 1
    assert out == ""
    assert err.startswith("error: ")
    assert missing in err
    assert "not found" in err
    assert err.count("\n") == 1


@pytest.mark.parametrize(
    ("name", "old", "new", "message"),
    [
        ("ledger_facts.json", "{", "", "malformed JSON"),
        ("provider_responses.json", '"id": "valid",', '"id": "valid", "id": "x",', "duplicate key"),
        ("prompt_cases.json", '"id": "P10"', '"id": "P01"', "unique"),
        ("explain_cases.json", '"scenario": "outage"', '"scenario": "nope"', "unknown scenario"),
        (
            "provider_responses.json",
            '"source": "mock"',
            '"source": "provider"',
            "source 'mock'",
        ),
    ],
)
def test_demo_fails_cleanly_on_corrupt_fixture(
    tmp_path: Path,
    fixture_dir: Path,
    capsys: pytest.CaptureFixture[str],
    name: str,
    old: str,
    new: str,
    message: str,
) -> None:
    _copy_fixtures(fixture_dir, tmp_path)
    path = tmp_path / name
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    code, out, err = _run(capsys, tmp_path)
    assert code == 1
    assert out == ""
    assert "Demo complete" not in out
    assert message in err
    assert err.count("\n") == 1


def test_demo_fails_on_unexpected_outcome(
    tmp_path: Path, fixture_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A fixture that still loads but scripts a different outcome must not pass."""
    _copy_fixtures(fixture_dir, tmp_path)
    path = tmp_path / "provider_responses.json"
    text = path.read_text(encoding="utf-8")
    old = '"stop_reason": "refusal"'
    assert old in text
    path.write_text(text.replace(old, '"stop_reason": "complete"', 1), encoding="utf-8")
    code, out, err = _run(capsys, tmp_path)
    assert code == 1
    assert out == ""
    assert err.startswith("error: unexpected outcome: refusal")


def test_demo_runs_as_a_module_without_key_or_network() -> None:
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    script = (
        "import socket, runpy\n"
        "def blocked(*a, **k): raise SystemExit('network used')\n"
        "socket.socket.connect = blocked\n"
        "socket.create_connection = blocked\n"
        "socket.getaddrinfo = blocked\n"
        "runpy.run_module('labs.week04.demo', run_name='__main__')\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        check=False,
        env=env,
    )
    assert completed.returncode == 0, completed.stderr
    assert "Demo complete" in completed.stdout
    assert "anthropic" not in completed.stdout.lower()


def test_demo_runs_from_another_directory(tmp_path: Path) -> None:
    completed = subprocess.run(
        [sys.executable, "-c", "import sys; from labs.week04 import demo; sys.exit(demo.main())"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        check=False,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
    )
    assert completed.returncode == 0, completed.stderr
    assert "Fixtures in fixtures/synthetic/week04:" in completed.stdout


def _text_block_after(markdown: str, heading: str) -> str:
    section = markdown.split(heading, 1)[1]
    return section.split("```text\n", 1)[1].split("\n```", 1)[0]


@pytest.mark.parametrize(
    ("path", "heading"),
    [
        (REPO_ROOT / "labs" / "week04" / "README.md", "## Expected output"),
        (REPO_ROOT / "reports" / "week04" / "results.md", "## Demo output (local)"),
    ],
    ids=["readme", "results"],
)
def test_docs_quote_the_real_demo_output(
    capsys: pytest.CaptureFixture[str], path: Path, heading: str
) -> None:
    _, out, _ = _run(capsys)
    documented = _text_block_after(path.read_text(encoding="utf-8"), heading)
    assert documented == out.rstrip("\n")
