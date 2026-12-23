"""The offline Week 05 demo. Named test_week05_demo.py because tests/week01 already has a
test_demo.py and the test folders are not packages."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from week05_support import POLICY_DIR, REPO_ROOT

from labs.week05 import demo


def _run(
    capsys: pytest.CaptureFixture[str], policy_dir: Path | None = None
) -> tuple[int, str, str]:
    code = demo.main() if policy_dir is None else demo.main(policy_dir)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _copy(tmp_path: Path) -> Path:
    target = tmp_path / "policies"
    shutil.copytree(POLICY_DIR, target)
    return target


def test_demo_runs_all_sections(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = _run(capsys)
    assert code == 0
    assert err == ""
    for heading in (
        "Week 05: document ingestion and chunking",
        "1. Manifest and parsing",
        "2. Chunking: fixed-300-60 vs structural-400 on the same 10 documents",
        "3. Source lineage: one paragraph through parse -> chunk -> metadata -> index",
        "4. Index lifecycle (structural-400, in memory)",
        "5. Rejected inputs (variants.json)",
        "6. Trust and access",
        "Demo complete: every expected outcome matched.",
    ):
        assert heading in out


def test_demo_key_outcomes(capsys: pytest.CaptureFixture[str]) -> None:
    _, out, _ = _run(capsys)
    assert "re-import same files: unchanged=10 added=0; fingerprint unchanged" in out
    assert "update tenant-a/policy-01 v1 -> v2: removed 6 v1 chunks, added 7 v2 chunks" in out
    assert "v1 chunks left: 0" in out
    assert "v1 with edited bytes over v1 (fresh index) -> rejected: version_conflict" in out
    assert "delete tenant-b/policy-03: removed 5 chunks" in out
    assert "fresh index reconciled from the same entries: identical snapshot" in out
    for code in ("hash_mismatch", "unsupported_format", "empty", "too_large", "no_text_layer"):
        assert f" {code} " in out
    assert out.count(" malformed ") == 2
    assert "7 rejected, 0 accepted; index fingerprint unchanged" in out
    assert "Source mapping: 86/86 chunks equal document.text[start:end]" in out
    assert "fixed-300-60 yes, fixed-300-0 no, structural-400 yes" in out
    assert "tenant-a/policy-04 (restricted) hidden" in out
    assert "trust=untrusted_document_text; nothing was executed" in out
    assert "none with document text" in out


def test_demo_is_repeatable(capsys: pytest.CaptureFixture[str]) -> None:
    _, first, _ = _run(capsys)
    _, second, _ = _run(capsys)
    assert first == second


def test_demo_prints_the_manifest_digests(capsys: pytest.CaptureFixture[str]) -> None:
    _, out, _ = _run(capsys)
    for name in demo.FIXTURE_FILES:
        digest = hashlib.sha256((POLICY_DIR / name).read_bytes()).hexdigest()
        assert f"{name} sha256 {digest}" in out


def test_demo_has_no_time_paths_or_random_output(capsys: pytest.CaptureFixture[str]) -> None:
    _, out, _ = _run(capsys)
    assert not re.search(r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}", out)
    assert "/tmp" not in out and str(REPO_ROOT) not in out


@pytest.mark.parametrize("missing", ["manifest.json", "variants.json"])
def test_demo_fails_cleanly_on_a_missing_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], missing: str
) -> None:
    base = _copy(tmp_path)
    (base / missing).unlink()
    code, out, err = _run(capsys, base)
    assert code == 1
    assert out == ""
    assert err.startswith("error: ") and "file not found" in err
    assert err.count("\n") == 1


def test_demo_fails_cleanly_on_a_tampered_policy(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = _copy(tmp_path)
    path = base / "tenant-a" / "policy-02-v1.md"
    path.write_bytes(path.read_bytes().replace(b"25.00", b"35.00"))
    code, out, err = _run(capsys, base)
    assert code == 1
    assert out == ""
    assert "synthetic://tenant-a/policy-02/v1: file bytes do not match" in err


def test_demo_fails_when_a_bad_variant_is_suddenly_accepted(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A fixture that still loads but scripts a different outcome must not pass."""
    base = _copy(tmp_path)
    swapped = base / "variants" / "tenant-a-policy-03-v1-swapped.txt"
    declared = hashlib.sha256((base / "tenant-a" / "policy-03-v1.txt").read_bytes()).hexdigest()
    real = hashlib.sha256(swapped.read_bytes()).hexdigest()
    variants = base / "variants.json"
    text = variants.read_text(encoding="utf-8")
    assert declared in text
    variants.write_text(text.replace(declared, real), encoding="utf-8")
    code, out, err = _run(capsys, base)
    assert code == 1
    assert out == ""
    assert err.startswith("error: unexpected outcome:")


def test_demo_runs_as_a_module_without_network() -> None:
    script = (
        "import socket, runpy\n"
        "def blocked(*a, **k): raise SystemExit('network used')\n"
        "socket.socket.connect = blocked\n"
        "socket.create_connection = blocked\n"
        "socket.getaddrinfo = blocked\n"
        "runpy.run_module('labs.week05.demo', run_name='__main__')\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "Demo complete" in completed.stdout


def test_demo_runs_from_another_directory(tmp_path: Path) -> None:
    completed = subprocess.run(
        [sys.executable, "-c", "import sys; from labs.week05 import demo; sys.exit(demo.main())"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        check=False,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
    )
    assert completed.returncode == 0, completed.stderr
    assert "Fixtures in fixtures/synthetic/policies:" in completed.stdout


def _text_block_after(markdown: str, heading: str) -> str:
    section = markdown.split(heading, 1)[1]
    return section.split("```text\n", 1)[1].split("\n```", 1)[0]


@pytest.mark.parametrize(
    ("path", "heading"),
    [
        (REPO_ROOT / "labs" / "week05" / "README.md", "## Expected output"),
        (REPO_ROOT / "reports" / "week05" / "results.md", "## Demo output (local)"),
    ],
    ids=["readme", "results"],
)
def test_docs_quote_the_real_demo_output(
    capsys: pytest.CaptureFixture[str], path: Path, heading: str
) -> None:
    _, out, _ = _run(capsys)
    documented = _text_block_after(path.read_text(encoding="utf-8"), heading)
    assert documented == out.rstrip("\n")
