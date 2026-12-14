from __future__ import annotations

import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from labs.week03 import demo

REPO_ROOT = Path(__file__).resolve().parents[2]


def _run(
    capsys: pytest.CaptureFixture[str], fixture_dir: Path | None = None
) -> tuple[int, str, str]:
    code = demo.main() if fixture_dir is None else demo.main(fixture_dir)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_demo_runs_all_sections(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = _run(capsys)
    assert code == 0
    assert err == ""
    for heading in (
        "Week 03: ML intuition, transformers and embeddings",
        "1. ML mental model",
        "2. Similarity",
        "3. Tokens",
        "4. Attention",
        "5. Ranking",
        "Demo complete",
    ):
        assert heading in out
    assert "No model is loaded and no network is used." in out
    assert "hand_authored_illustrative_fixture" in out
    assert "lab-wordpiece-v1" in out
    assert "model_id not_applicable" in out


def test_demo_key_results(capsys: pytest.CaptureFixture[str]) -> None:
    _, out, _ = _run(capsys)
    assert "test metrics: TP=0 FP=0 TN=2 FN=2 | precision undefined recall 0.000" in out
    assert "identical  = +1.0000" in out
    assert "opposite   = -1.0000" in out
    assert "softmax([1000, 1000]) = [0.5000, 0.5000]" in out
    assert "north ##star cycle work ##s" in out
    assert "q03 illustrative_dense: c06 'Willow Creek Pharmacy Supplies' score 0.9990" in out
    assert "lexical            hit@1 0.333" in out
    assert "illustrative_dense hit@1 0.833" in out


def test_demo_is_repeatable(capsys: pytest.CaptureFixture[str]) -> None:
    _, first, _ = _run(capsys)
    _, second, _ = _run(capsys)
    assert first == second


def test_demo_uses_no_network(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_network(*args: object, **kwargs: object) -> None:
        raise AssertionError("network used")

    monkeypatch.setattr(socket, "socket", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)
    code, _, _ = _run(capsys)
    assert code == 0


@pytest.mark.parametrize(
    "missing", ["merchant_pairs.json", "merchant_vectors.json", "tokenizer.json"]
)
def test_demo_fails_cleanly_on_missing_fixture(
    tmp_path: Path, fixture_dir: Path, capsys: pytest.CaptureFixture[str], missing: str
) -> None:
    for item in fixture_dir.iterdir():
        if item.name != missing:
            shutil.copy(item, tmp_path / item.name)
    code, out, err = _run(capsys, tmp_path)
    assert code == 1
    assert out == ""
    assert err.startswith("error: ")
    assert missing in err
    assert "not found" in err


def test_demo_fails_cleanly_on_corrupt_fixture(
    tmp_path: Path, fixture_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for item in fixture_dir.iterdir():
        shutil.copy(item, tmp_path / item.name)
    (tmp_path / "merchant_pairs.json").write_text("{", encoding="utf-8")
    code, out, err = _run(capsys, tmp_path)
    assert code == 1
    assert "Demo complete" not in out
    assert "malformed JSON" in err


def test_demo_fails_cleanly_when_split_rules_break(
    tmp_path: Path, fixture_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for item in fixture_dir.iterdir():
        shutil.copy(item, tmp_path / item.name)
    path = tmp_path / "merchant_pairs.json"
    # A candidate name from group g01 reused in group g02 would leak across partitions.
    text = path.read_text(encoding="utf-8").replace('"North Star Cinemas"', '"Maple Fern Brewery"')
    path.write_text(text, encoding="utf-8")
    code, out, err = _run(capsys, tmp_path)
    assert code == 1
    assert out == ""
    assert "merchant_pairs.json" in err
    assert "merge the groups" in err


@pytest.mark.parametrize(
    ("name", "old", "new", "message"),
    [
        pytest.param(
            "merchant_vectors.json",
            '{"id": "c01", "values": [0.9,',
            '{"id": "c01", "values": [1' + "0" * 400 + ",",
            "vectors[1] (c01): field 'values' contains a number too large to convert to a float",
            id="oversized-integer-in-vectors",
        ),
        pytest.param(
            "merchant_pairs.json",
            '"pair_id": "p01",',
            '"pair_id": "p01",\n      "is_match": false,',
            "pairs[0]: duplicate key 'is_match'",
            id="duplicate-key-in-pairs",
        ),
        pytest.param(
            "merchant_vectors.json",
            '{"id": "c01", "values"',
            '{"id": "c01", "values": [0, 0, 0, 0, 1], "values"',
            "vectors[1]: duplicate key 'values'",
            id="duplicate-key-in-vectors",
        ),
        pytest.param(
            "tokenizer.json",
            '"cafe": 25',
            '"cafx": 25',
            "tokenizer artifact does not match lab-wordpiece-v1",
            id="modified-tokenizer",
        ),
    ],
)
def test_demo_reports_edited_fixture_without_traceback(
    tmp_path: Path,
    fixture_dir: Path,
    capsys: pytest.CaptureFixture[str],
    name: str,
    old: str,
    new: str,
    message: str,
) -> None:
    for item in fixture_dir.iterdir():
        shutil.copy(item, tmp_path / item.name)
    path = tmp_path / name
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    code, out, err = _run(capsys, tmp_path)
    assert code == 1
    assert out == ""
    assert err.startswith(f"error: {path}: ")
    assert message in err
    assert err.count("\n") == 1  # one concise line


def test_demo_module_reports_oversized_integer_without_traceback(
    tmp_path: Path, fixture_dir: Path
) -> None:
    for item in fixture_dir.iterdir():
        shutil.copy(item, tmp_path / item.name)
    path = tmp_path / "merchant_vectors.json"
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace("0.9,", "1" + "0" * 400 + ",", 1), encoding="utf-8")
    script = (
        "import sys; from pathlib import Path; from labs.week03 import demo; "
        "sys.exit(demo.main(Path(sys.argv[1])))"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert completed.returncode == 1
    assert completed.stdout == ""
    assert "Traceback" not in completed.stderr
    assert "too large to convert to a float" in completed.stderr


def test_demo_runs_as_a_module() -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "labs.week03.demo"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "Demo complete" in completed.stdout
