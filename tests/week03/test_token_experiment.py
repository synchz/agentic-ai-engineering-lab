from __future__ import annotations

import hashlib
import json
import socket
from pathlib import Path

import pytest

from agentic_ai_lab.models.token_experiment import (
    EXPECTED_TOKENIZER_SHA256,
    TOKENIZER_ID,
    LabTokenizer,
    TokenizerArtifactError,
    inspect_text,
    load_tokenizer,
)
from labs.week03 import build_tokenizer


@pytest.fixture
def tokenizer(fixture_dir: Path) -> LabTokenizer:
    return load_tokenizer(fixture_dir / "tokenizer.json")


def test_committed_artifact_digest_is_fixed(fixture_dir: Path, tokenizer: LabTokenizer) -> None:
    # Changing tokenizer.json changes this digest on purpose. Rebuild with
    # `uv run python -m labs.week03.build_tokenizer` and update the constant and the docs.
    assert EXPECTED_TOKENIZER_SHA256 == (
        "32c569a1b07a637dd966493e7ed86ec8215b106d99db8de3e71772f8a30c46b0"
    )
    raw = (fixture_dir / "tokenizer.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == EXPECTED_TOKENIZER_SHA256
    assert tokenizer.sha256 == EXPECTED_TOKENIZER_SHA256
    assert tokenizer.tokenizer_id == TOKENIZER_ID


def test_copy_of_committed_artifact_loads(tmp_path: Path, fixture_dir: Path) -> None:
    path = tmp_path / "tokenizer.json"
    path.write_bytes((fixture_dir / "tokenizer.json").read_bytes())
    assert load_tokenizer(path).sha256 == EXPECTED_TOKENIZER_SHA256


def _modified_artifact(tmp_path: Path, fixture_dir: Path, old: bytes, new: bytes) -> Path:
    raw = (fixture_dir / "tokenizer.json").read_bytes()
    assert raw.count(old) == 1
    path = tmp_path / "tokenizer.json"
    path.write_bytes(raw.replace(old, new))
    return path


@pytest.mark.parametrize(
    ("old", "new"),
    [
        pytest.param(b'"truncation": null', b'"truncation":  null', id="one-extra-byte"),
        pytest.param(b'"cafe": 25', b'"cafx": 25', id="one-changed-byte-in-vocabulary"),
        pytest.param(b'"cafe": 25,', b'"cafe": 25,\n      "kettle": 29,', id="added-word"),
        pytest.param(b'_per_word": 100', b'_per_word": 5', id="changed-setting"),
    ],
)
def test_modified_artifact_is_rejected_by_digest(
    tmp_path: Path, fixture_dir: Path, old: bytes, new: bytes
) -> None:
    path = _modified_artifact(tmp_path, fixture_dir, old, new)
    with pytest.raises(TokenizerArtifactError, match="does not match lab-wordpiece-v1") as info:
        load_tokenizer(path)
    message = str(info.value)
    assert EXPECTED_TOKENIZER_SHA256 in message
    assert "build_tokenizer" in message
    assert "restore it with git" in message


def test_artifact_with_duplicate_key_is_rejected(tmp_path: Path, fixture_dir: Path) -> None:
    path = _modified_artifact(
        tmp_path, fixture_dir, b'"cafe": 25,', b'"cafe": 25,\n      "cafe": 1,'
    )
    with pytest.raises(TokenizerArtifactError, match=r"model\.vocab: duplicate key 'cafe'"):
        load_tokenizer(path)


def test_artifact_with_too_long_integer_gives_plain_message(
    tmp_path: Path, fixture_dir: Path
) -> None:
    path = _modified_artifact(
        tmp_path, fixture_dir, b'"cafe": 25,', b'"cafe": 2' + b"5" * 5000 + b","
    )
    with pytest.raises(TokenizerArtifactError, match="more than 4300 digits") as info:
        load_tokenizer(path)
    message = str(info.value)
    assert "too large to read; use smaller numbers" in message
    assert "set_int_max_str_digits" not in message


def test_build_script_reproduces_committed_artifact(fixture_dir: Path) -> None:
    committed = (fixture_dir / "tokenizer.json").read_bytes()
    assert build_tokenizer.render().encode("utf-8") == committed


def test_tokenizer_metadata(tokenizer: LabTokenizer) -> None:
    assert tokenizer.tokenizer_id == TOKENIZER_ID == "lab-wordpiece-v1"
    assert tokenizer.vocab_size == len(build_tokenizer.VOCABULARY) == 29
    assert tokenizer.unk_id == 1


def test_known_vocabulary_ids(tokenizer: LabTokenizer) -> None:
    obs = inspect_text("Maple Fern Bakery", tokenizer)
    assert obs.tokens == ("maple", "fern", "bakery")
    assert obs.token_ids == (17, 18, 13)
    assert obs.unknown_count == 0


def test_subword_split(tokenizer: LabTokenizer) -> None:
    obs = inspect_text("Northstar Cycle Works", tokenizer)
    assert obs.tokens == ("north", "##star", "cycle", "work", "##s")
    assert obs.word_count == 3
    assert obs.token_count == 5


def test_punctuation_and_spacing(tokenizer: LabTokenizer) -> None:
    obs = inspect_text("maple-fern   BAKERY!", tokenizer)
    assert obs.tokens == ("maple", "-", "fern", "bakery", "!")
    assert obs.word_count == 2  # whitespace heuristic, not tokens
    assert obs.char_count == 20


def test_code_snippet(tokenizer: LabTokenizer) -> None:
    obs = inspect_text("total = price * 2", tokenizer)
    assert obs.tokens == ("total", "=", "price", "*", "2")
    assert obs.token_ids == (19, 9, 20, 10, 11)


def test_unknown_words_become_unk(tokenizer: LabTokenizer) -> None:
    obs = inspect_text("NRTH STAR CYCLES", tokenizer)
    assert obs.tokens == ("[UNK]", "star", "cycle", "##s")
    assert obs.unknown_count == 1


def test_unicode_coverage_and_unknown(tokenizer: LabTokenizer) -> None:
    obs = inspect_text("नमस्ते दुनिया", tokenizer)
    assert obs.tokens == ("नमस्ते", "[UNK]")
    assert obs.token_ids == (26, 1)
    assert obs.char_count == 13  # code points, not bytes or visible letters
    assert len("नमस्ते दुनिया".encode()) == 37
    accent = inspect_text("Café", tokenizer)
    assert accent.tokens == ("[UNK]",)  # accents are kept, so it is not "cafe"


@pytest.mark.parametrize("text", ["", "   ", "\t\n"])
def test_empty_and_whitespace_give_zero_tokens(tokenizer: LabTokenizer, text: str) -> None:
    obs = inspect_text(text, tokenizer)
    assert obs.tokens == ()
    assert obs.token_ids == ()
    assert obs.token_count == obs.word_count == obs.unknown_count == 0
    assert obs.char_count == len(text)


@pytest.mark.parametrize(
    "text",
    ["The bakery opens at nine.", "total = price * 2", "Café नमस्ते", "a b c", "!!"],
)
def test_counts_are_consistent(tokenizer: LabTokenizer, text: str) -> None:
    obs = inspect_text(text, tokenizer)
    assert obs.token_count == len(obs.token_ids) == len(obs.tokens)
    assert obs.unknown_count == obs.tokens.count("[UNK]")
    assert obs.tokenizer_id == "lab-wordpiece-v1"


def test_no_special_tokens_are_added(tokenizer: LabTokenizer) -> None:
    obs = inspect_text("maple", tokenizer)
    assert obs.tokens == ("maple",)


def test_repeatable_without_network(fixture_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_network(*args: object, **kwargs: object) -> None:
        raise AssertionError("network used")

    monkeypatch.setattr(socket, "socket", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)
    first = inspect_text("Maple Fern Bakery", load_tokenizer(fixture_dir / "tokenizer.json"))
    second = inspect_text("Maple Fern Bakery", load_tokenizer(fixture_dir / "tokenizer.json"))
    assert first == second


def test_inspect_rejects_bad_arguments(tokenizer: LabTokenizer) -> None:
    with pytest.raises(ValueError, match="string"):
        inspect_text(None, tokenizer)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="LabTokenizer"):
        inspect_text("maple", tokenizer.tokenizer)  # type: ignore[arg-type]


def test_missing_artifact_has_actionable_message(tmp_path: Path) -> None:
    with pytest.raises(TokenizerArtifactError, match="not found.*build_tokenizer") as info:
        load_tokenizer(tmp_path / "tokenizer.json")
    assert isinstance(info.value.__cause__, FileNotFoundError)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b"{not json", "not valid UTF-8 JSON"),
        (b"\xff\xfe", "not valid UTF-8 JSON"),
        (b"[]", "WordPiece"),
        (json.dumps({"model": {"type": "BPE"}}).encode(), "WordPiece"),
    ],
)
def test_corrupt_artifact_is_rejected(tmp_path: Path, content: bytes, message: str) -> None:
    path = tmp_path / "tokenizer.json"
    path.write_bytes(content)
    with pytest.raises(TokenizerArtifactError, match=message):
        load_tokenizer(path)


def test_artifact_without_unk_is_rejected(tmp_path: Path, fixture_dir: Path) -> None:
    data = json.loads((fixture_dir / "tokenizer.json").read_text(encoding="utf-8"))
    del data["model"]["vocab"]["[UNK]"]
    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(TokenizerArtifactError, match=r"\[UNK\]"):
        load_tokenizer(path)


def test_artifact_the_library_cannot_load_is_rejected(tmp_path: Path, fixture_dir: Path) -> None:
    data = json.loads((fixture_dir / "tokenizer.json").read_text(encoding="utf-8"))
    data["pre_tokenizer"] = {"type": "NoSuchPreTokenizer"}
    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(TokenizerArtifactError, match="could not load"):
        load_tokenizer(path)
