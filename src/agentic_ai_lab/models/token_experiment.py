"""D03: inspect how a real tokenizer library splits text, using a tiny local vocabulary.

The tokenizer is the Hugging Face `tokenizers` WordPiece algorithm configured with a
hand-written vocabulary committed at `fixtures/synthetic/week03/tokenizer.json`. Nothing is
downloaded and no pretrained model is involved. The counts it produces describe this toy
vocabulary only; they are not estimates of how any hosted model counts tokens.

Configuration of `lab-wordpiece-v1`:

- algorithm: WordPiece, greedy longest match first, continuation prefix "##"
- normalization: Unicode NFKC, then lowercase (accents are kept, so "café" is not "cafe")
- pre-tokenization: split on whitespace and on every punctuation character
- special tokens: [PAD], [UNK], [CLS], [SEP] are in the vocabulary, but nothing is added
  automatically (`add_special_tokens=False`). [UNK] replaces any word the vocabulary cannot
  build, so the original word is lost.
- model id: not applicable, there is no model
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from tokenizers import Tokenizer

TOKENIZER_ID = "lab-wordpiece-v1"
TOKENIZER_ALGORITHM = "WordPiece"
MODEL_ID = "not_applicable"
UNK_TOKEN = "[UNK]"
REBUILD_HINT = (
    "restore it with git, or rebuild it with: uv run python -m labs.week03.build_tokenizer"
)


class TokenizerArtifactError(ValueError):
    """The tokenizer artifact is missing or cannot be used."""


@dataclass(frozen=True, slots=True)
class LabTokenizer:
    """A loaded tokenizer plus the facts needed to report on it."""

    tokenizer: Tokenizer
    tokenizer_id: str
    sha256: str
    vocab_size: int
    unk_id: int


@dataclass(frozen=True, slots=True)
class TokenObservation:
    """What the tokenizer produced for one text.

    `char_count` counts Python code points, not bytes or visible characters. `word_count`
    is a whitespace heuristic: `len(text.split())`.
    """

    text: str
    char_count: int
    word_count: int
    tokens: tuple[str, ...]
    token_ids: tuple[int, ...]
    token_count: int
    unknown_count: int
    tokenizer_id: str


def load_tokenizer(path: Path) -> LabTokenizer:
    """Read the artifact file, check it is the expected WordPiece setup and load it."""
    try:
        raw = Path(path).read_bytes()
    except FileNotFoundError as err:
        raise TokenizerArtifactError(
            f"{path}: tokenizer artifact not found; {REBUILD_HINT}"
        ) from err
    except OSError as err:
        raise TokenizerArtifactError(f"{path}: cannot read tokenizer artifact: {err}") from err
    try:
        text = raw.decode("utf-8")
        config = json.loads(text)
    except (UnicodeDecodeError, json.JSONDecodeError) as err:
        raise TokenizerArtifactError(
            f"{path}: tokenizer artifact is not valid UTF-8 JSON ({err}); {REBUILD_HINT}"
        ) from err
    model = config.get("model") if isinstance(config, dict) else None
    if not isinstance(model, dict) or model.get("type") != TOKENIZER_ALGORITHM:
        raise TokenizerArtifactError(f"{path}: expected a {TOKENIZER_ALGORITHM} tokenizer model")
    vocab = model.get("vocab")
    if not isinstance(vocab, dict) or model.get("unk_token") != UNK_TOKEN or UNK_TOKEN not in vocab:
        raise TokenizerArtifactError(f"{path}: vocabulary must define {UNK_TOKEN} as unk_token")
    try:
        tokenizer = Tokenizer.from_str(text)
    except Exception as err:  # the library raises a plain Exception for bad configurations
        raise TokenizerArtifactError(
            f"{path}: tokenizers could not load the artifact: {err}"
        ) from err
    return LabTokenizer(
        tokenizer=tokenizer,
        tokenizer_id=TOKENIZER_ID,
        sha256=hashlib.sha256(raw).hexdigest(),
        vocab_size=tokenizer.get_vocab_size(),
        unk_id=vocab[UNK_TOKEN],
    )


def inspect_text(text: str, tokenizer: LabTokenizer) -> TokenObservation:
    """Tokenize one text without special tokens and report counts.

    An empty or whitespace-only text is valid and gives zero tokens.
    """
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    if not isinstance(tokenizer, LabTokenizer):
        raise ValueError("tokenizer must be a LabTokenizer from load_tokenizer()")
    encoding = tokenizer.tokenizer.encode(text, add_special_tokens=False)
    tokens = tuple(encoding.tokens)
    ids = tuple(encoding.ids)
    if len(tokens) != len(ids):
        raise ValueError("tokenizer returned tokens and ids of different lengths")
    return TokenObservation(
        text=text,
        char_count=len(text),
        word_count=len(text.split()),
        tokens=tokens,
        token_ids=ids,
        token_count=len(ids),
        unknown_count=sum(1 for token_id in ids if token_id == tokenizer.unk_id),
        tokenizer_id=tokenizer.tokenizer_id,
    )
