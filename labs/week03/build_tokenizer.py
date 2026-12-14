"""Build the committed synthetic WordPiece tokenizer artifact for Week 03.

Run with: uv run python -m labs.week03.build_tokenizer

The vocabulary below is written by hand for this lab. It is small on purpose, so unknown
words and subword splits are easy to see. No pretrained vocabulary, model or download is used.
A test rebuilds the artifact in memory and checks it matches the committed file byte for byte.
"""

from __future__ import annotations

from pathlib import Path

from tokenizers import Tokenizer, models, normalizers, pre_tokenizers

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = REPO_ROOT / "fixtures" / "synthetic" / "week03" / "tokenizer.json"

UNK_TOKEN = "[UNK]"

# Token ids are the positions in this tuple. Pieces that start with "##" continue a word.
VOCABULARY: tuple[str, ...] = (
    # Special tokens. Only [UNK] is ever produced; nothing is added automatically.
    "[PAD]",
    UNK_TOKEN,
    "[CLS]",
    "[SEP]",
    # Punctuation and digits used by the examples.
    ".",
    ",",
    "!",
    "-",
    "&",
    "=",
    "*",
    "2",
    # Whole words.
    "the",
    "bakery",
    "open",
    "at",
    "nine",
    "maple",
    "fern",
    "total",
    "price",
    "north",
    "star",
    "cycle",
    "work",
    "cafe",
    "नमस्ते",
    # Continuation pieces.
    "##s",
    "##star",
)


def build_tokenizer() -> Tokenizer:
    """Assemble the WordPiece tokenizer from the hand-written vocabulary."""
    vocab = {token: index for index, token in enumerate(VOCABULARY)}
    if len(vocab) != len(VOCABULARY):
        raise ValueError("VOCABULARY contains a duplicate token")
    tokenizer = Tokenizer(
        models.WordPiece(vocab=vocab, unk_token=UNK_TOKEN, max_input_chars_per_word=100)
    )
    tokenizer.normalizer = normalizers.Sequence([normalizers.NFKC(), normalizers.Lowercase()])
    tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    return tokenizer


def render() -> str:
    """The exact text written to the artifact file."""
    return build_tokenizer().to_str(pretty=True) + "\n"


def main() -> int:
    ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    # Bytes, not text mode, so the file has LF line endings on every operating system.
    ARTIFACT.write_bytes(render().encode("utf-8"))
    print(f"Wrote {ARTIFACT.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
