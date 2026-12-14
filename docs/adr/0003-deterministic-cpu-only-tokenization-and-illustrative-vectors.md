# 0003: Deterministic CPU-only tokenization and illustrative vector experiments

## Status

Proposed

## Context

Week 03 teaches how text becomes tokens and numbers, how vector similarity and attention
work, and why a high score is not proof. The lab must run on any laptop CPU, use synthetic
data only, cost nothing, need no network after installation and give the same output on
every run, so readers can reproduce it exactly and reviewers can check it.

Real tokenizers and embedding models usually come from a model hub or a paid API. Downloads
change over time, need network access and sometimes credentials, and model output can change
between versions. Those properties would make the lab unrepeatable and would add licensing
questions for every downloaded file.

## Decision

- **Local locked dependencies.** Add only `tokenizers` 0.23.3 (Apache-2.0) and `numpy` 2.5.5
  (BSD-3-Clause), both locked in `uv.lock`. No existing version changes.
- **A real tokenizer algorithm with a synthetic vocabulary.** Use the `tokenizers` WordPiece
  model with NFKC and lowercase normalization, BERT-style pre-tokenization and `[UNK]` for
  unknown words. The 29-entry vocabulary is written by hand in
  `labs/week03/build_tokenizer.py`, and its output is committed as
  `fixtures/synthetic/week03/tokenizer.json` with ID `lab-wordpiece-v1`. It is loaded with
  `Tokenizer.from_str` when called, never at import time and never from the Hub. The loader
  refuses any file whose SHA-256 digest differs from the pinned `EXPECTED_TOKENIZER_SHA256`,
  so an edited file cannot be reported under that ID, and a test rebuilds the file and checks
  it matches byte for byte. No special tokens are added automatically,
  so counts show only what the text produced.
- **Hand-authored illustrative vectors.** The dense vectors in
  `fixtures/synthetic/week03/merchant_vectors.json` are written by hand, 5 named dimensions,
  with provenance `hand_authored_illustrative_fixture` and a version. The loader rejects any
  other provenance, so a generated file cannot pass as this one. Every JSON fixture loader
  also rejects a key written twice in one object, which plain `json.loads` would accept by
  keeping the last value.
- **Pure Python cosine, small NumPy attention.** Cosine, Jaccard, softmax and sampling are
  pure Python, so every step can be read and checked by hand. Cosine scales each vector by
  its largest absolute value first, to avoid overflow. One scaled dot-product attention head
  uses small NumPy float64 matrices with an optional causal mask.
- **Leakage prevention.** Pairs are split by group, never by row, with a fixed seed.
  A normalized name may belong to one group only, and every split must hold positive and
  negative pairs. The rule baseline has no parameters, so nothing is tuned on validation or
  test. Ranking scores never read labels; a test flips every label and checks that scores and
  order stay the same.
- **Determinism.** Fixed seeds, sorted inputs and ties broken by candidate ID. Scores are
  kept at full precision and rounded only for printing.

## Alternatives considered

- **Real pretrained embeddings or a pretrained tokenizer** from a model hub: realistic, but
  needs downloads, adds licensing checks for each model, and output can change between
  versions. Rejected for this week; a later week can add one with explicit approval.
- **An external embedding or token-count API**: needs credentials and network, may cost
  money, and its results cannot be pinned. Rejected.
- **A full transformer implementation or training a small one**: far beyond what is needed
  to show the attention arithmetic, slow on a CPU and not deterministic without extra care.
  Rejected.
- **Pure Python attention**: possible, but matrix code is clearer with NumPy, and the lab
  needs a short NumPy example anyway. Rejected.

## Consequences

- The whole lab runs offline on a CPU, and its output is identical on every run apart from
  version numbers.
- Fixing the vectors by hand removes model variability, but it also removes any way to
  evaluate real semantic embedding quality. The vectors were written by someone who knew the
  labels, so they can favour one method by construction. The ranking comparison is an
  illustration, not a benchmark.
- Token counts belong to a toy vocabulary and say nothing about any hosted model's tokens,
  context use or cost.
- The attention example has no training, no positional encoding and one head only.
- `tokenizers` brings `huggingface-hub` into the lock file as its own dependency. The lab
  never calls it, and tests block Python network sockets while the demo and the tokenizer
  run.
- Changing the vocabulary means rebuilding the artifact and updating the pinned digest and
  the documentation together.
