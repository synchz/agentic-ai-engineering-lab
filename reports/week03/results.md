# Week 03 results

ML intuition, transformers and embeddings. See [labs/week03/README.md](../../labs/week03/README.md).

## Labels

- Execution status: executed locally
- Data source: synthetic data (hand-labeled merchant pairs)
- Vectors: hand-authored illustrative dense vectors, not model embeddings
- Tokenizer: local synthetic-vocabulary tokenizer
- Attention: fixed attention illustration, no trained model
- Execution environment: local
- No result in this file is estimated. CI results are recorded on the pull request.

## Environment

- Results below were measured on code commit `MEASURED_SHA`. A commit cannot contain its own
  hash, so this line names the commit that holds the code and tests, and the commit that adds
  this line comes after it.
- Branch: `feat/w03-ml-transformers-embeddings`, based on commit `4964e47` on `main`.
- Date: 2026-12-14, 10:01 IST
- OS: Linux, x86_64, CPU only
- Python 3.12.16
- uv 0.13.8 (CI pins uv 0.13.12)
- New locked runtime packages: `tokenizers` 0.23.3 (Apache-2.0), `numpy` 2.5.5
  (BSD-3-Clause, with bundled MIT, Zlib, 0BSD and CC0-1.0 parts). `tokenizers` also brings in
  `huggingface-hub` 2.7.0 and its dependencies; the lab never calls it and nothing is
  downloaded at runtime. No existing locked version changed.
- No pretrained model, no model weights, no network at runtime, no paid service, no secret.

## Inputs

| Path | Contents | SHA-256 |
| ---- | -------- | ------- |
| `fixtures/synthetic/week03/merchant_pairs.json` | 12 pairs, 6 groups, 6 queries, 6 positive and 6 negative labels | `1f65ae200cd758a00479745d5c6269aefd064e6e2f376796dd9d9f3391caa484` |
| `fixtures/synthetic/week03/merchant_vectors.json` | 18 vectors, dimension 5, `merchant-vectors-v1` | `228d6a61814d74f9143df8f1a5177c15ce392bbeea10ef8c6584e97b1c4ba2bb` |
| `fixtures/synthetic/week03/tokenizer.json` | `lab-wordpiece-v1`, 29 vocabulary entries | `32c569a1b07a637dd966493e7ed86ec8215b106d99db8de3e71772f8a30c46b0` |

- Origin and license: all three files were written for this lab and are covered by the
  repository license (Apache-2.0). Every merchant name is fictional.
- Labeling: each label says whether the candidate is the same merchant as the query. Labels
  and groups were written by hand from the merchant descriptions before any score was
  computed, and were not changed after. Each group holds one true alias and one lookalike.
- Vectors: provenance `hand_authored_illustrative_fixture`. Each of the 5 axes
  (`food_and_drink`, `transport`, `health`, `leisure`, `goods`) says how strongly a name
  suggests that kind of business. They were written after the labels, to show where geometry
  and word overlap agree or disagree.
- Tokenizer: Hugging Face `tokenizers` 0.23.3, WordPiece, NFKC plus lowercase normalization,
  BERT-style pre-tokenization on whitespace and punctuation, `[UNK]` for unknown words, no
  automatic special tokens, model ID `not_applicable`. Built by
  `labs/week03/build_tokenizer.py`; a test rebuilds it byte for byte, and the loader refuses
  any file whose SHA-256 differs from the digest above.
- Seeds: group split seed `20261221` (the only seed used, fixed before results were seen);
  sampling seeds 1 to 5 for the softmax draw demonstration.

## Commands

All commands were run from the repository root.

| Command | Exit code |
| ------- | --------- |
| `uv sync --locked` | 0 |
| `uv run --locked python -m labs.week03.demo` | 0 |
| `uv run --locked pytest -q tests/week03 -m 'not live and not slow'` | 0 |
| `uv run --locked ruff check .` | 0 |
| `uv run --locked ruff format --check .` | 0 |
| `uv run --locked pytest -q -m 'not live and not slow'` | 0 |
| `uv run --locked python -m labs.week01.demo` | 0 |
| `uv run --locked python -m labs.week02.demo` | 0 |

## Test summary (local)

Week 03 only:

```text
........................................................................ [ 26%]
........................................................................ [ 53%]
........................................................................ [ 79%]
.......................................................                  [100%]
271 passed in 0.67s
```

Full suite:

```text
........................................................................ [ 13%]
........................................................................ [ 26%]
........................................................................ [ 39%]
........................................................................ [ 53%]
........................................................................ [ 66%]
........................................................................ [ 79%]
........................................................................ [ 92%]
......................................                                   [100%]
542 passed in 2.41s
```

Ruff:

```text
All checks passed!
68 files already formatted
```

The Week 03 tests account for 271 of the 542; the other 271 are the Week 01, Week 02 and
smoke tests, the same count as recorded for Week 02. The Week 01 and Week 02 demos ran with
exit code 0 and unchanged output. There are no live or
slow tests for Week 03; none are needed for a fixture-only lab.

## Demo output (local)

```text
Week 03: ML intuition, transformers and embeddings
CPU only | synthetic data | local tokenizer | hand-authored illustrative vectors
No model is loaded and no network is used.
tokenizers 0.23.3 | numpy 2.5.5
Fixtures in fixtures/synthetic/week03:
  merchant_pairs.json sha256 1f65ae200cd758a00479745d5c6269aefd064e6e2f376796dd9d9f3391caa484
  merchant_vectors.json sha256 228d6a61814d74f9143df8f1a5177c15ce392bbeea10ef8c6584e97b1c4ba2bb
  tokenizer.json sha256 32c569a1b07a637dd966493e7ed86ec8215b106d99db8de3e71772f8a30c46b0

1. ML mental model: fixed rule baseline on labeled pairs
   12 labeled pairs, 6 groups
   Rule: match only if names are equal after normalization (nothing is trained)
   Group split with seed 20261221:
     train      4 pairs (2 match, 2 no match) groups: g01-bakery, g06-taxi
     validation 4 pairs (2 match, 2 no match) groups: g03-pharmacy, g04-grocer
     test       4 pairs (2 match, 2 no match) groups: g02-cycles, g05-cafe
   Train: a fixed rule has no weights, so there is nothing to fit on these pairs.
   Validation predictions:
     p05 'Willow Creek Pharmacy' vs 'Willow Creek Chemist': label=match predicted=no FN (a real alias the rule missed)
     p06 'Willow Creek Pharmacy' vs 'Willow Creek Pharmacy Supplies': label=no predicted=no TN
     p07 'Juniper Hill Grocers' vs 'JUNIPER HILL GROCERS.': label=match predicted=match TP
     p08 'Juniper Hill Grocers' vs 'Juniper Hall Grocers': label=no predicted=no TN
   validation metrics: TP=1 FP=0 TN=2 FN=1 | precision 1.000 recall 0.500 accuracy 0.750 (n=4)
   Test predictions:
     p03 'NRTH STAR CYCLES' vs 'Northstar Cycle Works': label=match predicted=no FN (a real alias the rule missed)
     p04 'NRTH STAR CYCLES' vs 'North Star Cinemas': label=no predicted=no TN
     p09 'BLUE KETTLE CAFE' vs 'The Blue Kettle Coffee House': label=match predicted=no FN (a real alias the rule missed)
     p10 'BLUE KETTLE CAFE' vs 'Blue Kestrel Cafe': label=no predicted=no TN
   test metrics: TP=0 FP=0 TN=2 FN=2 | precision undefined recall 0.000 accuracy 0.500 (n=4)
   Always 'no match' on test: TP=0 FP=0 TN=2 FN=2 | precision undefined recall 0.000 accuracy 0.500 (n=4)
   Always 'no match' on 1 match in 10: TP=0 FP=0 TN=9 FN=1 | precision undefined recall 0.000 accuracy 0.900 (n=10)
   Accuracy can look fine while recall is 0: the rule never finds a real alias.
   The test split was scored once, after the rule was fixed; nothing was tuned on it.

2. Similarity: vectors, cosine, lexical overlap, softmax
   cosine([1, 0], [1, 0]) identical  = +1.0000 (NumPy +1.0000)
   cosine([1, 0], [0, 1]) orthogonal = +0.0000 (NumPy +0.0000)
   cosine([1, 0], [-1, 0]) opposite   = -1.0000 (NumPy -1.0000)
   cosine([1, 0], [1, 1]) 45 degrees = +0.7071 (NumPy +0.7071)
   cosine([0, 0], [1, 0]) -> ValueError: cosine is undefined for a zero vector (left)
   lexical_overlap('Maple Fern Bakery', 'Maple Fern Brewery') = 0.5000 (2 shared of 4 words)
   lexical_overlap('', '') = 0.0000 (no words is no evidence)
   softmax([2, 1, 0]) = [0.6652, 0.2447, 0.0900]
   softmax([1000, 1000]) = [0.5000, 0.5000]
   sample_index with seeds [1, 2, 3, 4, 5] -> [0, 2, 0, 0, 0]
   Softmax weights compare scores with each other. They are not the chance of truth.

3. Tokens: a real WordPiece tokenizer with a tiny hand-written vocabulary
   id lab-wordpiece-v1 | algorithm WordPiece | vocabulary 29 | model_id not_applicable
   artifact sha256 32c569a1b07a637dd966493e7ed86ec8215b106d99db8de3e71772f8a30c46b0
   kind         | chars | words | tokens | unk | text -> tokens (ids)
   English      |    25 |     5 |      7 |   0 | 'The bakery opens at nine.' -> the bakery open ##s at nine . (12 13 14 27 15 16 4)
   merchant     |    17 |     3 |      3 |   0 | 'Maple Fern Bakery' -> maple fern bakery (17 18 13)
   spacing      |    20 |     2 |      5 |   0 | 'maple-fern   BAKERY!' -> maple - fern bakery ! (17 7 18 13 6)
   code         |    17 |     5 |      5 |   0 | 'total = price * 2' -> total = price * 2 (19 9 20 10 11)
   abbreviation |    16 |     3 |      4 |   1 | 'NRTH STAR CYCLES' -> [UNK] star cycle ##s (1 22 23 27)
   subwords     |    21 |     3 |      5 |   0 | 'Northstar Cycle Works' -> north ##star cycle work ##s (21 28 23 24 27)
   accent       |     4 |     1 |      1 |   1 | 'Café' -> [UNK] (1)
   Hindi        |    13 |     2 |      2 |   1 | 'नमस्ते दुनिया' -> नमस्ते [UNK] (26 1)
   empty        |     0 |     0 |      0 |   0 | '' -> (none) (-)
   whitespace   |     3 |     0 |      0 |   0 | '   ' -> (none) (-)
   These counts belong to this toy vocabulary only. They do not predict how any
   hosted model counts tokens, its context use or its cost.

4. Attention: one head, fixed Q/K/V, no training
   positions: 0=maple, 1=fern, 2=bakery
   shapes: Q (3, 2)  K (3, 2)  V (3, 2)
   scores = Q @ K.T / sqrt(2) (3, 3):
     maple   [ 0.7071   0.0000   0.7071]
     fern    [ 0.0000   0.7071   0.7071]
     bakery  [ 0.7071   0.7071   1.4142]
   weights, full attention (3, 3):
     maple   [ 0.4011   0.1978   0.4011]
     fern    [ 0.1978   0.4011   0.4011]
     bakery  [ 0.2483   0.2483   0.5035]
   output = weights @ V (3, 2):
     maple   [ 0.8022   0.5989]
     fern    [ 0.5989   0.8022]
     bakery  [ 0.7517   0.7517]
   causal mask (1 = allowed) (3, 3):
     maple   [ 1.0000   0.0000   0.0000]
     fern    [ 1.0000   1.0000   0.0000]
     bakery  [ 1.0000   1.0000   1.0000]
   weights, causal (3, 3):
     maple   [ 1.0000   0.0000   0.0000]
     fern    [ 0.3302   0.6698   0.0000]
     bakery  [ 0.2483   0.2483   0.5035]
   output, causal (3, 2):
     maple   [ 1.0000   0.0000]
     fern    [ 0.3302   0.6698]
     bakery  [ 0.7517   0.7517]
   With the causal mask, 'maple' sees only itself, so its output is exactly V[0].
   Attention mixes value rows by relevance. It does not decide that names match.

5. Ranking: lexical overlap vs hand-authored illustrative vectors
   vectors: hand_authored_illustrative_fixture, merchant-vectors-v1, dimension 5 (food_and_drink, transport, health, leisure, goods)
   All 6 queries and 12 pairs are ranked; nothing is fitted, so no split is needed. Scores never read labels.
   k=3, each query has 2 candidates, so effective k is 2. Rows: method, rank, candidate, score, label.
   q01 'Maple Fern Bakery' [train] positives: c01
     lexical            1  c01 'maple-fern bakery'              1.0000  match
     lexical            2  c02 'Maple Fern Brewery'             0.5000  NO MATCH
     illustrative_dense 1  c01 'maple-fern bakery'              1.0000  match
     illustrative_dense 2  c02 'Maple Fern Brewery'             0.9379  NO MATCH
   q02 'NRTH STAR CYCLES' [test] positives: c03
     lexical            1  c04 'North Star Cinemas'             0.2000  NO MATCH
     lexical            2  c03 'Northstar Cycle Works'          0.0000  match
     illustrative_dense 1  c03 'Northstar Cycle Works'          0.9915  match
     illustrative_dense 2  c04 'North Star Cinemas'             0.3587  NO MATCH
   q03 'Willow Creek Pharmacy' [validation] positives: c05
     lexical            1  c06 'Willow Creek Pharmacy Supplies' 0.7500  NO MATCH
     lexical            2  c05 'Willow Creek Chemist'           0.5000  match
     illustrative_dense 1  c06 'Willow Creek Pharmacy Supplies' 0.9990  NO MATCH
     illustrative_dense 2  c05 'Willow Creek Chemist'           0.9525  match
   q04 'Juniper Hill Grocers' [validation] positives: c07
     lexical            1  c07 'JUNIPER HILL GROCERS.'          1.0000  match
     lexical            2  c08 'Juniper Hall Grocers'           0.5000  NO MATCH
     illustrative_dense 1  c07 'JUNIPER HILL GROCERS.'          1.0000  match
     illustrative_dense 2  c08 'Juniper Hall Grocers'           0.9950  NO MATCH
   q05 'BLUE KETTLE CAFE' [test] positives: c09
     lexical            1  c10 'Blue Kestrel Cafe'              0.5000  NO MATCH
     lexical            2  c09 'The Blue Kettle Coffee House'   0.3333  match
     illustrative_dense 1  c09 'The Blue Kettle Coffee House'   0.9954  match
     illustrative_dense 2  c10 'Blue Kestrel Cafe'              0.9915  NO MATCH
   q06 'OAKRIDGE CABS' [train] positives: c11
     lexical            1  c12 'Oakridge Cables'                0.3333  NO MATCH
     lexical            2  c11 'Oak Ridge Taxi Co'              0.0000  match
     illustrative_dense 1  c11 'Oak Ridge Taxi Co'              0.9878  match
     illustrative_dense 2  c12 'Oakridge Cables'                0.1212  NO MATCH
   Macro averages over 6 queries at k=3:
     lexical            hit@3 1.000  precision@3 0.500  recall@3 1.000
     illustrative_dense hit@3 1.000  precision@3 0.500  recall@3 1.000
   Macro averages over 6 queries at k=1:
     lexical            hit@1 0.333  precision@1 0.333  recall@1 0.333
     illustrative_dense hit@1 0.833  precision@1 0.833  recall@1 0.833
   With 2 candidates and k=3 every list is returned, so hit@3 and recall@3 are
   always 1 and precision@3 always 0.5: those numbers carry no information here.
   Misleading top-1 results (rank 1 is labeled NO MATCH):
     q02 lexical: c04 'North Star Cinemas' score 0.2000, label NO MATCH
       why: shares the words ['star'] with the query
     q03 lexical: c06 'Willow Creek Pharmacy Supplies' score 0.7500, label NO MATCH
       why: shares the words ['creek', 'pharmacy', 'willow'] with the query
     q03 illustrative_dense: c06 'Willow Creek Pharmacy Supplies' score 0.9990, label NO MATCH
       why: its vector [0, 0, 0.9000, 0, 0.4500] points almost the same way as the query vector [0, 0, 0.9000, 0, 0.4000]: same kind of business, different merchant
     q05 lexical: c10 'Blue Kestrel Cafe' score 0.5000, label NO MATCH
       why: shares the words ['blue', 'cafe'] with the query
     q06 lexical: c12 'Oakridge Cables' score 0.3333, label NO MATCH
       why: shares the words ['oakridge'] with the query
   Relevant alias with no shared words:
     q02 'NRTH STAR CYCLES' vs c03 'Northstar Cycle Works': lexical 0.0000, illustrative_dense 0.9915
     q06 'OAKRIDGE CABS' vs c11 'Oak Ridge Taxi Co': lexical 0.0000, illustrative_dense 0.9878
   This is a fixture experiment on hand-written vectors, not a benchmark. The
   vectors were written to show these effects, so they cannot show which method
   is better. A high score is never proof that two merchants are the same.

Demo complete: all five stages ran on committed synthetic fixtures.
```

## Observations by stage

### D01: rule baseline

- Split by group with seed `20261221`: train `g01-bakery`, `g06-taxi`; validation
  `g03-pharmacy`, `g04-grocer`; test `g02-cycles`, `g05-cafe`. 4 pairs per split, 2 positive
  and 2 negative each. No group, query or normalized name appears in two splits.
- Validation: TP 1, FP 0, TN 2, FN 1; precision 1.000, recall 0.500, accuracy 0.750.
- Test: TP 0, FP 0, TN 2, FN 2; precision undefined (0 / 0), recall 0.000, accuracy 0.500.
- Always predicting "no match" on 1 match in 10 gives accuracy 0.900 and recall 0.000.
- Limitation: the rule misses every genuine alias (4 of 6 positives across all splits) and the
  splits are 4 pairs each, far too small to estimate any real performance.

### D02: similarity

- cosine: identical +1.0000, orthogonal +0.0000, opposite -1.0000, `[1, 0]` vs `[1, 1]`
  +0.7071; pure Python and NumPy agree. A zero vector raises `ValueError`.
- softmax `[2, 1, 0]` gives `[0.6652, 0.2447, 0.0900]`; softmax `[1000, 1000]` gives
  `[0.5000, 0.5000]`. Seeds 1 to 5 draw indices `[0, 2, 0, 0, 0]`.
- Limitation: these are formulas on given numbers; they say nothing about where good vectors
  come from, and a softmax weight is not a probability of truth.

### D03: tokens

- `Northstar Cycle Works` becomes `north ##star cycle work ##s` (5 tokens, 3 words).
- `NRTH STAR CYCLES` has 1 `[UNK]`; `Café` is 1 `[UNK]` because accents are kept;
  `नमस्ते दुनिया` gives one known token and one `[UNK]` (13 code points).
- Empty and whitespace-only texts give 0 tokens.
- Limitation: a 29-entry vocabulary; counts are not estimates for any hosted model, its
  context use or its cost.

### D04: attention

- Full attention weights for `maple`: `[0.4011, 0.1978, 0.4011]`, output `[0.8022, 0.5989]`.
- Causal attention for `maple`: weights `[1, 0, 0]`, output exactly `V[0]` = `[1, 0]`; masked
  future positions get weight 0 in every row.
- Limitation: hand-chosen Q, K and V, one head, no positional encoding, no training. It
  illustrates the arithmetic only.

### D05: ranking

- Sample: 6 queries, 12 pairs, 2 candidates per query, all queries from all three splits
  (nothing is fitted). Default k = 3, effective k = 2.
- k = 3: both methods hit@3 1.000, precision@3 0.500, recall@3 1.000. These carry no
  information because the whole candidate list is always returned.
- k = 1: lexical hit@1 0.333 (2 of 6), illustrative dense hit@1 0.833 (5 of 6). Precision@1
  and recall@1 equal hit@1 here because each query has exactly one positive.
- Misleading near match: for `q03` `Willow Creek Pharmacy`, both methods rank `c06`
  `Willow Creek Pharmacy Supplies` (label: no match) first: lexical 0.7500 (3 shared words),
  dense 0.9990 (same kind of business). `c08` `Juniper Hall Grocers` scores 0.9950 and is not a
  match.
- No shared words but relevant: `q02` vs `c03` (lexical 0.0000, dense 0.9915) and `q06` vs
  `c11` (lexical 0.0000, dense 0.9878).
- Limitation: the vectors were written by hand by someone who knew the labels, so they can
  favour one method by construction. This is not learned semantic retrieval, not a benchmark
  and not evidence that one method is better.

## What this evidence does not establish

- Nothing about real merchant matching, real embeddings, any hosted model or production use.
- No calibrated confidence: no score here is a probability that a match is true.
- No generalization: the sample is tiny and hand-designed.
- Learner evidence (recall answers, time spent, completion) is recorded separately; these
  tests and runs do not show that anyone has learned the material.
