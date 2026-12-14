# Week 03: ML intuition, transformers and embeddings

## The task

A bank statement line says `NRTH STAR CYCLES`. Your merchant list has `Northstar Cycle Works`
and `North Star Cinemas`. Which one is it? People answer this kind of question all the time,
and so do the AI systems this lab builds towards. This week you look inside the basic
machinery those systems use, on that one small merchant matching problem:

1. **A rule baseline and honest evaluation.** A fixed rule decides "same merchant or not"
   for 12 labeled pairs. You split the pairs into train, validation and test sets and measure
   the rule with a confusion matrix, precision, recall and accuracy.
2. **Similarity.** You compute word overlap and the cosine of two vectors by hand and in
   code, and turn scores into a softmax distribution.
3. **Tokens.** A real tokenizer library splits text into token IDs using a tiny vocabulary
   that lives in this repository.
4. **Attention.** You follow one attention head on three fixed positions, with and without a
   causal mask.
5. **Ranking.** You rank each query's candidates two ways, by word overlap and by small
   hand-written vectors, and see where each one puts a wrong merchant first.

The expected result is not "the best matcher". It is a clear picture of what each number
means and what it does not prove: a high similarity score or a softmax weight is never proof
that two names are the same merchant.

Ground rules for this week:

- **CPU only, free, offline.** Everything runs on an ordinary laptop processor. After the
  one-time install, nothing uses the network.
- **Synthetic data only.** Every merchant name is invented for this lab.
- **Fixture-only.** No pretrained model, no model weights, no downloads, no paid service.
  The tokenizer vocabulary and the vectors are small files written by hand and committed.

This guide is written for complete beginners and fresh graduates. No prior programming or
mathematics knowledge is assumed. Every term is explained in plain words when it first
appears, and they are collected in [Key words](#key-words). If you have never used Python
or a terminal, read [the Week 01 guide](../week01/README.md) first, then
[the Week 02 guide](../week02/README.md).

Some sections add a short aside that starts with "If you know Kotlin". They are optional:
skip them if Kotlin means nothing to you.

## Contents

1. [Quick start](#quick-start)
2. [Key words](#key-words)
3. [What you will learn](#what-you-will-learn)
4. [Prerequisites](#prerequisites)
5. [Setup from a fresh clone](#setup-from-a-fresh-clone)
6. [Expected output](#expected-output)
7. [How the code fits together](#how-the-code-fits-together)
8. [File by file walkthrough](#file-by-file-walkthrough)
9. [Common errors and fixes](#common-errors-and-fixes)
10. [Recap](#recap)
11. [Limitations](#limitations)
12. [Recall questions](#recall-questions)
13. [What comes next](#what-comes-next)

## Quick start

You need git and uv installed (see [Prerequisites](#prerequisites)). Open a terminal and
type each command, one at a time:

```bash
git clone https://github.com/synchz/agentic-ai-engineering-lab.git
cd agentic-ai-engineering-lab
git checkout week-03
uv sync --locked
uv run --locked python -m labs.week03.demo
uv run --locked pytest -q tests/week03
```

**Important:** the `week-03` tag is created only when this week is released. Until then,
`git checkout week-03` fails because the tag does not exist yet. Reviewers use the pull
request branch instead:

```bash
git checkout feat/w03-ml-transformers-embeddings
```

`uv sync --locked` needs internet once, to download Python and the free packages listed in
`uv.lock`. After that, the demo and the tests need no network at all.

What each command does is explained in [Setup from a fresh clone](#setup-from-a-fresh-clone).

## Key words

Tools and project words:

- **Terminal**: a window where you type commands instead of clicking.
- **Git**: a tool that records every change to a project folder (a **repository**). A
  **branch** is a named line of changes that can keep moving. A **tag** is a fixed label on
  one snapshot that never moves; `week-03` will mark the finished Week 03 code.
- **Python**: the programming language of this lab. **uv** is the tool that installs Python
  and the libraries the project needs, and runs commands inside the project.
- **Dependency lock**: the file `uv.lock` lists the exact version of every library. `--locked`
  tells uv to use exactly those versions, so your run matches the recorded one.
- **Module**: one Python file you can import, such as `agentic_ai_lab.models.similarity`.
  `python -m labs.week03.demo` runs the module `labs/week03/demo.py`.
- **pytest**: the tool that runs the **tests**, small programs that call the real code and
  check the answers.
- **Fixture**: a fixed input file committed for tests and demos. This week's fixtures are in
  `fixtures/synthetic/week03/`.

Machine learning words:

- **Label**: the correct answer for one example, written by a person. Here, `is_match` says
  whether two names are the same merchant.
- **Feature**: something measurable about an example that a method uses to decide, such as
  "how many words do the two names share".
- **Weights**: numbers inside a model that are adjusted while it learns. A **neuron** adds up
  its inputs times their weights, plus a **bias** (an extra adjustable number). A **layer** is
  many neurons side by side; a network stacks layers.
- **Training**: adjusting weights so the model's answers get closer to the labels. A **loss**
  is the number that measures how wrong the answers are; training tries to make it smaller.
  **Fine-tuning** is extra training of an already trained model on a narrower task.
- **Inference**: using a model with its weights frozen, to answer new inputs. Nothing is
  learned during inference.
- **Supervised learning** learns from labeled examples. **Self-supervised** learning makes its
  own labels from raw data; **next-token prediction** (guess the next piece of text) is the
  self-supervised task large language models are pretrained on. **Unsupervised** learning
  finds structure without any labels.
- **Train, validation and test sets**: three separate parts of the labeled data. The train set
  is for learning, the validation set is for choosing settings, and the **held-out test set**
  is looked at once, at the end, to estimate how the method does on data it has never seen.
- **Leakage**: when information from the test set sneaks into training or tuning, for example
  the same merchant appearing in both. Leakage makes results look better than they really are.
- **TP, FP, TN, FN**: true positive (said match, was a match), false positive (said match, was
  not), true negative (said no, was not), false negative (said no, was a match). Together they
  form the **confusion matrix**.
- **Precision**: of everything called a match, the share that really was one: TP / (TP + FP).
  **Recall**: of all real matches, the share that was found: TP / (TP + FN). **Accuracy**: the
  share of all answers that were right: (TP + TN) / N.

Vector and similarity words:

- **Vector**: a list of numbers, such as `[0.9, 0.0, 0.3]`. Each position is a **dimension**.
- **Dot product**: multiply the two vectors position by position and add up the results.
- **Norm** (length): the square root of a vector's dot product with itself.
- **Cosine similarity**: dot product divided by both norms. It measures direction only: 1
  means same direction, 0 means the vectors are orthogonal (at a right angle), -1 means
  opposite. A cosine of 0 says nothing about whether the two items are related.
- **Jaccard overlap**: shared words divided by all distinct words of the two names.
- **Logit**: a raw score before it is turned into a probability-like weight.
- **Softmax**: turns a list of logits into positive weights that add up to 1. Bigger logits
  get bigger weights.
- **Embedding**: a vector that a trained model produces for a piece of text. This lab has no
  trained model, so its vectors are written by hand and called **illustrative**.

Tokenizer and transformer words:

- **Token**: a piece of text the tokenizer produces, such as a word, part of a word or a
  punctuation mark. Each token has a **token ID**, its number in the **vocabulary** (the
  tokenizer's list of known pieces).
- **Q, K, V** (query, key, value): in attention, each position has a query (what it is
  looking for), a key (what it offers to be matched against) and a value (the information it
  passes on when chosen).
- **Masking**: hiding some positions from attention. A **causal mask** hides later positions,
  so each position only sees itself and earlier ones.
- **Top-k**: the first k results of a ranking.
- **Uncertainty**: how unsure an answer is. A score or a softmax weight is not a measured
  uncertainty, and it is never the probability that an answer is true.

## What you will learn

- **Training vs inference and honest evaluation (D01).** Why the test set stays untouched,
  how a group split prevents leakage, and why accuracy can look fine while recall is zero.
- **Vectors and similarity (D02).** How to calculate a cosine by hand, why only direction
  matters, what a negative cosine means, and why softmax subtracts the largest logit first.
- **Tokens are not characters or words (D03).** A real tokenizer library splits text by its
  vocabulary and rules. Unknown words turn into `[UNK]` and their information is lost.
- **Attention step by step (D04).** Scores from Q and K, scaling, masking, softmax, and a
  weighted sum of V, with every matrix shape written out.
- **Ranking is not truth (D05).** Two ranking methods on the same candidates, the metrics
  hit@k, precision@k and recall@k, and a wrong merchant ranked first with a cosine of 0.9990.

## Prerequisites

- **git**: install from <https://git-scm.com/downloads>.
- **uv**: install by following <https://docs.astral.sh/uv/getting-started/installation/>.
- **Python 3.12**: you do not need to install it yourself; `uv sync` downloads a matching
  Python if your machine does not have one.

Check the tools from any terminal (Windows PowerShell, macOS Terminal or a Linux shell):

```bash
git --version
uv --version
```

Each prints a version number. If you see "command not found" or "is not recognized", see
[Common errors and fixes](#common-errors-and-fixes).

You should know the Week 01 ideas (typed Python, dataclasses, tests) and the Week 02 idea of a
data contract (strict validation with clear errors). Both are explained from the start in
[the Week 01 guide](https://github.com/synchz/agentic-ai-engineering-lab/blob/week-01/labs/week01/README.md)
and
[the Week 02 guide](https://github.com/synchz/agentic-ai-engineering-lab/blob/week-02/labs/week02/README.md).
No maths beyond adding and multiplying is needed; every formula is worked by hand below.

## Setup from a fresh clone

Run these one at a time. Every command after `cd` runs from the **repository root**, the
folder that contains `pyproject.toml`.

```bash
# 1. Get the code
git clone https://github.com/synchz/agentic-ai-engineering-lab.git
cd agentic-ai-engineering-lab

# 2. Check out Week 03 (the tag exists only after release, see below)
git checkout week-03

# 3. Install the exact versions from uv.lock
uv sync --locked

# 4. Run the demo
uv run --locked python -m labs.week03.demo

# 5. Run the Week 03 tests
uv run --locked pytest -q tests/week03
```

- `git clone ...` downloads the project into a new folder `agentic-ai-engineering-lab`.
- `cd agentic-ai-engineering-lab` moves the terminal into that folder.
- `git checkout week-03` switches to the fixed Week 03 snapshot. **The `week-03` tag is
  created only when this week is released.** Until then, use
  `git checkout feat/w03-ml-transformers-embeddings`, the pull request branch under review.
  Git prints a "detached HEAD" note for a tag; that is expected and harmless.
- `uv sync --locked` creates a `.venv` folder and installs the libraries. This is the only step
  that needs internet. This week adds two free libraries: `tokenizers` (Apache-2.0), the
  Hugging Face tokenizer library, and `numpy` (BSD-3-Clause), for arrays and matrices.
  `tokenizers` brings in `huggingface-hub` as its own dependency, but this lab never calls it
  and never downloads anything.
- `uv run --locked python -m labs.week03.demo` runs the demo. `uv run` uses the project's
  `.venv`, so the libraries are found.
- `uv run --locked pytest -q tests/week03` runs only this week's tests. `-q` keeps it short.

Real output of `uv sync --locked` in a working copy that is already installed (a fresh clone
also lists every package it installs):

```text
Resolved 37 packages in 1ms
Checked 35 packages in 0.34ms
```

## Expected output

This is the real output of `uv run --locked python -m labs.week03.demo` on the review branch.
Version numbers may differ on a newer release; every other line is the same on every machine,
because nothing is random and nothing is timed.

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

Real output of `uv run --locked pytest -q tests/week03` (each dot is one passing test; the time
differs on your machine):

```text
........................................................................ [ 26%]
........................................................................ [ 53%]
........................................................................ [ 79%]
.......................................................                  [100%]
271 passed in 0.59s
```

How to read the demo, one stage at a time, is in the
[File by file walkthrough](#file-by-file-walkthrough).

## How the code fits together

```text
fixtures/synthetic/week03/
  merchant_pairs.json ----> ml_baseline.load_pairs ----> 12 MerchantPair rows (with labels)
                                   |
        +--------------------------+--------------------------------+
        |                                                           |
   D01  split_pairs(seed) -> train | validation | test         D05  rank_candidates
        predict_rule (fixed, no weights)                            lexical: similarity.lexical_overlap
        classification_metrics -> TP FP TN FN, P, R, accuracy       dense:   similarity.cosine_similarity
                                                                             on merchant_vectors.json
   D02  similarity: cosine, Jaccard, softmax, seeded sample          compare_rankings -> hit@k, P@k, R@k
                                                                    (labels only used AFTER scoring)
  tokenizer.json ---> token_experiment.load_tokenizer
   D03                inspect_text -> tokens, token IDs, counts, [UNK] count

  fixed Q, K, V in demo.py ---> attention.scaled_dot_product_attention
   D04                           scores (n, m) -> mask -> softmax -> weights (n, m) -> output (n, d_v)

labs/week03/demo.py runs D01 to D05 in order and prints everything.
```

The four paths are separate on purpose. The tokenizer does not feed the vectors, and the
vectors do not come from the tokenizer or from attention. In a real language model those parts
are connected and trained together; here each one is a small, hand-built illustration.

## File by file walkthrough

### Files

| File | Stage | What it holds |
| ---- | ----- | ------------- |
| `src/agentic_ai_lab/models/ml_baseline.py` | D01 | `MerchantPair`, `load_pairs`, `split_pairs`, `normalize_name`, `predict_rule`, `classification_metrics` |
| `src/agentic_ai_lab/models/similarity.py` | D02 | `lexical_overlap`, `cosine_similarity`, `cosine_similarity_numpy`, `softmax`, `sample_index` |
| `src/agentic_ai_lab/models/token_experiment.py` | D03 | `load_tokenizer`, `inspect_text`, tokenizer ID and settings |
| `src/agentic_ai_lab/models/attention.py` | D04 | `scaled_dot_product_attention`, `AttentionResult` |
| `src/agentic_ai_lab/models/embedding_experiment.py` | D05 | `load_vectors`, `rank_candidates`, `compare_rankings` |
| `labs/week03/demo.py` | D06 | Runs all five stages and prints the results |
| `labs/week03/build_tokenizer.py` | D03 | Builds `tokenizer.json` from a hand-written vocabulary |
| `fixtures/synthetic/week03/merchant_pairs.json` | D01, D05 | 12 labeled pairs in 6 groups |
| `fixtures/synthetic/week03/merchant_vectors.json` | D05 | 18 hand-written 5-dimensional vectors |
| `fixtures/synthetic/week03/tokenizer.json` | D03 | The WordPiece tokenizer artifact `lab-wordpiece-v1` |
| `tests/week03/` | all | One test file per stage, plus `test_week03_demo.py` |

No module reads a file or the network when it is imported. Files are read only inside the
`load_*` functions, and only the demo calls them.

### D01: a rule baseline, a group split and honest metrics

`src/agentic_ai_lab/models/ml_baseline.py`:

```python
def predict_rule(query: str, candidate: str) -> bool:
    """Fixed rule: a match only if both names are equal after normalization.

    A name that normalizes to nothing never matches: no evidence is not a match.
    """
    left = normalize_name(query)
    right = normalize_name(candidate)
    return bool(left) and left == right
```

**What it does.** `normalize_name` lowercases the text (with `casefold`), turns every
character that is not a letter or digit into a space, and squeezes spaces, so
`maple-fern bakery` and `Maple Fern Bakery` both become `maple fern bakery`. The rule says
"match" only when the two normalized names are equal.

**The special technique: a group split.** Each pair belongs to a group (one query scenario).
`split_pairs` shuffles the sorted group IDs with `random.Random(seed)` and gives whole groups
to test, validation and train:

```python
    random.Random(seed).shuffle(order)
    per_holdout = len(order) // 3
    test_groups = set(order[:per_holdout])
    validation_groups = set(order[per_holdout : 2 * per_holdout])
```

**Why it matters.** If you split row by row, `NRTH STAR CYCLES` could sit in train and in test
at the same time. Anything that memorised it in training would then look clever on the test,
which is leakage. Splitting by group, and refusing any normalized name that appears in two
groups, keeps the test set unseen. The seed `20261221` was fixed before any result was looked
at, and the same seed always gives the same split.

**Training vs inference here.** This rule has no weights, so nothing is trained. It is
applied to the validation and test pairs exactly as a frozen model is applied at inference.
A trained model would first fit its weights on the train set, then be frozen and applied the
same way. A model that simply memorises the merchant names it saw in training fits them
perfectly but fails on new names: that is **overfitting**.

**Hand-worked confusion matrix** (a made-up example, not run output; it is checked in
`test_hand_worked_confusion_matrix`):

| Pair | Label | Prediction | Outcome |
| ---- | ----- | ---------- | ------- |
| 1 | match | match | TP |
| 2 | match | no | FN |
| 3 | no | no | TN |
| 4 | no | no | TN |
| 5 | no | match | FP |

TP = 1, FP = 1, TN = 2, FN = 1. Precision = 1 / (1 + 1) = 0.5. Recall = 1 / (1 + 1) = 0.5.
Accuracy = (1 + 2) / 5 = 0.6.

**What the demo showed** (from the output above):

```text
   test metrics: TP=0 FP=0 TN=2 FN=2 | precision undefined recall 0.000 accuracy 0.500 (n=4)
   Always 'no match' on test: TP=0 FP=0 TN=2 FN=2 | precision undefined recall 0.000 accuracy 0.500 (n=4)
   Always 'no match' on 1 match in 10: TP=0 FP=0 TN=9 FN=1 | precision undefined recall 0.000 accuracy 0.900 (n=10)
```

- On the test split the rule never says "match", so TP + FP = 0 and precision is 0 / 0. The
  code returns `None` and prints `undefined`, never 0 or 100%.
- Both test positives are genuine aliases (`Northstar Cycle Works`, `The Blue Kettle Coffee
  House`) that the rule misses: recall is 0.
- A rule that always says "no match" scores 0.900 accuracy on a set with 1 match in 10, and
  finds nothing. Accuracy alone hides poor recall when matches are rare.
- The rule was fixed before the test split was scored, and nothing was changed after. A test
  (`test_predictions_do_not_use_labels`) flips every test label and checks the predictions do
  not change.

Run just this stage's tests: `uv run --locked pytest -q tests/week03/test_ml_baseline.py`.

If you know Kotlin: `MerchantPair` is a `@dataclass(frozen=True)`, the Python version of a
Kotlin `data class` with only `val` properties, and `__post_init__` plays the role of an
`init { require(...) }` block.

### D02: vectors, cosine and softmax

`src/agentic_ai_lab/models/similarity.py`:

```python
    a = _scale(a, "left")
    b = _scale(b, "right")
    dot = math.fsum(x * y for x, y in zip(a, b, strict=True))
    result = dot / (math.hypot(*a) * math.hypot(*b))
    return max(-1.0, min(1.0, result))
```

**What it does.** Cosine = dot product / (norm of left x norm of right). Before that,
`_scale` divides each vector by its largest absolute value, and rejects a vector of all zeros.

**By hand.** Take `[1, 0]` and `[1, 1]`.

- Dot product: 1 x 1 + 0 x 1 = 1.
- Norms: the norm of `[1, 0]` is the square root of (1 x 1 + 0 x 0) = 1. The norm of `[1, 1]`
  is the square root of 2, about 1.4142.
- Cosine: 1 / (1 x 1.4142) = 0.7071. The demo prints `+0.7071`.
- `[1, 0]` and `[0, 1]`: dot product 0, so cosine 0. They point at a right angle.
- `[1, 0]` and `[-1, 0]`: dot product -1, cosine -1. They point in opposite directions. A
  negative cosine means "opposite on these dimensions", not "very different merchants".
- `[1, 0]` and `[5, 0]`: cosine 1. Length does not matter, only direction.

**The special technique.** Scaling first keeps the direction the same but stops overflow:
`[1e300, 1e300]` would square to infinity without it (tested in `test_cosine_values`). Values
that are not finite numbers, booleans, text, an integer too large for a float (such as
10 to the power 400) and a zero vector all raise `ValueError` instead of quietly returning 0. `cosine_similarity_numpy` computes the same cosine with NumPy arrays,
and the demo prints both side by side so you can compare the two styles.

**Softmax.** `softmax([2, 1, 0])` gives `[0.6652, 0.2447, 0.0900]`. The code subtracts the
largest logit first, because e to the power 1000 does not fit in a float. After subtracting,
`softmax([1000, 1000])` is computed as `softmax([0, 0])` = `[0.5, 0.5]`. The weights say how
the scores compare with each other. They are not the chance that any answer is true.

**Seeded sampling.** `sample_index(probabilities, seed=...)` draws an index with its own
`random.Random(seed)`, so the same seed gives the same draw and the global random state is
never touched. Language models usually pick each next token with a weighted random draw like
this one (generation is **stochastic**), which is why the same prompt can give different
answers.

**Jaccard.** `lexical_overlap("Maple Fern Bakery", "Maple Fern Brewery")` shares
`maple` and `fern` out of four distinct words: 2 / 4 = 0.5. Two names with no words at all
score 0.0: no evidence is not a match.

Run: `uv run --locked pytest -q tests/week03/test_similarity.py`.

### D03: tokens with a real tokenizer and a tiny vocabulary

`src/agentic_ai_lab/models/token_experiment.py`:

```python
    encoding = tokenizer.tokenizer.encode(text, add_special_tokens=False)
    tokens = tuple(encoding.tokens)
    ids = tuple(encoding.ids)
```

**What it does.** `load_tokenizer` reads `fixtures/synthetic/week03/tokenizer.json` when it
is called (never on import), loads it with `tokenizers.Tokenizer.from_str` and refuses it
unless its SHA-256 digest equals `EXPECTED_TOKENIZER_SHA256`, so an edited file is never
reported as `lab-wordpiece-v1`. `inspect_text` encodes one text and reports
`char_count`, `word_count`, `tokens`, `token_ids`, `token_count`, `unknown_count` and the
tokenizer ID.

**The tokenizer `lab-wordpiece-v1`.**

| Setting | Value |
| ------- | ----- |
| Library | `tokenizers` 0.23.3 (Apache-2.0) |
| Algorithm | WordPiece: take the longest known piece from the start of a word, continue with `##` pieces |
| Normalization | Unicode NFKC, then lowercase. Accents are kept, so `café` is not `cafe` |
| Pre-tokenization | split on whitespace and on every punctuation character |
| Special tokens | `[PAD]`, `[UNK]`, `[CLS]`, `[SEP]` are in the vocabulary; none is ever added automatically |
| Unknown words | a word the vocabulary cannot build becomes one `[UNK]` |
| Vocabulary | 29 hand-written entries, in `labs/week03/build_tokenizer.py` |
| Artifact SHA-256 | `32c569a1b07a637dd966493e7ed86ec8215b106d99db8de3e71772f8a30c46b0` |
| Model ID | not applicable: there is no model |

**The special technique: subwords.** `Northstar` is not in the vocabulary, but `north` and
`##star` are, so it becomes `north ##star`. `Works` becomes `work ##s`. `NRTH` cannot be built
from any pieces, so it becomes `[UNK]` (ID 1) and the tokenizer loses what it said.

**Why it matters.** Token counts depend on the vocabulary and rules, not just on characters
or words. Look at the demo table:

- `'maple-fern   BAKERY!'` is 20 characters, 2 whitespace-separated words and 5 tokens.
- The code `total = price * 2` has 5 words and 5 tokens, each symbol on its own.
- `'नमस्ते दुनिया'` (Hindi for "hello world") is 13 characters by Python's count (code points,
  not visible letters), 2 words and 2 tokens: one known word and one `[UNK]`.
- The empty text and the whitespace-only text both give 0 tokens.

This vocabulary is incomplete on purpose. Its counts say nothing about how any hosted model
counts tokens, how much context a text uses or what it costs.

**Tokens, embeddings and weights.** A tokenizer only turns text into IDs. A trained model then
looks up a learned vector (an embedding) for each ID, and its weights turn those vectors into
predictions. Different models use different tokenizers, so the same text gives different
token counts. This lab has the tokenizer step only.

**The artifact.** `labs/week03/build_tokenizer.py` builds the tokenizer from the vocabulary
and writes the file:

```bash
uv run --locked python -m labs.week03.build_tokenizer
```

```text
Wrote fixtures/synthetic/week03/tokenizer.json
```

`test_build_script_reproduces_committed_artifact` rebuilds it in memory and compares bytes,
`test_committed_artifact_digest_is_fixed` pins the SHA-256 digest, and
`test_modified_artifact_is_rejected_by_digest` checks that a one-byte change is refused.

Run: `uv run --locked pytest -q tests/week03/test_token_experiment.py`.

### D04: one attention head on fixed numbers

`src/agentic_ai_lab/models/attention.py`:

```python
    # Masked cells become -inf only inside this function; exp(-inf) is exactly 0.
    masked = np.where(allowed, scores, -np.inf)
    shifted = masked - masked.max(axis=1, keepdims=True)
    exps = np.where(allowed, np.exp(shifted), 0.0)
    weights = exps / exps.sum(axis=1, keepdims=True)
```

**What it does.** For the three positions `maple`, `fern`, `bakery`, the demo supplies a
query, a key and a value row each. Then:

```text
Q (3, 2)   K (3, 2)   V (3, 2)          rows = positions, columns = numbers per position
   |          |
   +-- Q @ K.T / sqrt(2) --> scores (3, 3)   how well each query matches each key
                               |
                  causal mask? (hide keys to the right)
                               |
                  softmax per row --> weights (3, 3)   each row adds up to 1
                               |
                  weights @ V  -----> output (3, 2)    a weighted mix of value rows
```

**By hand, row `maple`.** Its query `[1, 0]` against the keys `[1, 0]`, `[0, 1]`, `[1, 1]`
gives dot products 1, 0, 1. Divided by the square root of 2 (the key size is 2): 0.7071, 0,
0.7071. Softmax gives 0.4011, 0.1978, 0.4011. The output is 0.4011 x `[1, 0]` + 0.1978 x
`[0, 1]` + 0.4011 x `[1, 1]` = `[0.8022, 0.5989]`, as the demo prints.

**The special technique: the causal mask.** With `causal=True`, position i may only look at
positions 0 to i. Masked scores become minus infinity before the softmax, so their weight is
exactly 0. `maple` then sees only itself: its weights are `[1, 0, 0]` and its output is exactly
`V[0]` = `[1, 0]`. This is how a decoder-only language model reads text: each position sees
only what came before, which is what next-token prediction needs.

**Why scaling.** Dividing by the square root of the key size keeps scores from growing as
vectors get longer; very large scores make softmax put almost all weight on one position.

**What is not here.** A real transformer learns the numbers that produce Q, K and V from
training. It adds **positional encoding** (information about word order, because attention
alone does not know which position comes first); runs several heads side by side
(**multi-head attention**), each with its own learned projections; and wraps every attention
step with a **residual connection** (adding the input back), a **feed-forward** layer and
**normalization**. A model is first **pretrained** on next-token prediction, then
**post-trained** (fine-tuned on instructions and feedback, often called alignment) to follow
requests. None of that is implemented here; positional information is only described.

Attention scores how relevant each key is and mixes the values. It never decides that two
merchant names are the same; that would need labels and a separate decision.

**A context limit.** A model can only attend to the tokens inside its context window. Text
outside it is simply not seen, however relevant it is.

**Choosing a model (hypothetical note).** A simple extraction task, such as pulling a date
from a short line, may suit a small, fast and cheap model. A difficult reasoning task may need
a larger model, with more latency and cost. Also weigh the context length you need, whether
you need images or audio (modalities), and how you will check uncertain answers. These are
trade-offs to consider, not measured numbers for any provider.

If you know Kotlin: `AttentionResult` holds read-only NumPy arrays, close to returning
`List` instead of `MutableList`: the caller can look but not change.

Run: `uv run --locked pytest -q tests/week03/test_attention.py`.

### D05: lexical vs illustrative dense ranking

`src/agentic_ai_lab/models/embedding_experiment.py`:

```python
    scored = [(_score(pair, vectors, method), pair) for pair in pool]
    scored.sort(key=lambda item: (-item[0], item[1].candidate_id))
```

**What it does.** For one query, every candidate gets a score: `lexical` uses Jaccard word
overlap, `illustrative_dense` uses the cosine of the two hand-written vectors. Candidates are
sorted by score, highest first, and ties go to the smaller candidate ID, so the order never
depends on luck. `_score` never reads the label; labels are used only afterwards to count
hits.

**The vectors.** `merchant_vectors.json` has provenance `hand_authored_illustrative_fixture`,
version `merchant-vectors-v1`, 5 dimensions named `food_and_drink`, `transport`, `health`,
`leisure` and `goods`. Each number says roughly how strongly a name suggests that kind of
business. They describe the kind of business, never the exact merchant, and they were written
after the labels to make the effects visible.

**Retrieval metrics** (per query, then averaged over queries):

- hit@k: 1 if any real match is in the top k, else 0.
- precision@k: real matches returned / candidates returned.
- recall@k: real matches returned / real matches in that query's list.

These are different from the D01 metrics: D01 judges one yes or no per pair, D05 judges the
order of a list.

**What the demo showed.** At k = 1, lexical put the right merchant first for 2 of 6 queries
(0.333) and the illustrative vectors for 5 of 6 (0.833). At k = 3 both score 1.000, 0.500 and
1.000, because each query has only 2 candidates, so the whole list is always returned and the
numbers say nothing.

- **No shared words, still relevant:** `OAKRIDGE CABS` and `Oak Ridge Taxi Co` share no word
  (lexical 0.0000), but both vectors point at "transport" (cosine 0.9878).
- **The misleading near match:** for `Willow Creek Pharmacy`, both methods rank
  `Willow Creek Pharmacy Supplies` first. It is a different business. Lexically it shares
  three words; its vector `[0, 0, 0.9, 0, 0.45]` points almost the same way as the query
  `[0, 0, 0.9, 0, 0.4]`, cosine 0.9990. Same kind of business, different merchant.
- `Juniper Hall Grocers` scores 0.9950 against `Juniper Hill Grocers` and is not a match.

A cosine of 0.99 is not proof. The vectors were written by a person to show these effects, so
this comparison cannot show that one method is better than the other.

**Dense vs lexical, in words.** Lexical retrieval finds names that share words. Dense
retrieval finds names whose vectors point the same way, which can catch an abbreviation with
no shared words but also pulls in lookalikes of the same kind. A language model has the same
weakness on a larger scale: it produces the most plausible continuation, and when that is
wrong but fluent it is called a **hallucination**. A confident score is not a check.

Run: `uv run --locked pytest -q tests/week03/test_embedding_experiment.py`.

## Common errors and fixes

Each error below was reproduced on the review branch, except the missing-uv case, which
depends on your system. Folder paths are shortened to `/path/to/` and
temporary folders to `/tmp/tmpXXXXXXXX/`; the rest of each message is exactly as it appeared.

### `No module named 'labs'`: wrong folder

Running the demo from inside `labs/week03` instead of the repository root:

```text
/path/to/agentic-ai-engineering-lab/.venv/bin/python: Error while finding module specification for 'labs.week03.demo' (ModuleNotFoundError: No module named 'labs')
```

Fix: `cd` to the folder that contains `pyproject.toml` and run the command again.

### `uv: command not found` or `uv is not recognized`

uv is not installed, or the terminal was opened before it was installed. Install it from
<https://docs.astral.sh/uv/getting-started/installation/>, then open a new terminal and check
`uv --version`.

### Missing libraries

Running the demo with the system Python, without `uv run` (last lines):

```text
  File "/path/to/agentic-ai-engineering-lab/labs/week03/demo.py", line 18, in <module>
    from agentic_ai_lab.models.attention import scaled_dot_product_attention
ModuleNotFoundError: No module named 'agentic_ai_lab'
```

The system Python knows nothing about the project's `.venv`, where the lab package, `numpy`
and `tokenizers` are installed. Fix: run `uv sync --locked` once, and always start commands
with `uv run --locked`.

### Unsupported Python

Forcing Python 3.11:

```text
Using CPython 3.11.18
error: The requested interpreter resolved to Python 3.11.18, which is incompatible with the project's Python requirement: `>=3.12` (from `project.requires-python`)
```

Fix: drop the `--python` option. uv picks or downloads Python 3.12 by itself.

### A malformed or edited fixture

The demo checks every fixture before printing anything. Reproduced by pointing `demo.main()`
at a copy of the fixtures folder with one change each. The changes, in order: the first
`"is_match": true` became `"is_match": "true"`; the colon after the last `"is_match"` was
deleted; the values of `c01` became `[0, 0, 0, 0, 0]`; the first value of `c01` became a 1
followed by 400 zeros; a second `"is_match"` key was added to the first pair.

```text
error: /tmp/tmpXXXXXXXX/week03/merchant_pairs.json: pairs[0]: field 'is_match' must be true or false
error: /tmp/tmpXXXXXXXX/week03/merchant_pairs.json: malformed JSON at line 112 column 18: Expecting ':' delimiter
error: /tmp/tmpXXXXXXXX/week03/merchant_vectors.json: vectors[1] (c01): field 'values' must not be all zeros
error: /tmp/tmpXXXXXXXX/week03/merchant_vectors.json: vectors[1] (c01): field 'values' contains a number too large to convert to a float (the limit is about 1.798e+308); use smaller values
error: /tmp/tmpXXXXXXXX/week03/merchant_pairs.json: pairs[0]: duplicate key 'is_match'; each key may appear only once in an object
```

Each run exits with code 1 and prints no results. Fix the named file, row and field, or
restore the original with `git checkout -- fixtures/synthetic/week03/`. A key written twice
in one object is always an error: plain `json.loads` would keep the last value without a
word, so the loaders refuse it instead of guessing which value you meant.

### The tokenizer artifact is missing

```text
error: /tmp/tmpXXXXXXXX/week03/tokenizer.json: tokenizer artifact not found; restore it with git, or rebuild it with: uv run python -m labs.week03.build_tokenizer
```

The code never guesses a token count from characters. Fix: restore the file with git, or
rebuild it with the command in the message.

### The tokenizer artifact was edited

Reproduced by renaming the vocabulary entry `cafe` to `cafx` in a copy of `tokenizer.json`:

```text
error: /tmp/tmpXXXXXXXX/week03/tokenizer.json: tokenizer artifact does not match lab-wordpiece-v1 (sha256 2318faaac336e5a7839c65e4d2b4b82a70e64e7f610e8de0d7874a04cacca4ac, expected 32c569a1b07a637dd966493e7ed86ec8215b106d99db8de3e71772f8a30c46b0); restore it with git, or rebuild it with: uv run python -m labs.week03.build_tokenizer. If you changed the vocabulary on purpose, update EXPECTED_TOKENIZER_SHA256 in token_experiment.py
```

`load_tokenizer` compares the SHA-256 of the file with `EXPECTED_TOKENIZER_SHA256`. Any other
bytes, even one extra space, would make every count in this guide describe a different
tokenizer under the name `lab-wordpiece-v1`, so the file is refused. Fix: restore the file
with git or rebuild it.

### Lots of `[UNK]` tokens

Not an error: the vocabulary has only 29 entries. `NRTH`, `Café` and `दुनिया` are not in it.
Every `[UNK]` loses the original word, and `unknown_count` tells you how many there were. To
experiment, add a piece to `VOCABULARY` in `build_tokenizer.py` and rebuild. The demo then
refuses the new file, and `test_committed_artifact_digest_is_fixed` fails, until you update
`EXPECTED_TOKENIZER_SHA256` in `src/agentic_ai_lab/models/token_experiment.py` and the digest
in the test.

### A zero vector

```text
ValueError: cosine is undefined for a zero vector (left)
```

A vector of all zeros has no direction, so there is no angle to measure. The code refuses
instead of returning 0. Fix: give the vector at least one non-zero number.

### An invalid k

```text
ValueError: k must be a positive integer, got 0
```

k is how many results you want, so it must be 1 or more. A k larger than the candidate list
is allowed and returns the whole list; check the length for the effective k.

### A causal mask with the wrong shapes

```text
ValueError: causal self-attention needs as many query rows as key rows, got 1 and 2
```

A causal mask compares each position with the positions before it in the same sequence, so Q
and K need the same number of rows. Fix: pass one row per position for both, or use
`causal=False`.

### Treating a score as the truth

Not an exception, the most important mistake of the week. A cosine of 0.9990, a Jaccard of
0.75 or a softmax weight of 0.67 is a ranking signal. In this lab the top-scored candidate
for `Willow Creek Pharmacy` is the wrong merchant. Never merge two records because a score
is high; check against labeled data or a person.

## Recap

- A fixed rule has no weights, so nothing is trained; a model with weights learns them on the
  train set and then runs frozen at inference.
- Split by group, score the test set once, and report undefined precision as undefined.
- Accuracy can be high while recall is zero.
- Cosine measures direction only. Softmax turns scores into weights that add up to 1, and
  neither is a probability of truth.
- A tokenizer turns text into token IDs from its own vocabulary and rules; unknown words
  become `[UNK]`.
- Attention scores keys against a query, masks, normalizes with softmax and mixes the values.
- Two ranking methods on the same candidates can disagree, and both can rank a lookalike first.

## Limitations

- **D01:** 12 pairs in 6 groups, 4 pairs per split. The metrics describe this tiny fixture,
  not any real matcher.
- **D02:** the similarity functions work on lists of numbers; they say nothing about where
  good vectors come from.
- **D03:** a 29-entry toy vocabulary. Its token counts are not estimates for any hosted model.
- **D04:** hand-chosen Q, K and V; no training, no positional encoding, one head only.
- **D05:** the vectors are hand-written by a person who knew the labels. They remove model
  randomness but also remove any way to judge real embedding quality, and can favour a method
  by construction. No threshold turns a score into a "match" decision.
- Nothing here is calibrated, benchmarked or fit for production use.

## Recall questions

Try to answer without looking, then check the section in brackets.

1. Why can a held-out evaluation fail even if training accuracy is high? (D01)
2. Calculate the cosine of `[1, 0]` and `[1, 1]`. (D02)
3. What does a tokenizer actually produce? (D03)
4. What do Q, K and V each do? (D04)
5. Why is a cosine of 0.99 not proof that two merchants are the same? (D05)

## What comes next

Week 04 moves from these building blocks to structured LLM responses: asking a language model
for output in a fixed shape and validating it strictly, as Week 02 did for HTTP requests. It
keeps a deterministic fake provider as the default. It will be a learning lab, not a
production-quality system.

## Recorded results and design notes

- Recorded run, environment and evidence labels: [Week 03 results](../../reports/week03/results.md).
- Design decision: [ADR 0003](../../docs/adr/0003-deterministic-cpu-only-tokenization-and-illustrative-vectors.md).
- Earlier weeks: [Week 01 guide](../week01/README.md), [Week 02 guide](../week02/README.md).
- After release, every path in this guide can be read at the tag:
  `https://github.com/synchz/agentic-ai-engineering-lab/tree/week-03/labs/week03`.
