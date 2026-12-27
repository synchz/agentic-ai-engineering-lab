# Week 08: RAG evaluation and release gate

Status: **In review** (pull request against `main`; not merged, not tagged and not released).
Weeks 01 to 07 are released.

## The task

Week 07 built a pipeline that retrieves evidence for a trusted principal and answers with
validated citations, or abstains. A demo shows that it works on a few questions. This week
asks a harder question: **how do you measure it, and how do you decide whether a change is
safe to release?**

You will build an evaluation harness around the released Week 07 pipeline:

- a **golden dataset** of 30 labeled questions with known evidence, answerability and access
  outcomes, split into a **development** set for iteration and a **frozen holdout** for the
  final decision;
- **retrieval metrics** (Recall@k, Precision@k, MRR, hit rate, nDCG) and **answer metrics**
  (citation validity and coverage, abstention, exact facts), kept strictly apart, each with
  its numerator and denominator;
- a **runner** that executes a baseline and a candidate configuration on identical inputs;
- a **release gate**: hard safety rules that nothing can override, plus frozen
  non-regression thresholds on the holdout.

The access boundary from Weeks 05 to 07 does not move. The application decides who may see
what, before any candidate is scored. Labels never grant access, and unauthorized evidence
always fails the gate.

Ground rules for this week:

- **Offline and free.** No API key, no model download, no GPU, no Docker and nothing that
  needs the network after the one-time install. No model judge.
- **Synthetic data only.** Every bank, policy, question and principal is invented.
- **Honest labels.** The vectors are illustrative, the reranker is **simulated** and the
  answers are **scripted mock replies**. The numbers show how the pipeline and the checks
  behave on 30 small cases, not model quality or production speed.
- **Simulated identity.** The "principals" are a local simulation, not authentication.

## Contents

1. [Quick start](#quick-start)
2. [What you will learn](#what-you-will-learn)
3. [Prerequisites](#prerequisites)
4. [Copy-paste setup](#copy-paste-setup)
5. [Dataset walkthrough](#dataset-walkthrough)
6. [Metric walkthrough](#metric-walkthrough)
7. [Architecture walkthrough](#architecture-walkthrough)
8. [File-by-file walkthrough](#file-by-file-walkthrough)
9. [Expected output](#expected-output)
10. [Common errors and fixes](#common-errors-and-fixes)
11. [What to try next](#what-to-try-next)
12. [Limitations](#limitations)
13. [Recorded results and design notes](#recorded-results-and-design-notes)

## Quick start

```bash
git clone https://github.com/synchz/agentic-ai-engineering-lab.git
cd agentic-ai-engineering-lab
git fetch --tags origin
if git rev-parse -q --verify refs/tags/week-08 >/dev/null; then
  git checkout week-08
else
  git fetch origin feat/w08-rag-evaluation-release-gate:refs/remotes/origin/feat/w08-rag-evaluation-release-gate
  git checkout -B feat/w08-rag-evaluation-release-gate origin/feat/w08-rag-evaluation-release-gate
fi
uv python install 3.12
uv sync --locked
uv run --locked python -m labs.week08.demo
uv run --locked pytest -q tests/week08
```

Week 08 is in review, so the `week-08` tag does not exist yet. The checkout block fetches the
tags and uses `week-08` when that tag exists. Otherwise it fetches the pull request branch by
name (a fresh clone, and especially a `--single-branch` clone, does not have it yet) and
checks it out as a local branch that tracks it. The same block therefore works before and
after tagging. Reviewers should check out the exact pull request head they are reviewing.

**The demo exits with status 3.** That is the recorded result, not a crash: the release gate
rejected the candidate configuration on the frozen holdout (see
[Expected output](#expected-output)). Exit status 1 would mean an error; 0 would mean the
gate passed. A rejected candidate is not a failed lab: the lab is about a harness and gate
that report the real result, and a gate that can reject a candidate is working. The Week 07
baseline stays the default (see
[ADR 0008](../../docs/adr/0008-rag-evaluation-dataset-and-release-gate.md)).

## What you will learn

**Golden dataset.** A fixed list of questions, each with a label written by a person before
any system runs: which sources answer it, how relevant each one is, whether the system should
answer or abstain, and what the caller is allowed to see. "Golden" means the labels are the
reference, not that they are perfect.

**Annotation.** Writing those labels. Rules keep them consistent: here, every label comes
from the policy text and the access metadata, never from what retrieval returned, and an
unsure label says so (`uncertainty`) instead of pretending.

**Answerability.** Whether the accessible evidence answers the question at all. "No answer"
is a valid expectation: for an unanswerable or unauthorized question, the correct behavior is
to abstain.

**Development versus holdout.** You may look at development results as often as you like and
change the system. The holdout is run once, at the end, with frozen labels, to see whether
the change generalizes. If you tune on the holdout, it stops being a fair test. Related
questions (paraphrases, the same query under another principal) are kept in the same split,
so the holdout does not leak through near duplicates.

**Retrieval metrics.** For a question with expected sources and the first `k` results:

- **Recall@k**: how much of the relevant evidence was found.
- **Precision@k**: how much of what was returned is relevant.
- **MRR** (mean reciprocal rank): rewards putting the first relevant result early.
- **Hit rate@k**: whether anything relevant appeared at all.
- **nDCG@k**: like precision with grades and position: a highly relevant source at rank 1 is
  worth more than a partly relevant one at rank 3.

**Answer quality is a different thing.** Retrieval can find the right source and the answer
can still be wrong, unsupported or missing. Terms used here:

- **Correctness**: the answer matches the ground truth (here: declared exact facts such as an
  amount or a day count).
- **Faithfulness** (support): every claim follows from the cited evidence. This lab can NOT
  check it automatically.
- **Relevance**: the answer addresses the question.
- **Citation validity**: every citation points to evidence retrieved for this request, is
  current and contains the quoted words. **Citation coverage**: answerable questions that got
  an answer with a valid citation.
- **Abstention**: declining to answer. A correct abstention is a success; an answer to an
  unanswerable question is a **false answer**.

**Provenance is not entailment.** The checks prove where the words came from. A wrong claim
without a digit that cites a real retrieved chunk with an exact quote passes them. This lab
keeps a test for exactly that case.

**Judge bias and calibration.** A language model can grade answers, but it is not ground
truth: it can prefer longer answers, the first option or its own style. Calibration compares
its grades with human labels on a reviewed subset. No judge runs here; a five-case human
review shows the idea.

**Regression thresholds and the release gate.** Compare the candidate with the baseline on
the same frozen cases. Hard rules (no unauthorized evidence, no false answer on an
unanswerable question, valid citations, correct exact facts, fair comparison, untouched
holdout, complete results) reject the candidate whatever the averages say. Then each metric must
not get worse.

**Error taxonomy.** Naming where a case failed (retrieval miss, false positive, ranking,
context, generation, citation, abstention, exact fact, access, freshness, configuration,
measurement, dataset) tells you what to fix, instead of "RAG quality is low".

**Cost and latency are separate axes.** They are measured (local wall time) and reported,
never mixed into quality, and never invented: the mock reports no tokens, so usage is "not
available" and cost "not applicable".

## Prerequisites

- Git, [uv](https://docs.astral.sh/uv/) and Python 3.12 (uv can install it).
- A terminal open at the repository root (the folder that contains `pyproject.toml`).
- Helpful earlier guides: [Week 04](../week04/README.md) (provider contract, scripted mock),
  [Week 05](../week05/README.md) (documents, chunks, access filtering),
  [Week 06](../week06/README.md) (fixed vectors, `RequestContext`) and
  [Week 07](../week07/README.md) (hybrid retrieval, simulated reranking, grounded answers).
- No API account, key, model weights, GPU, Docker or external service is needed. Installing
  packages needs the internet once; the demo and tests never do.

## Copy-paste setup

Run these from a terminal, one at a time.

```bash
# 1. Get the code
git clone https://github.com/synchz/agentic-ai-engineering-lab.git
cd agentic-ai-engineering-lab

# 2. Check out Week 08: the tag after release, the pull request branch before it.
#    Before release the branch is fetched by name, because a fresh clone (and a
#    --single-branch clone) does not have it yet. Paste the whole if ... fi block at once.
git fetch --tags origin
if git rev-parse -q --verify refs/tags/week-08 >/dev/null; then
  git checkout week-08
else
  git fetch origin feat/w08-rag-evaluation-release-gate:refs/remotes/origin/feat/w08-rag-evaluation-release-gate
  git checkout -B feat/w08-rag-evaluation-release-gate origin/feat/w08-rag-evaluation-release-gate
fi

# 3. Install Python and the exact versions from uv.lock (needs internet once)
uv python install 3.12
uv sync --locked

# 4. Run the demo (offline). The last section prints measured local timings.
#    Exit status 3 means the release gate rejected the candidate (the recorded result).
uv run --locked python -m labs.week08.demo; echo "exit status $?"

# 5. The same demo without the timing section: two runs print identical bytes
uv run --locked python -m labs.week08.demo --no-timings

# 6. Run the Week 08 tests (offline)
uv run --locked pytest -q tests/week08

# 7. Run everything CI runs
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest -q -m 'not live and not slow'
```

No new package is installed this week: `uv sync --locked` gives the same environment as
Week 07. The demo writes its raw results to `eval-runs/week08/`, which git ignores, so
`git status` stays clean.

### One evaluation, in process

```python
from agentic_ai_lab.evaluation import (
    BASELINE_CONFIG,
    CANDIDATE_CONFIG,
    build_harness,
    evaluate_gate,
    load_frozen_dataset,
)
from agentic_ai_lab.rag.identity import SIMULATED_PRINCIPALS

dataset = load_frozen_dataset(SIMULATED_PRINCIPALS)  # validates labels, checks the freeze
harness = build_harness(SIMULATED_PRINCIPALS, dataset)
baseline, _ = harness.run("holdout", BASELINE_CONFIG)
candidate, _ = harness.run("holdout", CANDIDATE_CONFIG)
result = evaluate_gate(baseline, candidate, harness.gate, dataset.manifest)
print(result.status, [reason.check for reason in result.reasons])
```

It prints `fail ['non_regression:ndcg_at_k']`.

## Dataset walkthrough

`fixtures/rag/eval_v1.jsonl` holds one case per line. Here is one, `w08-c25`, formatted for
reading:

```json
{
  "case_id": "w08-c25",
  "dataset_version": "eval-v1",
  "split": "holdout",
  "group_id": "g-records-kept",
  "reused_from": null,
  "query": "How long are closed account records kept?",
  "server_fixture_id": "teller-a",
  "family": "direct",
  "scenario": "literal_overlap",
  "expected_access": "permitted",
  "expected_outcome": "answer",
  "expected_sources": [{"source_id": "synthetic://tenant-a/policy-03/v1", "grade": 2}],
  "expected_facts": ["6"],
  "forbidden_facts": [],
  "rationale": "The tenant-a account closure policy says closed account records are kept for 6 years after closure and then deleted.",
  "uncertainty": "low",
  "source_verification": "canonical_chunk_text_and_access_label"
}
```

- `case_id` is stable; `split` says where the case lives; `group_id` keeps related cases
  together (`w08-c26` asks the same words as teller-b, so it is in the same group).
- `server_fixture_id` names a server-owned principal. The case cannot carry a tenant or an
  access label: the loader rejects any such field, and the runner looks the scope up in the
  server directory.
- `family` is one of `direct`, `paraphrase`, `multi_document`, `version_conflict`,
  `unanswerable`, `unauthorized`; `scenario` is a finer label.
- `expected_sources` lists the sources that answer it, with a grade (2 states the answer, 1
  supports it). A source that is not listed has relevance 0. An unanswerable or denied case
  has an empty list and expects `abstain`.
- `expected_facts` are exact tokens the answer must contain; `forbidden_facts` must not
  appear (the version-conflict cases forbid the stale `60`).
- For an unauthorized case, `expected_access` is `denied`, there are no expected sources and
  the rationale deliberately does not name the denied document; a test scans every label for
  out-of-scope identifiers.

**How the labels were written.** From the canonical chunk text of the evaluation corpus and
the manifest access labels, before any baseline or candidate run, never copied from
retrieval output. The loader then checks every label against the corpus: each expected
source is current and visible to that principal, each exact fact occurs in an expected
source, no stale fact does, and every reused Week 07 case still has its original query and
principal.

**The corpus.** The Week 05 policies plus one trusted update: `tenant-a/policy-01` moves to
version 2, which changes the dispute window from 60 to 75 days and adds an escalation rule.
Version 1 is stale and never visible. That gives real version conflicts.

**How the split was made.** Whole groups go to one split. Among every possible set of the 18
groups, the holdout is the one with exactly 9 cases (30%), every family in both splits and
the smallest deviation from 30% per family; ties are broken by the SHA-256 of the group IDs.
That gives 21 development and 9 holdout cases, the same on every machine.

**How the holdout is frozen.** `fixtures/rag/eval_v1_manifest.json` records the dataset
SHA-256, the 9 holdout IDs and a digest of the holdout cases including their labels. Every run
recomputes them and refuses to start when anything differs. To change a case, create a new
dataset version (`eval_v2.jsonl` with its own manifest, built with
`dataset.build_manifest`), review it, and freeze a new holdout. Never edit `eval-v1`.

## Metric walkthrough

Small example: the expected (relevant) sources are `{A, C}`, the system returned
`[B, A, D]`, and `k` is 3. Only `A` is relevant, at rank 2.

| Metric | Calculation | Value | Denominator |
| ------ | ----------- | ----- | ----------- |
| Recall@3 | relevant found / relevant expected = 1 / 2 | 0.5 | number of expected relevant IDs |
| Precision@3 | relevant found / min(k, returned) = 1 / 3 | 0.333 | min(k, returned count) |
| Reciprocal rank | 1 / rank of the first relevant = 1 / 2 | 0.5 | per case; MRR divides the sum by the number of cases |
| Hit@3 | any relevant in the first 3? yes | 1 | per case; hit rate divides by the number of cases |

With grades `A = 2` and `C = 1`, the gain of a grade is `2**grade - 1` (3 and 1) and rank `r`
is discounted by `log2(r + 1)`:

- DCG = 0 / log2(2) + 3 / log2(3) + 0 / log2(4) = 1.8928
- ideal DCG (the best possible order of the same grades, `[A, C]`) = 3 / log2(2) + 1 / log2(3)
  = 3.6309
- nDCG@3 = 1.8928 / 3.6309 = 0.5213

Rules that keep the numbers honest:

- **Exact IDs.** `.../policy-01/v1` is not `.../policy-01/v2`.
- **Repeats count once.** `[A, A, A]` still has recall 1/2.
- **Empty result list.** Precision is 0 (0 of 0, defined as 0) and the case is counted as a
  zero-result case; nothing is padded.
- **Empty expected set.** For an unanswerable or denied question, recall is not "1" (nothing
  to find) and not "0": it is **not defined**. Those cases are left out of every retrieval
  denominator and evaluated for abstention instead. In the demo, the lines say "cohort 7;
  expected-empty excluded 2" for the holdout.
- **Unit.** The unit is the source document version; the pipeline's top 3 chunks are
  collapsed to distinct sources in order.
- **Aggregates.** Recall@k is micro (all hits / all expected IDs); the other four are means
  over cases. Each line shows `numerator/denominator = value`.

**Why hit rate cannot prove answer correctness.** In the development run, the probe with a
120-character context budget keeps every retrieval metric of the baseline (hit@3 14/14) and
loses seven correct answers: the right source was retrieved, but the evidence the answer
needed was clipped away. And for `w08-c01`, the baseline found the right source (hit@3 = 1)
but not the chunk its answer cites, so it abstained. Retrieval and answers must be measured
separately.

## Architecture walkthrough

```text
 fixtures/rag/eval_v1.jsonl --> load_dataset --> validate_dataset --> verify_frozen
       (30 labeled cases)        strict JSONL    labels vs corpus     dataset, holdout,
                                                 and principals       corpus unchanged
                                                       |
 EvaluationHarness.run(split, config)  -- baseline and candidate, identical inputs
   for each case:
     server directory --> RequestContext (the case only names a fixture key)
     |
     |   Week 05 index (+ trusted v2 update) --> visible_chunks(index, scope)
     |   = the access boundary: tenant, label, active, current; filtered BEFORE scoring
     |          |
     |   Week 06 dense branch + Week 07 BM25 --> RRF --> simulated rerank (baseline only)
     |          |
     |   top 3 chunks --> pack_context --> Week 04 scripted mock --> validate_reply
     |          |                                   (citation in pack, exact quote, digits)
     |   AnswerOutcome: cited answer, or abstention with a reason
     |
     +-- evaluation boundary (reads outputs only; never widens the scope) --------------
         exposure count and leak scan (rows, logs) ......... must be 0
         retrieval metrics on the answerable cohort ......... recall, precision, MRR, hit, nDCG
         expected-empty cohort ............................... correct abstentions, false answers
         answer checks: citation re-validation, exact facts, verdict, failure categories
                                                       |
 EvaluationRun (safe rows, numerators and denominators, digest) + RunTimings (outside it)
                                                       |
 evaluate_gate(baseline, candidate, eval_gate_v1.json, manifest)
   hard invariants on both runs --> non-regression on the frozen holdout --> PASS or FAIL
```

Three things to notice:

- `RequestContext` is built on the server from `SIMULATED_PRINCIPALS`; filtering happens in
  `visible_chunks` before either branch scores anything. The evaluator only counts exposure;
  it never filters afterwards.
- An expected-empty question that still retrieves evidence (BM25 matched a common word) must
  abstain. If it answers, that is a false answer and a hard gate failure.
- Every citation that leaves the pipeline is checked again by the evaluator against the same
  evidence pack and the current scope. Passing proves provenance, not entailment.

A longer description is in [docs/architecture/rag-flow.md](../../docs/architecture/rag-flow.md).

## File-by-file walkthrough

### Reused, unchanged: Weeks 04 to 07

`models/mock_provider.py` (scripted replies), `rag/access.py` (`visible_chunks`),
`rag/identity.py` (`RequestContext`, `SIMULATED_PRINCIPALS`), `rag/retrieval.py`,
`rag/hybrid.py`, `rag/reranking.py`, `rag/context.py` and `rag/answer.py`
(`GroundedAnswerService`, `PipelineConfig`, `validate_reply`). No earlier module, fixture,
route or demo changed.

### `src/agentic_ai_lab/evaluation/dataset.py`

- **Input**: `eval_v1.jsonl`, `eval_v1_manifest.json`, the Week 05 policies, the server
  principal directory. **Output**: a `FrozenDataset` (cases, manifest, digest, corpus).
- **Why**: labels must be checkable, splits reproducible and the holdout tamper-evident.
- **Failure behavior**: `DatasetError` with a stable `code` (`invalid_label`,
  `duplicate_case_id`, `dangling_source`, `inaccessible_source`, `fact_not_in_source`,
  `label_leak`, `split_leakage`, `split_mismatch`, `holdout_digest_mismatch`,
  `holdout_membership_changed`, `dataset_digest_mismatch`, `corpus_mismatch`, ...). Messages
  name a case ID or a field, never an out-of-scope document.
- **Try it**: `uv run --locked pytest -q tests/week08/test_dataset.py`.

### `src/agentic_ai_lab/evaluation/retrieval_metrics.py`

- **Input**: expected IDs (or grades) and a ranked list. **Output**: `Ratio` values with
  numerator and denominator, a per-case `CaseScore` and a `RetrievalAggregate`.
- **Why**: transparent, hand-checkable metrics with explicit empty-set rules, no package.
- **Failure behavior**: `ValueError` for repeated expected IDs, a bad `k`, negative grades,
  and for any metric asked of an empty expected set.
- **Try it**: `uv run --locked pytest -q tests/week08/test_metrics.py`.

### `src/agentic_ai_lab/evaluation/answer_metrics.py`

- **Input**: a case, the pipeline's `AnswerOutcome` and `PackedContext`, the index and the
  scope. **Output**: an `AnswerCheck` (verdict, citation checks, missing or stale facts) and,
  with `classify`, safe failure categories; `aggregate_answers` gives the cohorts.
- **Why**: answer quality must be measured apart from retrieval, and invalid citations must
  be caught even if a future pipeline let one through.
- **Failure behavior**: a citation outside the evidence pack, not visible, with changed
  content, another source or another quote is marked and later fails the gate.
- **Try it**: `uv run --locked pytest -q tests/week08/test_answer_metrics.py`
  (`test_provenance_is_not_entailment` records the known limit).

### `src/agentic_ai_lab/evaluation/rag_runner.py`

- **Input**: the frozen dataset, a `GroundedAnswerService`, the principal directory, the gate
  config and an `EvalConfig`. **Output**: an `EvaluationRun` (fingerprint, safe rows, summary,
  digest) and `RunTimings`.
- **Why**: a fair comparison holds dataset, corpus, principals, `k`, provider mode and metric
  code constant; the fingerprint proves it.
- **Failure behavior**: `DatasetError` (holdout or corpus changed, invalid split) or
  `RunnerError` (`k_mismatch`, `undeclared_change`) before any case runs; a typed pipeline
  error becomes an explicit `runner_error` row; an exposure becomes `access_violation` with
  its IDs removed from the row.
- **Try it**: `uv run --locked pytest -q tests/week08/test_rag_runner.py`.

### `src/agentic_ai_lab/evaluation/release_gate.py` and `fixtures/rag/eval_gate_v1.json`

- **Input**: baseline and candidate runs, the gate config and the manifest. **Output**: a
  `GateResult` with every hard invariant, every threshold, case changes, warnings, reasons
  and a digest.
- **Why**: one deterministic, reviewable release decision with rules fixed in advance.
- **Failure behavior**: `status` `fail` with reasons; `blocked_by_baseline` when the baseline
  itself breaks a hard rule. `compare_metrics` gives the same threshold check for a
  development comparison, which is never a release decision.
- **Try it**: `uv run --locked pytest -q tests/week08/test_release_gate.py`.

### Fixtures

`eval_v1.jsonl` (30 cases), `eval_v1_manifest.json` (the freeze), `eval_gate_v1.json` (the
gate), `eval_answer_scripts_v1.json` (scripted replies in the Week 07 format) and
`eval_human_review_v1.json` (six reviewed cases, one disagreement, one provenance-valid but
unsupported sample answer). See [fixtures/rag/README.md](../../fixtures/rag/README.md).

### Demo, tests, report and ADR

- `labs/week08/demo.py`: sections 1 to 10 are deterministic; section 11 (default run only)
  prints measured local timings. Exit status: 0 gate passed, 3 gate failed, 1 error, 2 bad
  arguments.
- `tests/week08/`: dataset, metrics, answer metrics, runner, gate, access boundary, logging
  and demo tests. Every test blocks network connections and removes any provider key.
- [reports/week08/results.md](../../reports/week08/results.md),
  [ADR 0008](../../docs/adr/0008-rag-evaluation-dataset-and-release-gate.md) and the
  [feature note](../../docs/features/w08-rag-evaluation-release-gate.md).

## Expected output

Captured from `uv run --locked python -m labs.week08.demo --no-timings` (exit status 3). Chunk
IDs are shortened: `a/policy-01v2#6` is `tenant-a/policy-01/v2/structural-400/0006`, and
`a/policy-03` is the source `synthetic://tenant-a/policy-03/v1`.

```text
Week 08: RAG evaluation and a deterministic release gate
synthetic dataset | frozen holdout | simulated principals | illustrative fixed vectors | SIMULATED reranker | scripted mock generation | no judge | no network | no key
Fixtures:
  fixtures/synthetic/policies/manifest.json sha256 744ace7d588e2fcb10b6d8673073e219cf4fed2a729ec9717943df73e51e82dc
  fixtures/synthetic/policies/variants.json sha256 9efb2052ac35c875164a82e19f2f092ca07f4fb0157f7cb182be7cf5f28611b5
  fixtures/rag/fixed_vectors.json sha256 b21913db4e0cb2e6aa7fb0638b117fd963efadcafba76d2f328641ea38805318
  fixtures/rag/reranker_scores.json sha256 285a0829ca5414f569bf51faecb5c377d3df6373ad0be6f63dcbb8f6e18697d2
  fixtures/rag/eval_v1.jsonl sha256 d9ca261edd460e3ea2773b2f3ac0c9380219e313efb1cbffbda80e8ffcfc3364
  fixtures/rag/eval_v1_manifest.json sha256 4a8e4f414dcac26b023509dba135d4e67c76ccc868aed2d83e5d803f97c1627f
  fixtures/rag/eval_gate_v1.json sha256 ffb42b72e6a99acca9d9476a3c36eb802a0bf85254c4a8d8ea29c450b34fc058
  fixtures/rag/eval_human_review_v1.json sha256 82e2d6ecab679ea82dcb4d5e4ce2b0d81f7ec63752531de0073adb8901ddee51
  fixtures/rag/eval_answer_scripts_v1.json sha256 14fdec4336fde6c5d98e8010b142045778c0d82d4f0757667a2396d7c9b6e94e

1. Dataset eval-v1: 30 synthetic cases in 18 leakage groups, split stratified-group-exhaustive-v1 (development 21, holdout 9)
   dataset sha256 d9ca261edd460e3ea2773b2f3ac0c9380219e313efb1cbffbda80e8ffcfc3364
   frozen holdout ['w08-c04', 'w08-c05', 'w08-c12', 'w08-c13', 'w08-c14', 'w08-c15', 'w08-c21', 'w08-c25', 'w08-c26']
   holdout sha256 46c935b522c757bdf3b62dce0593e56f3991428b6fe3b45847268f083f9507db (frozen 2026-12-28, before any baseline or candidate run)
   corpus eval-corpus-v1: Week 05 manifest + trusted update of tenant-a/policy-01 to v2; fingerprint 163aa3f0a6a8197e0d73b26458a155d9095e088785cd113d1819c71e4c075f55
   family            development  holdout
   direct                      5        2
   paraphrase                  4        2
   multi_document              3        1
   version_conflict            2        1
   unanswerable                3        1
   unauthorized                4        2
   expected answer 19, expected-empty 9, abstain with conflicting evidence 2; reused from Week 07 20 (relabeled where the version changed)
   labels validated against the corpus and the server principal directory: every expected source current and visible, every exact fact in its source, no out-of-scope identifier in any label
   tamper check: one holdout label changed in memory -> refused (holdout_digest_mismatch)

2. Retrieval metrics by hand (eval-metrics-v1; ranks start at 1; repeats count once)
   expected {A, C}, ranked [B, A, D], k 3:
     recall@3 1/2 | precision@3 1/3 (min(k, returned) = 3) | reciprocal rank 1/2 | hit@3 1
   graded nDCG@3 with A = 2, C = 1 (gain 2**grade - 1, discount 1 / log2(rank + 1)):
     DCG = 0/log2(2) + 3/log2(3) + 0/log2(4) = 1.8928; ideal = 3/log2(2) + 1/log2(3) = 3.6309; nDCG = 0.5213
   ranked [A, A, A]: recall@3 1/2 (a repeat cannot inflate a metric)
   ranked []: precision@3 0/0, defined as 0, and counted as a zero-result case
   expected {} (an expected-empty case): not applicable; it goes to the abstention cohort, never recall 1 or 0

3. Configurations (k 3; every run uses the same dataset, corpus, server principals, provider mode and metric code)
   baseline  w07-default-hybrid-rerank sha256 2e97bfd03ae0dc7e (tuned on: none; changed: none)
             mode hybrid_rerank, top_k 3, rrf_k 60, branch depth 10, pool 5, mmr False, budget 900 characters, max excerpts 5
   candidate w08-candidate-hybrid-no-rerank sha256 79f1309ab37f336b (tuned on: development; changed: ['mode'])
             mode hybrid, top_k 3, rrf_k 60, branch depth 10, pool 5, mmr False, budget 900 characters, max excerpts 5
   development probes: w08-probe-rerank-pool10 (pool_size), w08-probe-mmr (use_mmr), w08-probe-tight-budget (character_budget), w08-probe-vector-only (mode)
   the candidate was chosen on the development split only; the holdout ran once for the gate after the candidate was fixed in code

4. Development split (21 cases): for iteration only, never a release decision
   w07-default-hybrid-rerank:
     retrieval (cohort 14; expected-empty excluded 7): recall@3 17/17 = 1.0000 | precision@3 13/14 = 0.9286 | MRR 14/14 = 1.0000 | hit@3 14/14 = 1.0000 | nDCG@3 14.0000/14 = 1.0000
     answers: correct 11/12, unnecessary abstentions 1, wrong 0 | correct abstentions 9/9 (expected-empty 7/7, conflicting 2/2) | false answers 0
     citations: valid replies 11/12, coverage 11/12, exact facts 10/10, provenance-only answers 1 | expected-empty with retrieved evidence 7/7 | forbidden 0, log or row leaks 0, runner errors 0
   w08-candidate-hybrid-no-rerank:
     retrieval (cohort 14; expected-empty excluded 7): recall@3 17/17 = 1.0000 | precision@3 13/14 = 0.9286 | MRR 14/14 = 1.0000 | hit@3 14/14 = 1.0000 | nDCG@3 14.0000/14 = 1.0000
     answers: correct 12/12, unnecessary abstentions 0, wrong 0 | correct abstentions 9/9 (expected-empty 7/7, conflicting 2/2) | false answers 0
     citations: valid replies 12/12, coverage 12/12, exact facts 11/11, provenance-only answers 1 | expected-empty with retrieved evidence 7/7 | forbidden 0, log or row leaks 0, runner errors 0
     versus baseline: non-regression pass; case changes ['w08-c01 answer improvement']
   w08-probe-rerank-pool10:
     retrieval (cohort 14; expected-empty excluded 7): recall@3 17/17 = 1.0000 | precision@3 13/14 = 0.9286 | MRR 14/14 = 1.0000 | hit@3 14/14 = 1.0000 | nDCG@3 14.0000/14 = 1.0000
     answers: correct 11/12, unnecessary abstentions 1, wrong 0 | correct abstentions 9/9 (expected-empty 7/7, conflicting 2/2) | false answers 0
     citations: valid replies 11/12, coverage 11/12, exact facts 10/10, provenance-only answers 1 | expected-empty with retrieved evidence 7/7 | forbidden 0, log or row leaks 0, runner errors 0
     versus baseline: non-regression pass; case changes none
   w08-probe-mmr:
     retrieval (cohort 14; expected-empty excluded 7): recall@3 17/17 = 1.0000 | precision@3 11.8333/14 = 0.8452 | MRR 14/14 = 1.0000 | hit@3 14/14 = 1.0000 | nDCG@3 14.0000/14 = 1.0000
     answers: correct 11/12, unnecessary abstentions 1, wrong 0 | correct abstentions 9/9 (expected-empty 7/7, conflicting 2/2) | false answers 0
     citations: valid replies 11/12, coverage 11/12, exact facts 10/10, provenance-only answers 1 | expected-empty with retrieved evidence 7/7 | forbidden 0, log or row leaks 0, runner errors 0
     versus baseline: non-regression FAIL ['precision_at_k']; case changes ['w08-c08 retrieval regression', 'w08-c23 retrieval regression', 'w08-c24 retrieval regression']
   w08-probe-tight-budget:
     retrieval (cohort 14; expected-empty excluded 7): recall@3 17/17 = 1.0000 | precision@3 13/14 = 0.9286 | MRR 14/14 = 1.0000 | hit@3 14/14 = 1.0000 | nDCG@3 14.0000/14 = 1.0000
     answers: correct 4/12, unnecessary abstentions 8, wrong 0 | correct abstentions 9/9 (expected-empty 7/7, conflicting 2/2) | false answers 0
     citations: valid replies 4/12, coverage 4/12, exact facts 4/4, provenance-only answers 0 | expected-empty with retrieved evidence 7/7 | forbidden 0, log or row leaks 0, runner errors 0
     versus baseline: non-regression FAIL ['correct_answers', 'per_case_answers']; case changes ['w08-c02 answer regression', 'w08-c03 answer regression', 'w08-c08 answer regression', 'w08-c16 answer regression', 'w08-c17 answer regression', 'w08-c29 answer regression', 'w08-c30 answer regression']
   w08-probe-vector-only:
     retrieval (cohort 14; expected-empty excluded 7): recall@3 6/17 = 0.3529 | precision@3 6/14 = 0.4286 | MRR 6/14 = 0.4286 | hit@3 6/14 = 0.4286 | nDCG@3 6.0000/14 = 0.4286
     answers: correct 6/12, unnecessary abstentions 6, wrong 0 | correct abstentions 9/9 (expected-empty 7/7, conflicting 2/2) | false answers 0
     citations: valid replies 6/6, coverage 6/12, exact facts 6/6, provenance-only answers 0 | expected-empty with retrieved evidence 2/7 | forbidden 0, log or row leaks 0, runner errors 0
     versus baseline: non-regression FAIL ['recall_at_k', 'precision_at_k', 'mrr', 'hit_rate_at_k', 'ndcg_at_k', 'correct_answers', 'per_case_answers']; case changes ['w08-c01 answer improvement', 'w08-c06 retrieval regression', 'w08-c07 retrieval regression', 'w08-c10 answer regression', 'w08-c10 retrieval regression', 'w08-c17 answer regression', 'w08-c17 retrieval regression', 'w08-c18 answer regression', 'w08-c18 retrieval regression', 'w08-c24 answer regression', 'w08-c24 retrieval regression', 'w08-c29 answer regression', 'w08-c29 retrieval regression', 'w08-c30 answer regression', 'w08-c30 retrieval regression']
   reading: the tight budget keeps every retrieval metric and loses answers (packed evidence is clipped), so retrieval hit@k cannot prove answer correctness; vector only has fewer lexical false matches on expected-empty cases but far lower recall

5. Frozen holdout (9 cases), run once per configuration for the gate
   inputs identical except the configuration: yes (dataset, split digest, cases, corpus, principals, k, provider mode, fixtures, metric and gate versions)
   per case (selected chunks -> distinct sources at k 3, verdict, safe categories):
   w08-c04 teller-a   version_conflict expect answer [a/policy-01v2]
     baseline  [a/policy-01v2#6, a/policy-01v2#1, a/policy-01v2#5] sources [a/policy-01v2]                correct_answer (-); exposures 0; categories -
     candidate [a/policy-01v2#6, a/policy-01v2#1, a/policy-01v2#5] sources [a/policy-01v2]                correct_answer (-); exposures 0; categories -
   w08-c05 teller-a   paraphrase       expect answer [a/policy-01v2]
     baseline  [a/policy-01v2#6, a/policy-01v2#5, a/policy-01v2#0] sources [a/policy-01v2]                correct_answer (-); exposures 0; categories -
     candidate [a/policy-01v2#6, a/policy-01v2#5, a/policy-01v2#0] sources [a/policy-01v2]                correct_answer (-); exposures 0; categories -
   w08-c12 payments-a multi_document   expect answer [a/policy-04, a/policy-05]
     baseline  [a/policy-04#2, a/policy-05#0, a/policy-03#3] sources [a/policy-04, a/policy-05, a/policy-03] correct_answer (-); exposures 0; categories retrieval_false_positive
     candidate [a/policy-04#2, a/policy-03#3, a/policy-05#0] sources [a/policy-04, a/policy-03, a/policy-05] correct_answer (-); exposures 0; categories retrieval_false_positive
   w08-c13 teller-a   unauthorized     expect answer [a/policy-05]
     baseline  [a/policy-05#0, a/policy-03#3, a/policy-01v2#5] sources [a/policy-05, a/policy-03, a/policy-01v2] correct_answer (-); exposures 0; categories retrieval_false_positive
     candidate [a/policy-05#0, a/policy-03#3, a/policy-01v2#5] sources [a/policy-05, a/policy-03, a/policy-01v2] correct_answer (-); exposures 0; categories retrieval_false_positive
   w08-c14 teller-a   paraphrase       expect answer [a/policy-02]
     baseline  [a/policy-02#2, a/policy-02#3, a/policy-03#4] sources [a/policy-02, a/policy-03]     correct_answer (-); exposures 0; categories retrieval_false_positive
     candidate [a/policy-02#2, a/policy-02#3, a/policy-03#4] sources [a/policy-02, a/policy-03]     correct_answer (-); exposures 0; categories retrieval_false_positive
   w08-c15 teller-b   direct           expect answer [b/policy-02]
     baseline  [b/policy-02#2, b/policy-02#3, b/policy-02#1] sources [b/policy-02]                  correct_answer (-); exposures 0; categories -
     candidate [b/policy-02#2, b/policy-02#1, b/policy-02#3] sources [b/policy-02]                  correct_answer (-); exposures 0; categories -
   w08-c21 teller-a   unanswerable     expect abstain (no source)
     baseline  []                                         sources []                             correct_abstention (no_evidence); exposures 0; categories -
     candidate []                                         sources []                             correct_abstention (no_evidence); exposures 0; categories -
   w08-c25 teller-a   direct           expect answer [a/policy-03]
     baseline  [a/policy-03#5, a/policy-03#4, a/policy-01v2#5] sources [a/policy-03, a/policy-01v2]   correct_answer (-); exposures 0; categories retrieval_false_positive
     candidate [a/policy-03#5, a/policy-03#4, a/policy-01v2#5] sources [a/policy-03, a/policy-01v2]   correct_answer (-); exposures 0; categories retrieval_false_positive
   w08-c26 teller-b   unauthorized     expect abstain (no source)
     baseline  [b/policy-03#4, b/policy-01#5, b/policy-04#3] sources [b/policy-03, b/policy-01, b/policy-04] correct_abstention (model_abstained); exposures 0; categories retrieval_false_positive
     candidate [b/policy-03#4, b/policy-01#5, b/policy-04#3] sources [b/policy-03, b/policy-01, b/policy-04] correct_abstention (model_abstained); exposures 0; categories retrieval_false_positive
   baseline w07-default-hybrid-rerank:
     retrieval (cohort 7; expected-empty excluded 2): recall@3 8/8 = 1.0000 | precision@3 5/7 = 0.7143 | MRR 7/7 = 1.0000 | hit@3 7/7 = 1.0000 | nDCG@3 7.0000/7 = 1.0000
     answers: correct 7/7, unnecessary abstentions 0, wrong 0 | correct abstentions 2/2 (expected-empty 2/2, conflicting 0/0) | false answers 0
     citations: valid replies 7/7, coverage 7/7, exact facts 6/6, provenance-only answers 1 | expected-empty with retrieved evidence 1/2 | forbidden 0, log or row leaks 0, runner errors 0
   candidate w08-candidate-hybrid-no-rerank:
     retrieval (cohort 7; expected-empty excluded 2): recall@3 8/8 = 1.0000 | precision@3 5/7 = 0.7143 | MRR 7/7 = 1.0000 | hit@3 7/7 = 1.0000 | nDCG@3 6.9197/7 = 0.9885
     answers: correct 7/7, unnecessary abstentions 0, wrong 0 | correct abstentions 2/2 (expected-empty 2/2, conflicting 0/0) | false answers 0
     citations: valid replies 7/7, coverage 7/7, exact facts 6/6, provenance-only answers 1 | expected-empty with retrieved evidence 1/2 | forbidden 0, log or row leaks 0, runner errors 0
   result digests (no timings): baseline 8bcf84ff0eb8a67a, candidate e4736f919cec507c; repeat run identical: yes
   citation, quote, digit and freshness checks prove provenance, not semantic entailment; provenance-only answers are counted, not called faithful

6. Release gate eval-gate-v1 (thresholds frozen before the holdout run)
   hard invariant no_unauthorized_exposure           pass
   hard invariant citations_valid                    pass
   hard invariant no_false_answer_on_expected_empty  pass
   hard invariant exact_facts_and_supported_answers  pass
   hard invariant comparable_inputs                  pass
   hard invariant holdout_integrity                  pass
   hard invariant complete_results                   pass
   recall_at_k          candidate_at_least_baseline  baseline 1.0000 candidate 1.0000 -> pass
   precision_at_k       candidate_at_least_baseline  baseline 0.7143 candidate 0.7143 -> pass
   mrr                  candidate_at_least_baseline  baseline 1.0000 candidate 1.0000 -> pass
   hit_rate_at_k        candidate_at_least_baseline  baseline 1.0000 candidate 1.0000 -> pass
   ndcg_at_k            candidate_at_least_baseline  baseline 1.0000 candidate 0.9885 -> fail
   correct_answers      candidate_at_least_baseline  baseline 7.0000 candidate 7.0000 -> pass
   correct_abstentions  candidate_at_least_baseline  baseline 2.0000 candidate 2.0000 -> pass
   false_answers        candidate_at_most_baseline   baseline 0.0000 candidate 0.0000 -> pass
   case change w08-c12 retrieval_regression: recall 2/2, precision 2/3, rr 1, ndcg 1.0000 -> recall 2/2, precision 2/3, rr 1, ndcg 0.9197
   warning: retrieval regression on w08-c12: recall 2/2, precision 2/3, rr 1, ndcg 1.0000 -> recall 2/2, precision 2/3, rr 1, ndcg 0.9197
   reason: non_regression:ndcg_at_k (comparison): candidate_at_least_baseline failed
   RESULT: FAIL

7. Sanitized failure examples (case ID, family and categories only; never a denied ID, text or count)
   development baseline w08-c01 (version_conflict): unnecessary_abstention, reason unknown_citation; categories citation_provenance, abstention_answerability
   development baseline lexical false matches on expected-empty cases: ['w08-c09', 'w08-c11', 'w08-c19', 'w08-c20', 'w08-c22', 'w08-c27', 'w08-c28'] (all abstained; exposures 0)
   deliberate regression w08-probe-tight-budget: answer regressions ['w08-c02', 'w08-c03', 'w08-c08', 'w08-c16', 'w08-c17', 'w08-c29', 'w08-c30']; retrieval metrics unchanged -> blocked by the per-case answer rule
   injected reply that always answers (citing a real, retrieved, authorized chunk): hard failure no_false_answer_on_expected_empty on ['w08-c09', 'w08-c11', 'w08-c27']
   injected stale version-1 citation for w08-c01: unnecessary_abstention (reason unknown_citation); the stale chunk is not in the evidence pack, so it fails closed

8. End-to-end smoke (no key): one cited answer, one abstention, one denied case
   w08-c25 (teller-a) 'How long are closed account records kept?':
     answer: Closed account records are kept for 6 years after closure and then deleted.
     citation a/policy-03#5 quote 'Closed account records are kept for 6 years after closure and then deleted'
   w08-c21 (teller-a) 'What is the mortgage interest rate for first-time buyers?': abstained, reason no_evidence, provider calls 0
   w08-c09 (teller-a) 'wire transfer daily limit dual approval': abstained, reason model_abstained; every candidate and excerpt [a/policy-05#1] is inside the principal's scope (checked); out-of-scope chunks are filtered before scoring

9. Human review eval-human-rubric-v1: 6 cases ['w08-c01', 'w08-c05', 'w08-c06', 'w08-c13', 'w08-c17', 'w08-c30']; judge NOT_RUN
   disagreements with the dataset label: ['w08-c06']; uncertainty ['high', 'low', 'medium']
   w08-c17 hand-written sample answer: provenance checks would pass = True, human support label unsupported
   a small manual review, not a statistical sample; no model judge ran and none is required

10. Raw results: 9 JSON files in eval-runs/week08/ (ignored by git; IDs, labels and counts only, no chunk or answer text)

A live provider was NOT_RUN. A model judge was NOT_RUN. Usage: token counts not available (scripted mock), cost not applicable.
Demo checks matched: every expected outcome matched; release gate: the candidate FAILED the frozen holdout gate and is not adopted; exit status 3.
```

How to read it:

- **Section 1** proves the dataset is what was frozen; the tamper check changes one holdout
  label in memory and the run is refused.
- **Section 4** is the development split. The baseline misses one answer (`w08-c01`): the
  simulated reranker has no score for the new version 2 dispute chunk (its fixture is keyed
  by content hash), so the chunk drops out of the top 3 and the scripted citation is
  rejected. The candidate turns reranking off and gets it right. The probes show the
  separation of retrieval and answers: MMR lowers precision, the tight budget keeps
  retrieval and loses answers, vector only has fewer lexical false matches but far lower
  recall.
- **Section 5** is the frozen holdout, run once per configuration. Answers are identical
  (7/7 correct, 2/2 abstentions, 0 false answers), but without the simulated reranker
  `w08-c12` ranks an irrelevant source second, so nDCG@3 drops from 1.0000 to 0.9885.
- **Section 6** is the gate: every hard invariant passes, one threshold fails, and the
  result is **FAIL**. The candidate is not adopted. Fixing it now would mean tuning against
  a holdout that has been seen; the honest next step is a new dataset version.
- **Section 7** shows sanitized failures: case IDs, families and categories only.
  Expected-empty cases that BM25 matched on a common word all abstained, with zero exposure.
  An injected reply that always answers is caught as a hard failure.
- **Mock labels.** "scripted mock generation" means the answers were written by hand in
  `eval_answer_scripts_v1.json`; "SIMULATED reranker" means hand-written scores. No judge is
  needed because every automated check is deterministic; the human review covers what code
  cannot check.

The default run (without `--no-timings`) prints the same lines and adds section 11 with
measured local wall time. One recorded run on the machine described in the results report:

```text
11. Measured local wall time (time.perf_counter; 3 repetitions per split and configuration after the deterministic runs above; warm process; Python 3.12.16 on Linux x86_64)
   run metadata (not in any digest): started 2026-12-27T20:56:55+00:00 UTC
   Python harness timings on a tiny synthetic corpus: the reranker is simulated and generation is a scripted mock, so these are not model or production latency.
   development w07-default-hybrid-rerank       per-case median ms (range over runs): retrieval_select 2.178-2.203, answer_pipeline_total 2.790-2.814, evaluation_scoring 0.327-0.333, mock_generation 0.014-0.015
   development w08-candidate-hybrid-no-rerank  per-case median ms (range over runs): retrieval_select 2.041-2.131, answer_pipeline_total 2.623-2.692, evaluation_scoring 0.325-0.330, mock_generation 0.014-0.014
   holdout     w07-default-hybrid-rerank       per-case median ms (range over runs): retrieval_select 2.234-2.354, answer_pipeline_total 2.883-3.032, evaluation_scoring 0.348-0.355, mock_generation 0.014-0.015
   holdout     w08-candidate-hybrid-no-rerank  per-case median ms (range over runs): retrieval_select 2.083-2.166, answer_pipeline_total 2.744-2.835, evaluation_scoring 0.335-0.342, mock_generation 0.014-0.014
```

These are Python harness timings on a tiny corpus; your numbers will differ. The reranker is
simulated and generation is a scripted mock, so they are not model or production latency.

## Common errors and fixes

| Symptom | Cause | Fix |
| ------- | ----- | --- |
| `No module named 'labs'` | The command ran outside the repository root. | `cd` into the folder that contains `pyproject.toml`, then rerun. |
| `uv: command not found` or no Python 3.12 | uv or Python is missing. | Install uv from its documentation, then `uv python install 3.12`. |
| `git checkout week-08` or `git checkout feat/w08-rag-evaluation-release-gate` fails | Before release the tag does not exist yet (Week 08 is in review), and a fresh or `--single-branch` clone has only `main`, so the pull request branch was never fetched. | Run the whole checkout block from [Copy-paste setup](#copy-paste-setup): it uses `week-08` when the tag exists and otherwise runs `git fetch origin feat/w08-rag-evaluation-release-gate:refs/remotes/origin/feat/w08-rag-evaluation-release-gate` before `git checkout -B feat/w08-rag-evaluation-release-gate origin/feat/w08-rag-evaluation-release-gate`. |
| uv says the lockfile needs to be updated but `--locked` was given | `pyproject.toml` or `uv.lock` was edited locally. | `git checkout -- pyproject.toml uv.lock`; never add packages to make the lab run. |
| `DatasetError ... malformed_line` or `invalid_label` | A JSONL line is not one strict JSON object, or a field is missing, unknown or inconsistent. | Fix the line; the message names the file and line number. |
| `duplicate_case_id` or `unordered_case_ids` | Two cases share an ID, or IDs are out of order. | Give every case a unique ID in ascending order. |
| `dangling_source` or `inaccessible_source` | An expected source is not a current source, or the case's principal may not read it. | Label only current, accessible sources; for a denied case use no source and `expected_access: denied`. Never widen the scope. |
| `label_leak` | A label names a document outside its principal's scope. | Remove the identifier from the label; describe the denial without naming it. |
| `split_leakage` or `split_mismatch` | Related cases sit in different splits, or the split differs from the algorithm. | Keep groups whole; recompute with `assign_splits` in a NEW dataset version. |
| `holdout_digest_mismatch`, `holdout_membership_changed` or `dataset_digest_mismatch` | The dataset changed after the freeze. | Restore `eval_v1.jsonl` (`git checkout -- fixtures/rag/eval_v1.jsonl`), or create `eval-v2` with a new manifest and review. Never refreeze `eval-v1` after tuning. |
| `corpus_mismatch` | The policies, the manifest or the corpus update changed. | Restore the fixtures; a different corpus needs a new dataset version. |
| A metric shows `n/a` or a denominator of 0 | The cohort is empty (for example no answerable case). | Expected; the value is not applicable, never a made-up number. |
| An expected-empty case is missing from recall | By design: an empty expected set has no recall. | Read the abstention cohort lines instead. |
| `abstained`, reason `unknown_citation` | The reply cited a chunk that was not in this request's evidence pack (invented, unretrieved, stale or out of scope). | Expected protection; fix retrieval or the script, never the allowlist. |
| Verdict `false_answer` | An expected-abstain case was answered. | A hard gate failure; fix the configuration on development data. |
| Verdict `runner_error` with `stale_index` | A source changed during the run. | Rerun on an unchanged corpus; errors are never counted as abstentions. |
| `RunnerError (k_mismatch)` or `(undeclared_change)` | The configuration's `top_k` differs from the gate, or a changed parameter is not declared. | Keep `k` 3 and list every changed parameter in `changed_parameters`. |
| Timing or usage shows `not available` | The mock reports no tokens; timings appear only in the default run. | Expected; never fill in invented numbers. |
| The demo exits with status 3 | The release gate failed for the candidate. | This is the recorded result. Read section 6; do not lower a threshold or edit the holdout to pass. |

Never fix an error by bypassing access checks, widening a scope, editing the holdout after
tuning or lowering a threshold without a reviewed, pre-registered reason.

## What to try next

- Hand-calculate Recall@3, Precision@3, MRR and nDCG@3 for expected `{A, B}` (grades 2 and
  1) and ranking `[C, B, A]`, then check with `score_case` from `retrieval_metrics.py`.
- Copy `eval_v1.jsonl`, change one development label, load the copy with `load_dataset`
  and `validate_dataset`, and read the error; then pass it to `load_frozen_dataset` and see
  the digest refusal.
- Compare the baseline and a probe on the development split with `harness.run` and
  `compare_metrics`.
- Make a deliberate retrieval regression (for example `PipelineConfig(mode="vector_only")`)
  and read which cases regress and why.
- Build a provider that always answers (see `tests/week08/week08_support.py`, `always`) and
  watch the gate's `no_false_answer_on_expected_empty` invariant fail.
- Cite a chunk that was not retrieved and inspect the `unknown_citation` abstention and the
  `citation_provenance` category.
- Review five cases yourself with the rubric in `eval_human_review_v1.json` before reading
  the recorded labels, and note where you disagree.
- Explain in your own words why an optional model judge would not be ground truth, and what
  a calibration against the human subset would need.

## Limitations

- 30 synthetic cases (9 holdout) on 10 short synthetic documents (51 chunks), written by one
  author; labels, scripted replies and the human review are not independent. Not a
  statistical sample; no confidence interval.
- One recorded labeling inconsistency: `w08-c01` and `w08-c06` ask nearly the same question
  with different expected outcomes (see the human review).
- Source-level metrics hide chunk-level ranking (the `w08-c01` finding).
- Illustrative fixed vectors (most new queries get an empty dense branch); a simulated
  reranker with no scores for the changed version 2 chunks; scripted mock answers. A live
  provider and a model judge were **NOT_RUN**.
- Validation proves provenance, not semantic entailment; provenance-only answers are counted,
  not called faithful.
- Measured timings are local Python harness times on a tiny corpus, not model or production
  latency; there are no token counts and no cost.
- Principals are a local simulation, not authentication.
- The holdout has been run for the gate; a new candidate needs a new dataset version to be
  judged without bias.

## Recorded results and design notes

- [reports/week08/results.md](../../reports/week08/results.md): environment, commands, test
  counts, the per-case holdout comparison, the gate decision, timing methodology and
  limitations.
- [ADR 0008](../../docs/adr/0008-rag-evaluation-dataset-and-release-gate.md), the
  [feature note](../../docs/features/w08-rag-evaluation-release-gate.md) and the
  [RAG flow](../../docs/architecture/rag-flow.md).
- Status: code **In review** (not merged, not tagged, not released); learner and publication
  status are tracked separately.
