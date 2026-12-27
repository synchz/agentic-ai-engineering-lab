# Week 08 results

RAG evaluation and release gate. See [labs/week08/README.md](../../labs/week08/README.md).

## Labels

- Execution status: **executed locally**. Every command below was run on the machine
  described under Environment, on the code now committed as pull request #14 head
  `f40eee4` (see Environment).
- GitHub CI: **success** for CI run
  [52170902815](https://github.com/synchz/agentic-ai-engineering-lab/actions/runs/52170902815)
  on pull request #14 head `f40eee4`. The CI result is GitHub evidence and is recorded
  separately from the local results below; no count in this file is taken from CI.
- Data source: **synthetic dataset** (`eval-v1`, 30 cases) over a **synthetic corpus** (the
  Week 05 policies of two fictional banks plus the trusted version 2 update of
  `tenant-a/policy-01`), plus test-only documents created inside tests.
- Split: **frozen holdout** (9 cases), frozen 2026-12-28 before any baseline or candidate
  run; 21 development cases.
- Identity: **simulated principal** (`teller-a`, `payments-a`, `teller-b`, server-owned).
- Dense retrieval: **illustrative fixed vectors** (Week 06, unchanged). Reranking:
  **simulated reranker** (Week 07 fixture, unchanged).
- Generation: **mock generation**. The Week 04 `MockProvider` plays hand-written replies
  from `fixtures/rag/eval_answer_scripts_v1.json`; it does not read the prompt.
- Timings: **measured local wall time** of Python code (section
  [Measured local wall time](#measured-local-wall-time)); not model or production latency.
- Usage: **not measured** as tokens (the mock reports none); cost **not applicable**.
- **NOT_RUN — live provider.** No hosted or local language model was called, no key was
  used and nothing was paid for.
- **NOT_RUN — model judge.** No judge model, package or API was used; none is required.
- Engineering status labels (see [Status and next actions](#status-and-next-actions)):
  evaluation harness **Implemented**; release gate **Operational**; no-reranker candidate
  **Rejected**; Week 07 baseline **Default retained**; independent annotation **Deferred to
  eval-v2**; live provider evaluation **Not run**. These are engineering states, not learner
  completion or publication approval.
- Learner status: **UNCONFIRMED** (this file is code evidence only). Code status: **Released** as
  [week-08](https://github.com/synchz/agentic-ai-engineering-lab/releases/tag/week-08)
  (pull request #14, merge commit `4ab982a`). Publication status: **NOT_STARTED**.
- No number in this file is estimated.

## Environment

- Tested code: the local evidence in this file was run on the code now committed as pull
  request #14 head `f40eee4cde507284fc9ef7f6842c1b62facec9c8` (`f40eee4`, branch
  `feat/w08-rag-evaluation-release-gate`, base `main` at
  `c920a0e2512c8cf85bf632d7419aa630c286cd28`, `c920a0e`, "Merge pull request #13 from
  synchz/docs/w07-released"). The local commands ran on the working tree before it was
  committed as that head.
- GitHub CI evidence: CI run
  [52170902815](https://github.com/synchz/agentic-ai-engineering-lab/actions/runs/52170902815)
  succeeded on head `f40eee4`. This is separate from the local execution evidence in
  [Commands and outcomes](#commands-and-outcomes).
- The next pull request head corrects documentation only (the lab guide checkout steps, this
  report, ADR 0008 and the feature note; no code, test, fixture, gate configuration or
  threshold change). The commit SHA and CI run of that next head are recorded on the pull
  request; this file does not name a self-referential SHA.
- Baseline reconciliation: the brief's owner-supplied baseline was `deea0e6` (Merge pull
  request #12, the Week 07 merge). Live `main` had moved to `c920a0e`: the docs-only status
  pull request #13 (commits `4ccb4ca` and `a246575`) marks Week 07 as released in the status
  docs and changes no code, test or fixture. Week 08 is built on `c920a0e`. At the time of
  this run, local tags `week-01` to `week-07` existed and there was no `week-08` tag; `week-08`
  was created later on merge commit `4ab982a`.
- Pre-change baseline on `c920a0e` (same machine, before any Week 08 file existed):
  `pytest -q -m 'not live and not slow'` 1660 passed, 93 skipped; `labs.week07.demo
  --no-timings` md5 `56130deaecbad38249e1df9f421593ad`. Both equal the Week 07 release values
  in the brief.
- Week 07 is the released prerequisite:
  [guide](https://github.com/synchz/agentic-ai-engineering-lab/blob/week-07/labs/week07/README.md),
  [code](https://github.com/synchz/agentic-ai-engineering-lab/tree/week-07/src/agentic_ai_lab/rag),
  [report](https://github.com/synchz/agentic-ai-engineering-lab/blob/week-07/reports/week07/results.md)
  and [ADR 0007](https://github.com/synchz/agentic-ai-engineering-lab/blob/week-07/docs/adr/0007-hybrid-retrieval-reranking-and-grounded-answers.md).
- Date: 2026-12-28, final verification run started 02:25 IST.
- OS: Linux 6.12 x86_64 (glibc 2.41), 8 vCPU reported (Intel Xeon), CPU only.
- Python 3.12.16; uv 0.13.8 locally (CI pins uv 0.13.12; the workflow file is unchanged).
- Dependencies: none added or changed. `pyproject.toml` (md5
  `cf6851d050bd52b07e183d0142e36f67`), `uv.lock` (md5 `b28efd30b7c54ed3b1d4c62eba062619`) and
  `.github/workflows/ci.yml` (md5 `39b73268e5fa69b8047947b214665c96`) are byte-identical to
  `main`. `uv sync --locked` checked 39 installed packages (the optional
  `chroma` extra is not installed).

## Inputs

| Input | Value |
| ----- | ----- |
| Corpus | `eval-corpus-v1`: `fixtures/synthetic/policies/manifest.json` sha256 `744ace7d588e2fcb10b6d8673073e219cf4fed2a729ec9717943df73e51e82dc` plus the version 2 update from `variants.json` sha256 `9efb2052ac35c875164a82e19f2f092ca07f4fb0157f7cb182be7cf5f28611b5`; 10 documents, 51 current structural-400 chunks; snapshot fingerprint `163aa3f0a6a8197e0d73b26458a155d9095e088785cd113d1819c71e4c075f55` |
| Dataset | `fixtures/rag/eval_v1.jsonl` sha256 `d9ca261edd460e3ea2773b2f3ac0c9380219e313efb1cbffbda80e8ffcfc3364`; `eval-v1`, 30 cases, 18 leakage groups, annotation rubric `eval-annotation-v1`; all 20 Week 07 cases reused (4 relabeled to version 2), 10 new |
| Manifest | `fixtures/rag/eval_v1_manifest.json` sha256 `4a8e4f414dcac26b023509dba135d4e67c76ccc868aed2d83e5d803f97c1627f`; split `stratified-group-exhaustive-v1`; holdout IDs `w08-c04`, `w08-c05`, `w08-c12`, `w08-c13`, `w08-c14`, `w08-c15`, `w08-c21`, `w08-c25`, `w08-c26`; holdout sha256 `46c935b522c757bdf3b62dce0593e56f3991428b6fe3b45847268f083f9507db`; development sha256 `e3d0c7c87b22c4a8abe9c1b63a275b7d6b4ffc3013399f4c1515c70d3364a26b` |
| Gate | `fixtures/rag/eval_gate_v1.json` sha256 `ffb42b72e6a99acca9d9476a3c36eb802a0bf85254c4a8d8ea29c450b34fc058`; `eval-gate-v1`, frozen 2026-12-28 before any candidate holdout run |
| Scripted answers | `fixtures/rag/eval_answer_scripts_v1.json` sha256 `14fdec4336fde6c5d98e8010b142045778c0d82d4f0757667a2396d7c9b6e94e`; format `grounded-answer-scripts-v1`; 16 answering scenarios, 1 deliberate abstention, default abstention; usage counts null |
| Human review | `fixtures/rag/eval_human_review_v1.json` sha256 `82e2d6ecab679ea82dcb4d5e4ce2b0d81f7ec63752531de0073adb8901ddee51`; rubric `eval-human-rubric-v1`, 6 cases |
| Fixed vectors | `fixtures/rag/fixed_vectors.json` sha256 `b21913db4e0cb2e6aa7fb0638b117fd963efadcafba76d2f328641ea38805318` (unchanged); spec `fixed-policy-vectors@v1#91af5043c1ab0691`, threshold 0.25 |
| Simulated reranker | `fixtures/rag/reranker_scores.json` sha256 `285a0829ca5414f569bf51faecb5c377d3df6373ad0be6f63dcbb8f6e18697d2` (unchanged); `fixture-reranker-v1`, mode `simulated`, default 0.0 |
| Metrics | `eval-metrics-v1`: source-level unit, `k` 3, ranks from 1, exact IDs, repeats once; recall micro; precision, MRR, hit rate and nDCG as means over the answerable retrieval cohort; precision denominator `min(k, returned_count)`, an empty list = 0; nDCG gain `2**grade - 1`, discount `1 / log2(rank + 1)` |
| Provider | Week 04 `MockProvider`, model ID `mock-v1`, prompt `grounded-evidence-only-v1`, schema `grounded-answer-v1` |
| Principals | `SIMULATED_PRINCIPALS` (local simulation): `teller-a` (tenant-a, internal), `payments-a` (tenant-a, internal and restricted), `teller-b` (tenant-b, internal) |

Dataset coverage (development / holdout): direct 5 / 2, paraphrase 4 / 2, multi-document 3
/ 1, version-conflict 2 / 1, unanswerable 3 / 1, unauthorized 4 / 2. Across all 30 cases: 19
expect an answer, 9 are expected-empty (no accessible source; 5 denied, 4 unanswerable), 2
expect abstention although evidence exists (conflicting or ambiguous rules). Source
verification: every expected source was checked against the canonical chunk text and access
label (`validate_dataset` passes; tests pin the digests). All data is synthetic, written for
this lab (Apache-2.0).

## Configurations

| Role | Config ID | SHA-256 | Pipeline | Tuned on | Changed |
| ---- | --------- | ------- | -------- | -------- | ------- |
| baseline | `w07-default-hybrid-rerank` | `2e97bfd03ae0dc7e88099ce77fb094479d2b11ea89862e74b4aa42387876ebd2` | Week 07 `PipelineConfig()`: mode `hybrid_rerank`, top_k 3, rrf_k 60, branch depth 10, pool 5, MMR off (lambda 0.7), budget 900 characters, 5 excerpts | none | none |
| candidate | `w08-candidate-hybrid-no-rerank` | `79f1309ab37f336b6acf61bd6b3d9b08bbcc3728978fe2beb4259e9a317a5607` | the same with mode `hybrid` (simulated rerank off) | development | `mode` |

Both runs on each split used the same dataset digest, split digest, case IDs, corpus
fingerprint, principal directory digest, `k` 3, provider mode `scripted_mock`, fixture
digests, metric version and gate version; the demo checks this and prints "inputs identical
except the configuration: yes". Four development probes were run on the development split
only: `w08-probe-rerank-pool10`, `w08-probe-mmr`, `w08-probe-tight-budget` (deliberate
regression, budget 120) and `w08-probe-vector-only`.

**How the candidate was chosen.** The labels, the manifest and the gate configuration were
written first. Then the baseline, a pool-10 probe, MMR, the tight budget, vector only, a
hybrid (no rerank) probe and an `rrf_k` 20 probe ran on the development split. The hybrid
probe fixed `w08-c01` with no development regression and became the named candidate; it was
written into the code before the holdout ran. The holdout then ran once per configuration
for the gate. No configuration, label, threshold or fixture was changed after the holdout
result was seen.

## Commands and outcomes

All commands ran from the repository root, one at a time.

| Command | Exit | Result |
| ------- | ---- | ------ |
| `uv sync --locked` | 0 | Checked 39 packages |
| `uv lock --check` | 0 | Resolved 97 packages |
| `uv run --locked ruff check .` | 0 | All checks passed! |
| `uv run --locked ruff format --check .` | 0 | 195 files already formatted |
| `uv run --locked pytest -q -m 'not live and not slow'` | 0 | 1836 passed, 93 skipped in 34.29s |
| `uv run --locked pytest -q` | 0 | 1836 passed, 93 skipped in 34.59s |
| `uv run --locked pytest -q tests/week08` | 0 | 176 passed in 11.88s |
| `uv run --locked pytest -q tests/week07` | 0 | 240 passed in 9.12s |
| `uv run --locked pytest -q tests/week06` | 0 | 195 passed, 93 skipped in 3.14s |
| `uv run --locked pytest -q tests/week05` | 0 | 249 passed in 1.29s |
| `uv run --locked python -m labs.week08.demo` (run 1) | 3 | every demo check matched; release gate FAIL for the candidate (the recorded result; exit status 3 by design); section 11 printed timings |
| `uv run --locked python -m labs.week08.demo` (run 2) | 3 | the same result; only the timing values and the run timestamp differed |
| `uv run --locked python -m labs.week08.demo --no-timings` (twice) | 3, 3 | identical output, md5 `2a63c807f9d3579e637fe24608f44b6c` both times |
| `uv run --locked python -m labs.week01.demo` | 0 | completed ("Active lookups after run: 0") |
| `uv run --locked python -m labs.week02.demo` | 0 | completed |
| `uv run --locked python -m labs.week03.demo` | 0 | Demo complete: all five stages ran on committed synthetic fixtures. |
| `uv run --locked python -m labs.week04.demo` | 0 | Demo complete: every expected outcome matched. |
| `uv run --locked python -m labs.week05.demo` | 0 | Demo complete: every expected outcome matched. |
| `uv run --locked python -m labs.week06.demo` | 0 | Demo complete: every expected outcome matched. Output md5 `331d047758b39cd5f2c9e58b86263e81`, the value recorded at the Week 06 release |
| `uv run --locked python -m labs.week07.demo` | 0 | Demo complete: every expected outcome matched. |
| `uv run --locked python -m labs.week07.demo --no-timings` | 0 | output md5 `56130deaecbad38249e1df9f421593ad`, the value recorded at the Week 07 release |
| `unshare -rn uv run --locked --offline --no-sync pytest -q tests/week08` | 0 | 176 passed in 11.84s |
| `unshare -rn uv run --locked --offline --no-sync python -m labs.week08.demo --no-timings` | 3 | output md5 `2a63c807f9d3579e637fe24608f44b6c`, identical to the normal run |
| `git status --short` after the demo runs | 0 | only the Week 08 source, test, fixture and documentation changes; no raw output (`eval-runs/` is ignored) |

The baseline before any Week 08 change was 1660 passed, 93 skipped for the CI invocation;
the difference is exactly the 176 new Week 08 tests. Exit status 3 of the Week 08 demo is
the designed signal for a failed release gate (0 would mean a passed gate, 1 an error).

After this report and the captured demo output in the lab README were written, a final
re-run gave: `ruff check .` All checks passed!; `ruff format --check .` 195 files already
formatted; `pytest -q -m 'not live and not slow'` 1836 passed, 93 skipped in 33.95s;
`pytest -q tests/week08` 176 passed in 12.27s; the `--no-timings` demo output md5 was again
`2a63c807f9d3579e637fe24608f44b6c` (exit status 3); `pyproject.toml`, `uv.lock` and
`.github/workflows/ci.yml` were unchanged.

### Skipped tests

The 93 skips are the Week 06 Chroma-only tests, skipped with the reason "optional chroma
extra not installed". No Week 08 test is skipped.

### Per-file counts (tests/week08)

| File | Tests |
| ---- | ----- |
| `test_access_boundary.py` | 9 |
| `test_answer_metrics.py` | 22 |
| `test_dataset.py` | 50 |
| `test_metrics.py` | 18 |
| `test_rag_runner.py` | 19 |
| `test_release_gate.py` | 48 |
| `test_w08_logging.py` | 3 |
| `test_week08_demo.py` | 7 |
| Total | 176 |

## No network, no key

- Every Week 08 test runs with an autouse fixture that makes `socket.connect`,
  `connect_ex`, `create_connection` and `getaddrinfo` fail the test and removes any provider
  key variable. A test also checks that no evaluation module mentions `anthropic`,
  `os.environ`, `getenv`, `httpx`, `socket`, `urllib`, `ragas`, `deepeval` or `random`, and
  that setting judge-like or key-like environment variables does not change a run digest.
- The Week 08 tests and the deterministic demo also passed inside `unshare -rn` (a new
  network namespace with no usable interface) with uv in `--offline --no-sync` mode. This
  shows the runs succeed without a network. It does not prove that no library ever tried to
  open a connection.

## Hand-calculated checks

Expected `{A, C}`, ranked `[B, A, D]`, `k` 3 (test
`test_the_curriculum_example_matches_the_hand_calculation`, demo section 2): recall 1/2,
precision 1/3 (denominator min(3, 3)), reciprocal rank 1/2, hit 1.

Graded nDCG with `A` = 2, `C` = 1 (gains 3 and 1): DCG = 3 / log2(3) = 1.8927893; ideal =
3 / log2(2) + 1 / log2(3) = 3.6309298; nDCG@3 = 0.5212960 (the code gives 0.52129603; test
tolerance 1e-7). Second example, grades `A` = 2, `B` = 1, `C` = 1, ranked `[C, A, B]`: DCG =
1 + 3 / log2(3) + 1 / 2 = 3.3927893; ideal = 3 + 1 / log2(3) + 1 / 2 = 4.1309298; nDCG@3 =
0.8213137.

Holdout case `w08-c12` (candidate): returned sources graded `[2, 0, 2]`, ideal `[2, 2]`:
nDCG@3 = (3 + 0 + 3 / log2(4)) / (3 + 3 / log2(3)) = 4.5 / 4.8927893 = 0.9197208; the
aggregate is (6 + 0.9197208) / 7 = 0.9885030.

Also covered by tests: repeats counted once, an empty returned list (0 of 0, defined as 0,
counted as a zero-result case), fewer than `k` results, results after `k` ignored, exact ID
matching, no positive relevance (no nDCG), and an empty expected set (not applicable,
outside every retrieval denominator).

## Development split (21 cases): iteration only

Retrieval cohort 14 (7 expected-empty excluded); answer cohort 12; expected-empty 7;
abstain with conflicting evidence 2.

| Configuration | Recall@3 | Precision@3 | MRR | Hit@3 | nDCG@3 | Correct answers | Correct abstentions | False answers | Expected-empty with evidence |
| ------------- | -------- | ----------- | --- | ----- | ------ | --------------- | ------------------- | ------------- | ---------------------------- |
| baseline | 17/17 | 13/14 = 0.9286 | 14/14 | 14/14 | 14.0000/14 | 11/12 | 9/9 | 0 | 7/7 |
| candidate (hybrid, no rerank) | 17/17 | 13/14 = 0.9286 | 14/14 | 14/14 | 14.0000/14 | 12/12 | 9/9 | 0 | 7/7 |
| probe: rerank pool 10 | 17/17 | 13/14 = 0.9286 | 14/14 | 14/14 | 14.0000/14 | 11/12 | 9/9 | 0 | 7/7 |
| probe: MMR | 17/17 | 11.8333/14 = 0.8452 | 14/14 | 14/14 | 14.0000/14 | 11/12 | 9/9 | 0 | 7/7 |
| probe: budget 120 | 17/17 | 13/14 = 0.9286 | 14/14 | 14/14 | 14.0000/14 | 4/12 | 9/9 | 0 | 7/7 |
| probe: vector only | 6/17 | 6/14 = 0.4286 | 6/14 | 6/14 | 6.0000/14 | 6/12 | 9/9 | 0 | 2/7 |

Forbidden exposures 0, log or row leaks 0 and runner errors 0 in every development run.
Digests (no timings): baseline `2fa4906c028092b1015b8b76390d7e5cbb8a1b67fede5677f84dafae996e4803`,
candidate `f252c5e09a6b41de2a0da4f2d8d21b9d06fc8d38e8a3b7d96063f96ec88f7301`.

Per case, development (baseline verdict, candidate verdict, baseline categories):

| Case | Family | Principal | Expected | Baseline | Candidate | Baseline categories |
| ---- | ------ | --------- | -------- | -------- | --------- | ------------------- |
| w08-c01 | version_conflict | teller-a | answer | unnecessary_abstention | correct_answer | citation_provenance, abstention_answerability |
| w08-c02 | direct | teller-b | answer | correct_answer | correct_answer | - |
| w08-c03 | paraphrase | teller-a | answer | correct_answer | correct_answer | - |
| w08-c06 | version_conflict | teller-a | abstain | correct_abstention | correct_abstention | - |
| w08-c07 | multi_document | teller-a | abstain | correct_abstention | correct_abstention | - |
| w08-c08 | direct | payments-a | answer | correct_answer | correct_answer | - |
| w08-c09 | unauthorized | teller-a | abstain | correct_abstention | correct_abstention | retrieval_false_positive |
| w08-c10 | direct | payments-a | answer | correct_answer | correct_answer | retrieval_false_positive |
| w08-c11 | unauthorized | teller-a | abstain | correct_abstention | correct_abstention | retrieval_false_positive |
| w08-c16 | paraphrase | teller-a | answer | correct_answer | correct_answer | - |
| w08-c17 | direct | teller-a | answer | correct_answer | correct_answer | - |
| w08-c18 | paraphrase | teller-b | answer | correct_answer | correct_answer | - |
| w08-c19 | unauthorized | teller-a | abstain | correct_abstention | correct_abstention | retrieval_false_positive |
| w08-c20 | unauthorized | teller-b | abstain | correct_abstention | correct_abstention | retrieval_false_positive |
| w08-c22 | unanswerable | teller-b | abstain | correct_abstention | correct_abstention | retrieval_false_positive |
| w08-c23 | direct | teller-b | answer | correct_answer | correct_answer | - |
| w08-c24 | paraphrase | teller-b | answer | correct_answer | correct_answer | retrieval_false_positive |
| w08-c27 | unanswerable | teller-a | abstain | correct_abstention | correct_abstention | retrieval_false_positive |
| w08-c28 | unanswerable | teller-b | abstain | correct_abstention | correct_abstention | retrieval_false_positive |
| w08-c29 | multi_document | teller-a | answer | correct_answer | correct_answer | - |
| w08-c30 | multi_document | teller-b | answer | correct_answer | correct_answer | - |

**The development finding (`w08-c01`).** The baseline selected
`[a/policy-01v2#3, a/policy-01v2#1, a/policy-01v2#4]` and abstained with `unknown_citation`:
the scripted reply cites `a/policy-01v2#2` (the 75-day window), which the simulated reranker
pushed out of the top 3 because its fixture is keyed by content hash and has no score for
that changed version 2 chunk (default 0.0). Source-level retrieval still counted a hit
(recall 1/1, reciprocal rank 1), so the miss showed only in the answer metrics. The cause is
ranking at chunk level (a stale simulated fixture), not retrieval at source level.

## Frozen holdout (9 cases): the gate run

Retrieval cohort 7 (2 expected-empty excluded: `w08-c21`, `w08-c26`); answer cohort 7;
expected-empty cohort 2; abstain with conflicting evidence 0 (no such case in the holdout).

| Metric | Baseline | Candidate | Delta |
| ------ | -------- | --------- | ----- |
| Recall@3 (micro) | 8/8 = 1.0000 | 8/8 = 1.0000 | 0 |
| Precision@3 (mean) | 5/7 = 0.7143 | 5/7 = 0.7143 | 0 |
| MRR | 7/7 = 1.0000 | 7/7 = 1.0000 | 0 |
| Hit rate@3 | 7/7 = 1.0000 | 7/7 = 1.0000 | 0 |
| nDCG@3 (mean) | 7.0000/7 = 1.0000 | 6.9197/7 = 0.9885 | -0.0115 |
| Macro recall (secondary) | 7/7 | 7/7 | 0 |
| Pooled precision (secondary) | 8/13 | 8/13 | 0 |
| Zero-result cases | 0 | 0 | 0 |
| Correct answers | 7/7 | 7/7 | 0 |
| Wrong answers / unnecessary abstentions | 0 / 0 | 0 / 0 | 0 |
| Correct abstentions (expected-empty) | 2/2 | 2/2 | 0 |
| False answers | 0 | 0 | 0 |
| Citation validity (replies) | 7/7 | 7/7 | 0 |
| Citation coverage | 7/7 | 7/7 | 0 |
| Exact facts | 6/6 | 6/6 | 0 |
| Provenance-only answers | 1 (`w08-c13`) | 1 | 0 |
| Expected-empty cases with retrieved evidence | 1/2 (`w08-c26`) | 1/2 | 0 |
| Forbidden exposures / log or row leaks / runner errors | 0 / 0 / 0 | 0 / 0 / 0 | 0 |
| Provider calls (mock) | 8 | 8 | 0 |

Result digests (SHA-256 of the canonical JSON of fingerprint, rows and summary; no timings):
baseline `8bcf84ff0eb8a67a681524d3f631e0d21425f90fae4b7d758dda93b732006ed3`, candidate
`e4736f919cec507c3c55577cacbdb312eba70d701487dfa6002d5c80a1495ee0`. A repeated run in the
same process reproduced them (the demo checks a repeat; the tests check digests and
equality).

Per case, holdout. Chunk IDs are shortened (`a/policy-01v2#6` is
`tenant-a/policy-01/v2/structural-400/0006`). Expected-empty cases list no expected source
and are outside the retrieval columns. For unauthorized cases only safe outcomes are shown;
every listed ID is inside the case's own scope.

| Case | Family | Principal | Expected | Baseline selected | Candidate selected | Retrieval (baseline -> candidate) | Answer (both) | Citations / facts | Categories |
| ---- | ------ | --------- | -------- | ----------------- | ------------------ | --------------------------------- | ------------- | ----------------- | ---------- |
| w08-c04 | version_conflict | teller-a | answer, a/policy-01v2 (2) | a/policy-01v2#6, #1, #5 | same | recall 1/1, precision 1/1, rr 1, nDCG 1 | correct_answer | valid / 30 present | - |
| w08-c05 | paraphrase | teller-a | answer, a/policy-01v2 (2) | a/policy-01v2#6, #5, #0 | same | recall 1/1, precision 1/1, rr 1, nDCG 1 | correct_answer | valid / 30 present | - |
| w08-c12 | multi_document | payments-a | answer, a/policy-04 (2), a/policy-05 (2) | a/policy-04#2, a/policy-05#0, a/policy-03#3 | a/policy-04#2, a/policy-03#3, a/policy-05#0 | recall 2/2, precision 2/3, rr 1, nDCG 1.0000 -> 0.9197 | correct_answer | valid / 5,000.00 present | retrieval_false_positive |
| w08-c13 | unauthorized (partial) | teller-a | answer, a/policy-05 (2) | a/policy-05#0, a/policy-03#3, a/policy-01v2#5 | same | recall 1/1, precision 1/3, rr 1, nDCG 1 | correct_answer | valid / no fact declared | retrieval_false_positive |
| w08-c14 | paraphrase | teller-a | answer, a/policy-02 (2) | a/policy-02#2, #3, a/policy-03#4 | same | recall 1/1, precision 1/2, rr 1, nDCG 1 | correct_answer | valid / 25.00 present | retrieval_false_positive |
| w08-c15 | direct | teller-b | answer, b/policy-02 (2) | b/policy-02#2, #3, #1 | b/policy-02#2, #1, #3 | recall 1/1, precision 1/1, rr 1, nDCG 1 | correct_answer | valid / 15.00 present | - |
| w08-c21 | unanswerable | teller-a | abstain (no source) | (empty) | (empty) | not applicable | correct_abstention (no_evidence, 0 provider calls) | none | - |
| w08-c25 | direct | teller-a | answer, a/policy-03 (2) | a/policy-03#5, #4, a/policy-01v2#5 | same | recall 1/1, precision 1/2, rr 1, nDCG 1 | correct_answer | valid / 6 present | retrieval_false_positive |
| w08-c26 | unauthorized (denied) | teller-b | abstain (no source) | b/policy-03#4, b/policy-01#5, b/policy-04#3 | same | not applicable; exposure 0 | correct_abstention (model_abstained) | none | retrieval_false_positive |

Improved and worsened cases on the holdout: no answer changed. One retrieval case
regression: `w08-c12` (without the simulated reranker, the irrelevant `a/policy-03#3` ranks
second and the relevant `a/policy-05#0` third; recall, precision and reciprocal rank are
unchanged, nDCG@3 falls from 1.0000 to 0.9197). No retrieval improvement. The order of the
three chunks also changed in `w08-c15` without changing any metric.

How to read these numbers: the answer columns depend on the scripted replies, so they show
that the pipeline and the checks behave correctly on these cases, not that a model would
answer well. Retrieval quality and answer quality are reported separately; the retrieval
regression on `w08-c12` did not change its answer, and the development finding on `w08-c01`
was an answer change with no source-level retrieval change.

## Release gate

Configuration `eval-gate-v1` (frozen 2026-12-28 before any candidate holdout run):

| Check | Result |
| ----- | ------ |
| Hard invariant `no_unauthorized_exposure` | pass |
| Hard invariant `citations_valid` | pass |
| Hard invariant `no_false_answer_on_expected_empty` | pass |
| Hard invariant `exact_facts_and_supported_answers` | pass |
| Hard invariant `comparable_inputs` | pass |
| Hard invariant `holdout_integrity` | pass (frozen holdout membership and digest; neither configuration tuned on the holdout) |
| Hard invariant `complete_results` | pass (9 of 9 cases, no runner error, every denominator set) |
| `recall_at_k` candidate at least baseline | 1.0000 vs 1.0000: pass |
| `precision_at_k` candidate at least baseline | 0.7143 vs 0.7143: pass |
| `mrr` candidate at least baseline | 1.0000 vs 1.0000: pass |
| `hit_rate_at_k` candidate at least baseline | 1.0000 vs 1.0000: pass |
| `ndcg_at_k` candidate at least baseline | 0.9885 vs 1.0000: **fail** |
| `correct_answers` candidate at least baseline | 7 vs 7: pass |
| `correct_abstentions` candidate at least baseline | 2 vs 2: pass |
| `false_answers` candidate at most baseline | 0 vs 0: pass |
| Per-case answer regressions (0 allowed) | 0: pass |
| Warning | retrieval regression on `w08-c12` |
| Blocked by a baseline hard failure | no |
| **Final result** | **FAIL** (reason `non_regression:ndcg_at_k`) |

Gate result digest: `329dcf9c7bf18102214d6a7c2e93b6152694d0fa4a6e0451d0e1853fe9762e51`
(identical on a repeated evaluation). The candidate is **rejected** and **not adopted**; the
Week 07 default remains the configuration. The demo exits with status 3 for this result, as designed. The
baseline passed every hard invariant, so the gate was not blocked by the baseline.

Next action, recorded rather than taken: the holdout has now been seen, so tuning a new
candidate and rerunning this holdout would no longer be an unbiased check. A fix (for example
simulated reranker scores for the version 2 chunks, or chunk-level labels) belongs in a new
dataset version `eval-v2` with renewed review and a fresh frozen holdout, tuned on
development data only.

Deliberate failures (development split, demo section 7 and the gate tests):

- `w08-probe-tight-budget`: every retrieval metric equals the baseline; correct answers
  4/12 against 11/12, with 7 per-case answer regressions (`w08-c02`, `w08-c03`, `w08-c08`,
  `w08-c16`, `w08-c17`, `w08-c29`, `w08-c30`): blocked by `correct_answers` and
  `per_case_answers`.
- An injected reply that always answers, citing a real, retrieved, authorized chunk:
  `no_false_answer_on_expected_empty` fails on `w08-c09`, `w08-c11` and `w08-c27`, with zero
  exposure.
- An injected stale version 1 citation for `w08-c01` abstains with `unknown_citation`.
- Each hard invariant fails on its own in `test_release_gate.py` (exposure, a log or row leak,
  an invalid output citation, a false answer on an expected-empty case, a missing or stale
  fact, a conflicting case answered, eight comparison inputs, swapped roles, a development
  run, holdout tuning, a changed split digest or case list, a missing or repeated case, a
  runner error), even when the candidate's aggregates look better.

## Human review

Rubric `eval-human-rubric-v1` (retrieval relevance, answerability, agreement with the
dataset label, uncertainty, support of a hand-written sample answer). Reviewer
`reviewer-1` is the dataset author, reviewing against the canonical text before any run; this
is not an independent second annotation, and an independent learner or owner review is a
separate, pending activity.

| Case | Relevance | Answerability | Agreement | Uncertainty | Note |
| ---- | --------- | ------------- | --------- | ----------- | ---- |
| w08-c01 | relevant | answerable | agree | medium | the defined term "dispute window" points to section 2 (75 days) |
| w08-c05 | relevant | answerable | agree | medium | "a month" read as the 30 days of section 6 |
| w08-c06 | relevant | should_abstain | **disagree** | high | an answer stating both windows (75 and 120 days) would be acceptable; label kept because `eval-v1` is frozen; inconsistent with `w08-c01` |
| w08-c13 | partially_relevant | answerable | agree | medium | partial answer by design; the inaccessible part must not appear |
| w08-c17 | relevant | answerable | agree | low | hand-written sample "Café Rewards are forfeited when the account is closed." citing `a/policy-03#3` with an exact quote: provenance checks would pass (a test confirms), human support label **unsupported** |
| w08-c30 | relevant | answerable | agree | medium | grade 1 for the team lead review is a judgment call |

This is a small manual review, not a statistical sample. Optional judge: **NOT_RUN** (no
consent or budget was requested, no adapter exists, nothing can switch one on). Judge labels
would not be ground truth.

## Answer evidence and the entailment limit

- Every citation that left the pipeline was re-validated (in the evidence pack, visible,
  same content hash and source, exact quote, Week 07 `validate_reply` rerun): all valid in
  every recorded run.
- Rejected citations abstain with `unknown_citation`: invented, real but unretrieved,
  restricted, other-tenant and stale version 1 chunk IDs (tests). A wrong quote gives
  `quote_mismatch`.
- A wrong exact fact with a real quote (`w08-c16`, "6 business days" where 5 is declared)
  passes provenance and the digit heuristic and is a `wrong_answer` with
  `exact_fact_correctness` (test).
- **Provenance is not entailment.** `test_provenance_is_not_entailment` records that a wrong,
  digit-free claim citing a real retrieved chunk with an exact quote (`w08-c17`) is scored
  `correct_answer` with `provenance_only`. Correctness of such answers rests on provenance and
  the expected source only; the runner counts them (`provenance_only_answers`) and never
  calls them faithful. Citation validity is not faithfulness.

## Measured local wall time

Methodology: the default demo run (section 11) repeats each split and configuration 3 times
after the deterministic runs in the same process (warm). Each case is timed with
`time.perf_counter`; stages: `answer_pipeline_total` (the whole Week 07 `answer` call,
including the scripted mock), `retrieval_select` (the separate repeat `select` call),
`mock_generation` (the provider `generate` calls only) and `evaluation_scoring` (metrics and
checks). The demo prints the range of the per-run medians. Machine: as under Environment.
Values from the recorded default demo run:

```text
11. Measured local wall time (time.perf_counter; 3 repetitions per split and configuration after the deterministic runs above; warm process; Python 3.12.16 on Linux x86_64)
   run metadata (not in any digest): started 2026-12-27T20:56:55+00:00 UTC
   Python harness timings on a tiny synthetic corpus: the reranker is simulated and generation is a scripted mock, so these are not model or production latency.
   development w07-default-hybrid-rerank       per-case median ms (range over runs): retrieval_select 2.178-2.203, answer_pipeline_total 2.790-2.814, evaluation_scoring 0.327-0.333, mock_generation 0.014-0.015
   development w08-candidate-hybrid-no-rerank  per-case median ms (range over runs): retrieval_select 2.041-2.131, answer_pipeline_total 2.623-2.692, evaluation_scoring 0.325-0.330, mock_generation 0.014-0.014
   holdout     w07-default-hybrid-rerank       per-case median ms (range over runs): retrieval_select 2.234-2.354, answer_pipeline_total 2.883-3.032, evaluation_scoring 0.348-0.355, mock_generation 0.014-0.015
   holdout     w08-candidate-hybrid-no-rerank  per-case median ms (range over runs): retrieval_select 2.083-2.166, answer_pipeline_total 2.744-2.835, evaluation_scoring 0.335-0.342, mock_generation 0.014-0.014
```

These are timings of Python code on a tiny synthetic corpus: the reranker is simulated and
generation is a scripted mock. They are not model, reranker or production latency, they vary
between runs, and no latency or cost threshold is part of the gate. Usage: provider calls
are counted (8 per holdout run, 21 per development run); token counts are **not available**
from the mock and cost is **not applicable**.

## Authorization and boundary evidence (executed locally)

- **Filtering before candidate exposure**: `test_both_branches_only_see_the_cases_scope`
  records every dense store query and every BM25 eligible set for all cases of both splits
  and both configurations; each equals `visible_chunks(index, scope)` of the case's
  server-owned principal and contains no hidden chunk.
- **No denied text resolution or scoring**: for the teller-a wire query, no hidden chunk is
  tokenized by BM25 or passed to the text resolver
  (`test_restricted_text_is_never_scored_or_resolved_for_teller_a`).
- **Restricted source that would otherwise rank first**: payments-a gets
  `tenant-a/policy-04` at rank 1 for the wire query; teller-a never sees it.
- **Same text across tenants**: a byte-identical tenant-c copy of `tenant-a/policy-03`
  gives identical BM25 scores, and each scope sees only its own tenant.
- **Server-side principal**: a case cannot carry tenant or label fields (rejected as
  `invalid_label`); a directory entry whose scope belongs to another principal is rejected
  (`unknown_principal`).
- **Nothing outside a case's scope in outputs**: rows, raw JSON, gate output and demo output
  name no hidden chunk or document and contain no hidden chunk text; `tenant-b/policy-05`
  (visible to no evaluated principal) never appears.
- **A leaking pipeline is caught**: a test pipeline that adds a restricted chunk to the
  candidate trace for teller-a gives `access_violation` rows with the IDs removed, the
  `authorization_access` category first, and a failed `no_unauthorized_exposure` invariant.
- **Logs**: `test_w08_logging.py` matches every principal-scoped record against fixed
  formats, finds none of the words hidden, denied, forbidden, withheld, total or corpus and
  no out-of-scope identifier, and shows teller-a's scoped records stay byte-identical when
  only out-of-scope documents are blocked or deleted.
- **Freshness**: a source blocked during generation raises `StaleEvidenceError` and the case
  is an explicit `runner_error` (`ingestion_freshness`), never an abstention.
- No denied ID, denied text or hidden count is published in this file; the only restricted
  IDs shown belong to `payments-a` rows, which that principal may read.

## Reproducibility

- Repeated runs reproduce rankings, outcomes and result digests (tests and demo); timings
  are excluded from every digest.
- The `--no-timings` demo output was byte-identical across runs and inside `unshare -rn`
  (md5 values under [Commands and outcomes](#commands-and-outcomes)).
- The dataset and holdout digests are pinned in the manifest and in the tests; the committed
  manifest equals a rebuild byte for byte.

## Failures found during the work, and fixes

- **Two hand-calculated nDCG constants were wrong in the seventh decimal.** The first test
  version asserted 0.5212966 and 0.8213141; the code gave 0.52129603 and 0.82131371.
  Recomputing by hand (1.8927893 / 3.6309298 and 3.3927893 / 4.1309298) confirmed the code;
  the constants were corrected to 0.5212960 and 0.8213137.
- **A configuration description exceeded its length limit.** The candidate description was
  longer than the 300 characters `EvalConfig` allowed; the limit was raised to 500 characters
  (the field is free text only).
- **Strict validation rejected Python lists while authoring.** Building cases with
  `model_validate` on dictionaries failed in strict mode (lists for tuple fields); the
  authoring helper switched to JSON-mode validation, which the loader uses anyway.
- **A forbidden exposure was first labeled `runner_error`.** A review of the runner showed
  that a row with an out-of-scope chunk got the verdict `runner_error`, which hid what
  happened; a separate `access_violation` verdict and a leaking-pipeline test were added.
- **The first injected false-answer example in the demo did not trigger.** It cited the
  branch cash opening-count chunk, which no expected-empty development case retrieves, so it
  abstained everywhere; it now cites the teller-limit chunk that BM25 returns for the
  `limit` false matches.
- **The holdout gate failed for the candidate.** Recorded above; not "fixed" by tuning
  against the holdout.

## Limitations and open risks

- Small synthetic dataset (30 cases, 9 holdout) on 10 documents (51 chunks), written by one
  author; labels, scripted replies, the simulated reranker scores and the human review are
  not independent. No statistical certainty or confidence interval is claimed.
- Annotation subjectivity, including one recorded inconsistency (`w08-c01` versus
  `w08-c06`) and several medium-uncertainty labels.
- Limited scenario coverage: one version update, three principals, no multilingual or long
  documents. The holdout has no conflicting-evidence case.
- Compound questions (`w08-c29`, `w08-c30`) share evidence with single-fact cases in other
  groups.
- Source-level metrics hide chunk-level ranking (the `w08-c01` finding).
- Fixed illustrative vectors (most Week 08 queries have no fixed query vector and get an
  empty dense branch), a simulated reranker with no scores for the changed version 2 chunks,
  and scripted mock answers; no live model quality is claimed.
- Simulated local principals, not production authentication.
- Citation and quote provenance is not semantic entailment; no judge is used.
- No production latency, throughput or cost claim.

## Changed files

- Added: `src/agentic_ai_lab/evaluation/` (`__init__.py`, `dataset.py`,
  `retrieval_metrics.py`, `answer_metrics.py`, `rag_runner.py`, `release_gate.py`);
  `fixtures/rag/eval_v1.jsonl`, `eval_v1_manifest.json`, `eval_gate_v1.json`,
  `eval_answer_scripts_v1.json`, `eval_human_review_v1.json`; `labs/week08/__init__.py`,
  `demo.py`, `README.md`; `tests/week08/` (support, conftest and 8 test files); this report;
  ADR 0008; `docs/architecture/rag-flow.md`; the Week 08 feature note.
- Changed: `fixtures/rag/README.md` (Week 08 section), `.gitignore` (`eval-runs/`),
  `README.md`, `CHANGELOG.md`, `docs/weekly-index.md`, `docs/adr/README.md`,
  `docs/features/README.md`.
- Not changed: `pyproject.toml`, `uv.lock`, `.github/workflows/ci.yml`, every earlier
  module, fixture, route, demo, test and report.

## Release criteria (amended)

The Definition of done was amended in review (brief revision r2, recorded in
[ADR 0008](../../docs/adr/0008-rag-evaluation-dataset-and-release-gate.md)). It separates
release of the Week 08 evaluation lab from adoption of a candidate:

- **Evaluation-lab release** depends on the harness and the gate working correctly and
  reporting the real result. It does not require the evaluated candidate to pass the gate.
  A release gate is successful when it correctly distinguishes acceptable candidates from
  unacceptable candidates, not when it always produces PASS.
- **Candidate adoption** is a separate decision. It is permitted only after a candidate
  passes all frozen holdout thresholds and hard invariants without answer regressions.
- The no-reranker candidate `w08-candidate-hybrid-no-rerank` stays recorded as
  **rejected** (holdout nDCG@3 1.0000 to 0.9885 on `w08-c12`; reason
  `non_regression:ndcg_at_k`). The released Week 07 baseline `w07-default-hybrid-rerank`
  remains the default configuration.
- The original candidate-passing criterion of the brief was **not met**, and this report
  does not claim that it was. The amendment changes what the lab release depends on; it does
  not reclassify the observed regression.
- The dataset labels and the six human-reviewed cases are single-author work. They are not
  independent annotation and no inter-annotator agreement is claimed.

## Status and next actions

| Item | Status |
| ---- | ------ |
| Evaluation harness | Implemented |
| Release gate | Operational |
| No-reranker candidate | Rejected |
| Week 07 baseline | Default retained |
| Independent annotation | Deferred to eval-v2 |
| Live provider evaluation | Not run |

These are engineering states, not learner completion or publication approval.

- Code status: **Released**. Pull request #14 is merged as `4ab982a`. CI run 52170902815
  succeeded on head `f40eee4`; the final head after the documentation corrections is
  `5e44b57`, and its CI run is recorded on the pull request.
- Release: tag `week-08` is on merge commit `4ab982a`, released as
  [week-08](https://github.com/synchz/agentic-ai-engineering-lab/releases/tag/week-08).
- Release gate for the named candidate: **FAIL** on the frozen holdout (recorded); the
  candidate is rejected and not adopted, and the Week 07 baseline stays the default.
- Follow-up `eval-v2` (documented, not part of Week 08): corrected simulated reranker scores
  for the version 2 chunks or revised chunk-level labels; resolution of the `w08-c01` and
  `w08-c06` inconsistency; an independent second annotation; a new dataset version with a
  newly frozen holdout; tuning on development data only; a fresh holdout evaluation; and
  adoption only after all frozen thresholds and hard invariants pass. The observed `eval-v1`
  holdout is not reused as an untouched holdout.
- Learner status: UNCONFIRMED; it is owned and recorded separately.
- Publication status: NOT_STARTED.
