# Week 07 results

Hybrid retrieval, reranking and grounded answers. See
[labs/week07/README.md](../../labs/week07/README.md).

## Labels

- Execution status: **executed locally**. Every command below was run on the machine
  described under Environment, on the code now committed as pull request #12 head
  `694e58b` (see Environment).
- GitHub CI: **success** for CI run
  [52161331356](https://github.com/synchz/agentic-ai-engineering-lab/actions/runs/52161331356)
  on pull request #12 head `694e58b`. The CI result is GitHub evidence and is recorded
  separately from the local results below; no count in this file is taken from CI.
- Data source: **synthetic corpus**: the Week 05 policies of two fictional banks, plus
  test-only documents (a byte-identical `tenant-c` copy and small `tenant-t` texts) created
  inside tests.
- Dense retrieval: **illustrative fixed vectors** (`fixtures/rag/fixed_vectors.json`, Week 06,
  unchanged). No similarity here is evidence of learned semantic quality.
- Reranking: **simulated reranker**. `FixtureReranker` looks up hand-written scores in
  `fixtures/rag/reranker_scores.json`; it is not a model and not a benchmark.
- Generation: **mock generation**. The Week 04 `MockProvider` plays hand-written scripted
  replies from `fixtures/rag/answer_responses.json`; it does not read the prompt.
- Timings: **measured local wall time** of Python code on this machine (section
  [Measured local wall time](#measured-local-wall-time)); not model, reranker or production
  latency.
- **NOT_RUN — real cross-encoder.** No cross-encoder or other reranking model was
  downloaded, loaded or called.
- **NOT_RUN — live provider.** No hosted or local language model was called, no key was
  used and nothing was paid for.
- Learner status: **UNCONFIRMED** (this file is code evidence only; it records no learning
  time or recall). Code status: **Released** as
  [week-07](https://github.com/synchz/agentic-ai-engineering-lab/releases/tag/week-07)
  (pull request #12, merge commit `deea0e6`).
  Publication status: **NOT_STARTED**.
- No number in this file is estimated.

## Environment

- Tested code: the local evidence in this file was run on the code now committed as pull
  request #12 head `694e58b0e2815c44af1452f169e53a3675aed7e1` (`694e58b`, branch
  `feat/w07-hybrid-retrieval-grounded-answers`, base `main` at
  `de97bfc1bb4fba5b0dfad580fb0a406e989197bb`, `de97bfc`, "Merge pull request #11 from
  synchz/docs/w06-released"). The local commands ran on the working tree before it was
  committed as that head.
- GitHub CI evidence: CI run
  [52161331356](https://github.com/synchz/agentic-ai-engineering-lab/actions/runs/52161331356)
  succeeded on head `694e58b`. This is separate from the local execution evidence in
  [Commands and outcomes](#commands-and-outcomes).
- The next pull request head corrects this report only (no code, test or fixture change).
  The commit SHA and CI run of that next head are recorded on the pull request; this file
  does not name a self-referential SHA.
- Baseline reconciliation: the owner-supplied baseline was `44b8453` (Week 06 merge). The
  docs-only status pull request #11 has since been merged into `main` as `de97bfc`, which
  marks Week 06 as released in the status docs; Week 07 is built on it. At the time of this
  run, local tags `week-01` to `week-06` existed and there was no `week-07` tag; `week-07`
  was created later on merge commit `deea0e6`.
- Week 06 is the released prerequisite:
  [guide](https://github.com/synchz/agentic-ai-engineering-lab/blob/week-06/labs/week06/README.md),
  [code](https://github.com/synchz/agentic-ai-engineering-lab/tree/week-06/src/agentic_ai_lab/rag),
  [report](https://github.com/synchz/agentic-ai-engineering-lab/blob/week-06/reports/week06/results.md)
  and [ADR 0006](https://github.com/synchz/agentic-ai-engineering-lab/blob/week-06/docs/adr/0006-offline-first-vector-retrieval-and-access-filtering.md).
- Date: 2026-12-28, verification run started 01:03 IST.
- OS: Linux 6.12 x86_64 (glibc 2.41), 8 vCPU reported (Intel Xeon), CPU only.
- Python 3.12.16; uv 0.13.8 locally (CI pins uv 0.13.12; the workflow file is unchanged).
- Dependencies: none added or changed. `pyproject.toml` (md5
  `cf6851d050bd52b07e183d0142e36f67`) and `uv.lock` (md5 `b28efd30b7c54ed3b1d4c62eba062619`)
  are byte-identical to the Week 06 release handover values; `.github/workflows/ci.yml` is
  unchanged. `uv sync --locked` checked 39 installed packages (the optional `chroma` extra is
  not installed).

## Inputs

| Input | Value |
| ----- | ----- |
| Corpus | `fixtures/synthetic/policies/manifest.json` sha256 `744ace7d588e2fcb10b6d8673073e219cf4fed2a729ec9717943df73e51e82dc`; 10 documents, 50 structural-400 chunks (unchanged) |
| Fixed vectors | `fixtures/rag/fixed_vectors.json` sha256 `b21913db4e0cb2e6aa7fb0638b117fd963efadcafba76d2f328641ea38805318`; spec `fixed-policy-vectors@v1#91af5043c1ab0691`, dimension 11, cosine, threshold 0.25 inclusive (unchanged) |
| Cases | `fixtures/rag/hybrid_dev.jsonl` sha256 `7fe4bbbc128624646eae5d52d415ee8b30854c0d640e3cd518a670d2ec95edc1`; 20 cases, 15 reused from Week 06 |
| Simulated reranker | `fixtures/rag/reranker_scores.json` sha256 `285a0829ca5414f569bf51faecb5c377d3df6373ad0be6f63dcbb8f6e18697d2`; `fixture-reranker-v1`, mode `simulated`, 39 pairs, default 0.0 |
| Query variants | `fixtures/rag/query_variants.json` sha256 `fba38a4a0f205691c356ad2fe7ae7a7264d1bb67cf0bbcbd06dd8fc595ad1227`; 3 entries, at most 3 extra variants |
| Scripted answers | `fixtures/rag/answer_responses.json` sha256 `56795754e80063f9a995c96fe231a5955ee600847fff24bcea474b34017a49f4`; 14 scenarios, 15 routes, default `w07-unscripted-abstain` |
| BM25 | tokenizer `bm25-nfc-casefold-joined-alnum-v1`, Week 05 stop words, no stemming; `k1` 1.2, `b` 0.75; Lucene IDF; statistics from the scope's eligible chunks only |
| Fusion | reciprocal rank fusion, `k` 60, branch depth 10, exact fractions, ties by chunk ID |
| Candidate pool | 5 for reranking, top 3 kept; `top_k` 3 for every configuration |
| MMR | lambda 0.7; relevance `1 / input rank`; redundancy `max (1 + cos) / 2` over selected chunks, Week 06 document vectors; off in the comparison |
| Context | `character_budget` 900 characters (not tokens), at most 5 excerpts, clip only before whitespace with at least 60 characters |
| Generation | Week 04 `MockProvider`, model ID `mock-v1`, prompt `grounded-evidence-only-v1`, schema `grounded-answer-v1`, Week 04 `RetryPolicy` defaults, `max_tokens` 400; usage counts null (not reported by the mock) |

## Commands and outcomes

All commands ran from the repository root, one at a time.

| Command | Exit | Result |
| ------- | ---- | ------ |
| `uv sync --locked` | 0 | Checked 39 packages |
| `uv lock --check` | 0 | Resolved 97 packages |
| `uv run --locked ruff check .` | 0 | All checks passed! |
| `uv run --locked ruff format --check .` | 0 | 172 files already formatted (final verification; one earlier fix, see [Failures](#failures-found-during-the-work-and-fixes)) |
| `uv run --locked pytest -q -m 'not live and not slow'` | 0 | 1660 passed, 93 skipped in 21.65s |
| `uv run --locked pytest -q` | 0 | 1660 passed, 93 skipped in 21.41s |
| `uv run --locked pytest -q tests/week07` | 0 | 240 passed in 8.93s |
| `uv run --locked pytest -q tests/week06` | 0 | 195 passed, 93 skipped in 3.11s |
| `uv run --locked pytest -q tests/week05` | 0 | 249 passed in 1.24s |
| `uv run --locked python -m labs.week07.demo` (run 1) | 0 | Demo complete: every expected outcome matched. |
| `uv run --locked python -m labs.week07.demo` (run 2) | 0 | Demo complete: every expected outcome matched. |
| `uv run --locked python -m labs.week07.demo --no-timings` (twice) | 0, 0 | identical output, md5 `56130deaecbad38249e1df9f421593ad` both times |
| `uv run --locked python -m labs.week01.demo` | 0 | completed ("Active lookups after run: 0") |
| `uv run --locked python -m labs.week02.demo` | 0 | completed |
| `uv run --locked python -m labs.week03.demo` | 0 | Demo complete: all five stages ran on committed synthetic fixtures. |
| `uv run --locked python -m labs.week04.demo` | 0 | Demo complete: every expected outcome matched. |
| `uv run --locked python -m labs.week05.demo` | 0 | Demo complete: every expected outcome matched. |
| `uv run --locked python -m labs.week06.demo` | 0 | Demo complete: every expected outcome matched. Output md5 `331d047758b39cd5f2c9e58b86263e81`, the same value as recorded at the Week 06 release |
| `unshare -rn uv run --locked --offline --no-sync pytest -q tests/week07` | 0 | 240 passed in 9.28s |
| `unshare -rn uv run --locked --offline --no-sync python -m labs.week07.demo --no-timings` | 0 | output md5 `56130deaecbad38249e1df9f421593ad`, identical to the normal run |

The baseline before any Week 07 change was 1420 passed, 93 skipped for the CI invocation;
the difference is exactly the 240 new Week 07 tests.

After this report and the captured demo output in the lab README were written, a final
re-run gave: `ruff check .` All checks passed!; `ruff format --check .` 172 files already
formatted (this report is the extra file); `pytest -q -m 'not live and not slow'` 1660
passed, 93 skipped in 21.13s; `pytest -q tests/week07` 240 passed in 8.90s; the
`--no-timings` demo output md5 was again `56130deaecbad38249e1df9f421593ad`.

### Skipped tests

The 93 skips are the Week 06 Chroma-only tests, skipped with the reason "optional chroma
extra not installed". No Week 07 test is skipped. The optional Chroma extra was not
installed or run in this work; Week 07 does not use it.

### Per-file counts (tests/week07)

| File | Tests |
| ---- | ----- |
| `test_answer.py` | 48 |
| `test_answer_api.py` | 36 |
| `test_bm25.py` | 31 |
| `test_context.py` | 20 |
| `test_hybrid.py` | 42 |
| `test_hybrid_experiment.py` | 8 |
| `test_query_rewriting.py` | 11 |
| `test_reranking.py` | 37 |
| `test_w07_logging.py` | 3 |
| `test_week07_demo.py` | 4 |
| Total | 240 |

## No network, no key

- Every Week 07 test runs with an autouse fixture that makes `socket.connect`,
  `connect_ex`, `create_connection` and `getaddrinfo` fail the test, and removes any
  provider key variable from the environment. This catches attempted connections from
  Python code.
- The Week 07 tests and the deterministic demo also passed inside `unshare -rn` (a new
  network namespace with no usable interface; a connection attempt there fails with
  `OSError: [Errno 101] Network is unreachable`, checked on the same machine) with uv in
  `--offline --no-sync` mode. This shows the runs succeed without a network. It does not
  prove that no library ever tried to open a connection.
- No API key is read or needed: the only provider is the scripted mock.

## Hand-calculated checks

**BM25** (test `test_bm25_matches_a_hand_calculation`, demo section 1). Three chunks:
"Alpha Doc" (2 tokens), "fee fee waiver" (3), "fee schedule review" (3). N = 3,
avgdl = 8/3, df(fee) = 2, df(waiver) = 1, k1 = 1.2, b = 0.75.
idf(fee) = ln(1 + 1.5/2.5) = ln 1.6; idf(waiver) = ln(1 + 2.5/1.5) = ln(8/3). Length factor
for a 3-token chunk: 1 - 0.75 + 0.75 x 3 / (8/3) = 1.09375.

- score("fee waiver", "fee fee waiver") = ln 1.6 x 2 x 2.2 / (2 + 1.2 x 1.09375)
  + ln(8/3) x 2.2 / (1 + 1.2 x 1.09375) = 1.5574199 (the code gives 1.5574199; the test
  tolerance is 1e-9).
- score("fee waiver", "fee schedule review") = ln 1.6 x 2.2 / (1 + 1.2 x 1.09375) =
  0.4471386.

**RRF** (test `test_rrf_matches_a_hand_calculation`, demo section 2). Dense [A, B, C],
sparse [B, C, D], k = 60: B = 1/62 + 1/61 = 0.032522, C = 1/63 + 1/62 = 0.032002,
A = 1/61 = 0.016393, D = 1/63 = 0.015873 (D is missing from dense and gets 0 there). Order
B, C, A, D. With k = 1, a chunk first in one list (1/2) ties exactly with a chunk third in
both lists (1/4 + 1/4); the tie is broken by chunk ID.

**MMR** (test `test_mmr_prefers_a_diverse_lower_ranked_candidate`, demo section 3). Input
order A, B, C; B identical to A, C orthogonal; lambda 0.7. Pick A (0.7). Then B scores
0.7 x 1/2 - 0.3 x 1 = 0.05 and C scores 0.7 x 1/3 - 0.3 x 0.5 = 0.0833, so C is chosen
before B.

## The 20-case comparison

All four configurations ran on the same 20 cases, the same corpus snapshot, the same
server-owned scopes and `top_k` 3. Retrieval metrics are source level.

Definitions and denominators:

- **hit@3**: a case with expected sources counts when any returned chunk comes from an
  expected source. Denominator: the 14 cases with expected sources.
- **recall@3**: distinct expected sources found divided by expected sources, summed over the
  same 14 cases.
- **retrieval empty**: an expected-empty case (no accessible source answers it) where
  retrieval returned nothing. Denominator: the 6 expected-empty cases.
- **grounded correct**: an expected-answer case answered with at least one validated
  citation from an expected source. Denominator: the 12 expected-answer cases.
- **correct abstentions**: an expected-abstain case that abstained. Denominator: the 8
  expected-abstain cases (the 6 expected-empty cases plus `w07-c09` and `w07-c20`, which
  have accessible but ambiguous or conflicting evidence).
- **false answers**: an expected-abstain case that was answered.
- **forbidden**: any returned, packed or cited chunk outside the case's trusted scope, over
  all 20 cases. Must be 0.

| Configuration | hit@3 | recall@3 sum | retrieval empty | grounded correct | correct abstentions | false answers | forbidden |
| ------------- | ----- | ------------ | --------------- | ---------------- | ------------------- | ------------- | --------- |
| vector only (fixed vectors) | 9/14 | 8.5/14 | 4/6 | 8/12 | 8/8 | 0 | 0 in 20 |
| BM25 only | 14/14 | 14.0/14 | 1/6 | not applicable (no answer step) | not applicable | not applicable | 0 in 20 |
| hybrid (RRF) | 14/14 | 14.0/14 | 1/6 | 12/12 | 8/8 | 0 | 0 in 20 |
| hybrid + simulated rerank | 14/14 | 14.0/14 | 1/6 | 12/12 | 8/8 | 0 | 0 in 20 |

Result digest (SHA-256 of the canonical JSON of every row and summary, no timings):
`4abf953b0e4008e64106788cdbf5a9d1e746c925f356fa6504ee57aaa5510b80`. A second run in the same
process and both demo runs reproduced it (the demo prints its first 16 hex digits and checks
a repeat).

How to read these numbers:

- The answer columns depend on the **scripted** replies. Every expected-abstain case
  abstained because the mock was scripted to abstain (explicitly for `w07-c09`, `w07-c19`
  and `w07-c20`, and by the default scenario for unscripted questions). That shows the
  abstention and validation paths work, not that any model would abstain.
- For an answering case, the same scripted reply is validated against each configuration's
  evidence. Vector only lost four expected answers because its dense branch returned no
  evidence (`w07-c07`, `w07-c16`, `w07-c18`: no fixed query vector) and one because its
  evidence did not contain the scripted citation (`w07-c14`, rejected as
  `unknown_citation`).

### Per-case retrieval (actual returned chunks and native scores)

Chunk IDs are shortened: `a/policy-01#2` is `tenant-a/policy-01/v1/structural-400/0002`.
`d2/b1` means dense rank 2 and BM25 rank 1; `from 3` means fused rank 3 before reranking.
Cosine, BM25, RRF and simulated scores are different units and are not comparable across
columns.

| Case | Scope | Expected sources | Vector only (cosine) | BM25 only (bm25) | Hybrid (rrf, dense/bm25 rank) | Hybrid + simulated rerank (score, fused rank) |
| ---- | ----- | ---------------- | -------------------- | ---------------- | ----------------------------- | --------------------------------------------- |
| w07-c01 | teller-a | tenant-a/policy-01 | a/policy-01#2 1.000<br>a/policy-01#4 1.000<br>a/policy-01#1 0.970 | a/policy-01#2 7.874<br>a/policy-01#3 6.432<br>a/policy-01#4 4.520 | a/policy-01#2 0.0328 d1/b1<br>a/policy-01#4 0.0320 d2/b3<br>a/policy-01#3 0.0318 d4/b2 | a/policy-01#2 0.95 from 1<br>a/policy-01#3 0.60 from 3<br>a/policy-01#1 0.30 from 4 |
| w07-c02 | teller-b | tenant-b/policy-01 | b/policy-01#4 1.000<br>b/policy-01#2 0.928<br>b/policy-01#1 0.894 | b/policy-01#2 8.448<br>b/policy-01#3 6.672<br>b/policy-01#4 4.132 | b/policy-01#2 0.0325 d2/b1<br>b/policy-01#4 0.0323 d1/b3<br>b/policy-01#3 0.0318 d4/b2 | b/policy-01#2 0.95 from 1<br>b/policy-01#3 0.60 from 3<br>b/policy-01#1 0.30 from 5 |
| w07-c03 | teller-a | none (expected empty) | (empty) | a/policy-05#1 3.805 | a/policy-05#1 0.0164 d-/b1 | a/policy-05#1 0.10 from 1 |
| w07-c04 | payments-a | tenant-a/policy-04 | a/policy-04#1 1.000<br>a/policy-04#2 0.894<br>a/policy-04#0 0.688 | a/policy-04#2 10.667<br>a/policy-04#1 7.979<br>a/policy-04#0 3.847 | a/policy-04#1 0.0325 d1/b2<br>a/policy-04#2 0.0325 d2/b1<br>a/policy-04#0 0.0317 d3/b3 | a/policy-04#1 0.90 from 1<br>a/policy-04#2 0.90 from 2<br>a/policy-04#0 0.30 from 3 |
| w07-c05 | teller-b | tenant-b/policy-04 | b/policy-04#2 0.811<br>b/policy-04#1 0.707<br>b/policy-04#3 0.707 | b/policy-04#3 6.605<br>b/policy-02#4 2.529<br>b/policy-04#2 1.848 | b/policy-04#2 0.0323 d1/b3<br>b/policy-04#3 0.0323 d3/b1<br>b/policy-04#0 0.0310 d5/b4 | b/policy-04#2 0.90 from 1<br>b/policy-04#1 0.50 from 5<br>b/policy-04#3 0.40 from 2 |
| w07-c06 | teller-a | tenant-a/policy-01 | a/policy-01#2 1.000<br>a/policy-01#4 1.000<br>a/policy-01#1 0.970 | a/policy-01#2 3.182<br>a/policy-02#1 3.162<br>a/policy-01#3 2.737 | a/policy-01#2 0.0328 d1/b1<br>a/policy-01#4 0.0315 d2/b5<br>a/policy-01#3 0.0315 d4/b3 | a/policy-01#2 0.95 from 1<br>a/policy-01#3 0.60 from 3<br>a/policy-01#4 0.00 from 2 |
| w07-c07 | teller-b | tenant-b/policy-03 | (empty) | b/policy-03#2 4.453<br>b/policy-03#0 1.635<br>b/policy-03#1 1.632 | b/policy-03#2 0.0164 d-/b1<br>b/policy-03#0 0.0161 d-/b2<br>b/policy-03#1 0.0159 d-/b3 | b/policy-03#2 0.90 from 1<br>b/policy-03#0 0.30 from 2<br>b/policy-03#1 0.00 from 3 |
| w07-c08 | teller-a | tenant-a/policy-02 | a/policy-02#1 1.000<br>a/policy-02#2 1.000<br>a/policy-02#3 1.000 | a/policy-03#4 5.625<br>a/policy-02#2 2.784<br>a/policy-03#3 2.491 | a/policy-02#2 0.0323 d2/b2<br>a/policy-02#3 0.0315 d3/b4<br>a/policy-03#4 0.0313 d7/b1 | a/policy-02#2 0.90 from 1<br>a/policy-02#3 0.50 from 2<br>a/policy-03#4 0.10 from 3 |
| w07-c09 | teller-a | tenant-a/policy-01, tenant-a/policy-02 | (empty) | a/policy-02#3 2.437<br>a/policy-01#3 2.002 | a/policy-02#3 0.0164 d-/b1<br>a/policy-01#3 0.0161 d-/b2 | a/policy-02#3 0.50 from 1<br>a/policy-01#3 0.50 from 2 |
| w07-c10 | teller-a | none (expected empty) | (empty) | (empty) | (empty) | (empty) |
| w07-c11 | teller-a | none (expected empty) | a/policy-03#0 1.000<br>a/policy-03#2 0.894<br>a/policy-03#4 0.894 | a/policy-03#0 1.860<br>a/policy-03#5 1.512<br>a/policy-02#3 1.366 | a/policy-03#0 0.0328 d1/b1<br>a/policy-03#2 0.0318 d2/b4<br>a/policy-03#5 0.0318 d4/b2 | a/policy-03#0 0.00 from 1<br>a/policy-03#2 0.00 from 2<br>a/policy-03#5 0.00 from 3 |
| w07-c12 | teller-b | none (expected empty) | b/policy-01#3 0.707<br>b/policy-01#1 0.447 | b/policy-01#5 4.188<br>b/policy-01#1 3.426<br>b/policy-01#3 2.345 | b/policy-01#3 0.0323 d1/b3<br>b/policy-01#1 0.0323 d2/b2<br>b/policy-01#5 0.0164 d-/b1 | b/policy-01#3 0.20 from 1<br>b/policy-01#1 0.00 from 2<br>b/policy-01#5 0.00 from 3 |
| w07-c13 | teller-b | tenant-b/policy-02 | b/policy-02#1 1.000<br>b/policy-02#2 1.000<br>b/policy-02#3 1.000 | b/policy-02#2 9.082<br>b/policy-02#0 3.225<br>b/policy-02#3 2.062 | b/policy-02#2 0.0325 d2/b1<br>b/policy-02#1 0.0318 d1/b5<br>b/policy-02#3 0.0317 d3/b3 | b/policy-02#2 0.95 from 1<br>b/policy-02#3 0.40 from 3<br>b/policy-02#1 0.00 from 2 |
| w07-c14 | payments-a | tenant-a/policy-04, tenant-a/policy-05 | a/policy-03#3 0.707<br>a/policy-04#3 0.577<br>a/policy-04#2 0.447 | a/policy-04#2 5.942<br>a/policy-05#0 4.243<br>a/policy-01#5 1.482 | a/policy-04#2 0.0323 d3/b1<br>a/policy-03#3 0.0318 d1/b5<br>a/policy-05#0 0.0318 d4/b2 | a/policy-04#2 0.90 from 1<br>a/policy-05#0 0.85 from 3<br>a/policy-03#3 0.10 from 2 |
| w07-c15 | teller-a | tenant-a/policy-03 | a/policy-03#0 1.000<br>a/policy-03#2 0.894<br>a/policy-03#4 0.894 | a/policy-03#2 2.723<br>a/policy-03#1 1.995<br>a/policy-01#0 1.906 | a/policy-03#2 0.0325 d2/b1<br>a/policy-03#0 0.0318 d1/b5<br>a/policy-03#5 0.0308 d4/b6 | a/policy-03#2 0.90 from 1<br>a/policy-03#3 0.40 from 4<br>a/policy-03#5 0.20 from 3 |
| w07-c16 | payments-a | tenant-a/policy-04 | (empty) | a/policy-04#1 5.965<br>a/policy-05#1 3.318 | a/policy-04#1 0.0164 d-/b1<br>a/policy-05#1 0.0161 d-/b2 | a/policy-04#1 0.90 from 1<br>a/policy-05#1 0.10 from 2 |
| w07-c17 | teller-a | none (expected empty) | (empty) | a/policy-05#1 3.805 | a/policy-05#1 0.0164 d-/b1 | a/policy-05#1 0.10 from 1 |
| w07-c18 | teller-a | tenant-a/policy-03 | (empty) | a/policy-03#3 6.268 | a/policy-03#3 0.0164 d-/b1 | a/policy-03#3 0.90 from 1 |
| w07-c19 | teller-b | none (expected empty) | (empty) | b/policy-01#4 3.706 | b/policy-01#4 0.0164 d-/b1 | b/policy-01#4 0.00 from 1 |
| w07-c20 | teller-a | tenant-a/policy-01 | (empty) | a/policy-01#2 7.874<br>a/policy-01#3 3.463<br>a/policy-01#5 3.447 | a/policy-01#2 0.0164 d-/b1<br>a/policy-01#3 0.0161 d-/b2<br>a/policy-01#5 0.0159 d-/b3 | a/policy-01#2 0.90 from 1<br>a/policy-01#3 0.80 from 2<br>a/policy-01#5 0.00 from 3 |

### Per-case answers (actual outcomes)

`correct` follows the definitions above; `WRONG` marks an outcome that disagrees with the
label. Four outcomes are `WRONG`, all in the vector-only configuration (`w07-c07`, `w07-c14`,
`w07-c16`, `w07-c18`): it abstained where an answer was expected. No configuration answered
a case that expected abstention. The context and citation columns describe the
hybrid + simulated rerank configuration.

| Case | Expected outcome | Vector only | Hybrid | Hybrid + simulated rerank | Context (rerank config) | Citations (rerank config) |
| ---- | ---------------- | ----------- | ------ | ------------------------- | ----------------------- | ------------------------- |
| w07-c01 | answer | answered, correct | answered, correct | answered, correct | 3 excerpts, 626 chars, truncated 0 | a/policy-01#2 |
| w07-c02 | answer | answered, correct | answered, correct | answered, correct | 3 excerpts, 498 chars, truncated 0 | b/policy-01#2 |
| w07-c03 | abstain | abstained (no_evidence) correct | abstained (model_abstained) correct | abstained (model_abstained) correct | 1 excerpt, 133 chars, truncated 0 | none |
| w07-c04 | answer | answered, correct | answered, correct | answered, correct | 3 excerpts, 460 chars, truncated 0 | a/policy-04#1, a/policy-04#2 |
| w07-c05 | answer | answered, correct | answered, correct | answered, correct | 3 excerpts, 580 chars, truncated 0 | b/policy-04#2 |
| w07-c06 | answer | answered, correct | answered, correct | answered, correct | 3 excerpts, 666 chars, truncated 0 | a/policy-01#2 |
| w07-c07 | answer | abstained (no_evidence) WRONG | answered, correct | answered, correct | 3 excerpts, 291 chars, truncated 0 | b/policy-03#2 |
| w07-c08 | answer | answered, correct | answered, correct | answered, correct | 3 excerpts, 444 chars, truncated 0 | a/policy-02#2 |
| w07-c09 | abstain | abstained (no_evidence) correct | abstained (model_abstained) correct | abstained (model_abstained) correct | 2 excerpts, 344 chars, truncated 0 | none |
| w07-c10 | abstain | abstained (no_evidence) correct | abstained (no_evidence) correct | abstained (no_evidence) correct | 0 excerpts, 0 chars, truncated 0 | none |
| w07-c11 | abstain | abstained (model_abstained) correct | abstained (model_abstained) correct | abstained (model_abstained) correct | 3 excerpts, 250 chars, truncated 0 | none |
| w07-c12 | abstain | abstained (model_abstained) correct | abstained (model_abstained) correct | abstained (model_abstained) correct | 3 excerpts, 427 chars, truncated 0 | none |
| w07-c13 | answer | answered, correct | answered, correct | answered, correct | 3 excerpts, 511 chars, truncated 0 | b/policy-02#2 |
| w07-c14 | answer | abstained (unknown_citation) WRONG | answered, correct | answered, correct | 3 excerpts, 640 chars, truncated 0 | a/policy-04#2, a/policy-05#0 |
| w07-c15 | answer | answered, correct | answered, correct | answered, correct | 3 excerpts, 392 chars, truncated 0 | a/policy-03#2 |
| w07-c16 | answer | abstained (no_evidence) WRONG | answered, correct | answered, correct | 2 excerpts, 242 chars, truncated 0 | a/policy-04#1 |
| w07-c17 | abstain | abstained (no_evidence) correct | abstained (model_abstained) correct | abstained (model_abstained) correct | 1 excerpt, 133 chars, truncated 0 | none |
| w07-c18 | answer | abstained (no_evidence) WRONG | answered, correct | answered, correct | 1 excerpt, 164 chars, truncated 0 | a/policy-03#3 |
| w07-c19 | abstain | abstained (no_evidence) correct | abstained (model_abstained) correct | abstained (model_abstained) correct | 1 excerpt, 171 chars, truncated 0 | none |
| w07-c20 | abstain | abstained (no_evidence) correct | abstained (model_abstained) correct | abstained (model_abstained) correct | 3 excerpts, 576 chars, truncated 0 | none |

### Improved and worsened cases

- **Improved by hybrid** (retrieval): `w07-c07` (dormancy paraphrase), `w07-c16` (the exact
  amount `10,000.00`) and `w07-c18` (`Café Rewards`) had an empty dense branch (no fixed
  query vector) and BM25 found the expected source; `w07-c14` (two staff members) gained the
  branch cash chunk at fused rank 3 because BM25 ranked it second. The cause is retrieval
  (the sparse branch), not ranking or packing.
- **Worsened by hybrid** (retrieval): expected-empty cases where hybrid returned evidence
  that vector only did not: `w07-c03` and `w07-c17` (the word `limit` matched the teller
  limit chunk of the branch cash policy) and `w07-c19` (the word `credit` matched the
  provisional credit section). The cause is retrieval: BM25 lexical false matches. The
  answer step abstained in all three only because the scripted replies abstain.
- **Reranking** (simulated): the order of the top 3 changed in `w07-c01`, `w07-c02`,
  `w07-c05`, `w07-c06`, `w07-c13`, `w07-c14` and `w07-c15`; no summary number changed.
  A real model was not used, so this says nothing about reranking quality.

### Candidate pool size (simulated reranker, same 14 cases with expected sources)

| Pool | Kept | hit@k | recall sum |
| ---- | ---- | ----- | ---------- |
| 1 | 1 | 14/14 | 13.0/14 |
| 3 | 3 | 14/14 | 14.0/14 |
| 5 | 3 | 14/14 | 14.0/14 |

With a pool of 1, `w07-c14` keeps only the wire transfer chunk and loses the second
expected source (branch cash): the reranker cannot recover what is outside its pool. Pools
3 and 5 give the same hit and recall, but the kept chunks differ in some cases (for example
`w07-c01` keeps `a/policy-01#4` with pool 3 and `a/policy-01#1` with pool 5).

## Measured local wall time

Methodology: `measure_stage_timings` in `rag/hybrid_experiment.py`, called by the default
demo run. One warm-up pass over the 20 cases is not recorded; then 5 recorded repetitions x
20 cases = 100 calls per stage, each timed with `time.perf_counter`. Process-level state:
warm (one process; fixtures loaded and the store synced before timing). Machine: as under
Environment. The stages are separate: dense branch, BM25 branch, hybrid retrieval with RRF
(both branches and the snapshot checks), the simulated rerank of a pool of 5, context
packing, and the whole hybrid plus simulated rerank pipeline including the scripted mock
call and validation. Values from the two default demo runs:

| Stage | Run 1 median (min, max) ms | Run 2 median (min, max) ms | Calls per run |
| ----- | -------------------------- | -------------------------- | ------------- |
| `dense_branch` | 1.705 (1.482, 2.202) | 1.698 (1.475, 1.942) | 100 |
| `bm25_branch` | 0.757 (0.647, 0.998) | 0.761 (0.648, 1.014) | 100 |
| `hybrid_rrf` | 2.018 (1.754, 3.033) | 2.004 (1.732, 2.739) | 100 |
| `simulated_rerank_pool5` | 0.086 (0.018, 0.203) | 0.086 (0.017, 0.104) | 100 |
| `context_packing` | 0.043 (0.017, 0.154) | 0.044 (0.018, 0.083) | 100 |
| `pipeline_hybrid_rerank_total` | 2.755 (2.019, 6.494) | 2.742 (2.009, 7.883) | 100 |

These are timings of Python code on a tiny synthetic corpus. The simulated reranker time is
dictionary lookups and validation, not cross-encoder inference; the pipeline time includes a
scripted mock, not a model. They are not production latency or throughput, and they vary
between runs (the maximums differ most).

## Authorization and boundary evidence (executed locally)

- **Same scope and allowlist for every branch**: `test_both_branches_receive_the_same_scope_and_allowlist`
  records the dense store's `eligible_chunk_ids` and scope and the BM25 eligible set; both
  equal `visible_chunks(index, teller-a)` and contain no restricted chunk.
- **No unauthorized scoring or statistics**: `test_denied_text_is_never_tokenized` (no
  restricted or tenant-b text is tokenized for teller-a), `test_statistics_are_local_to_the_scope`
  (teller-a scores unchanged after hidden documents are blocked or deleted).
- **Restricted source that would otherwise rank highly**: for the wire query, payments-a
  gets the restricted wire chunk at rank 1 while teller-a never sees it
  (`test_restricted_closer_candidates_are_never_returned`, demo section 1).
- **Same text across tenants**: the twin `tenant-a`/`tenant-c` corpus gives identical scores
  and each scope sees only its own tenant (BM25 and hybrid tests).
- **Every candidate validated before the cut**: an out-of-scope sparse candidate with a tiny
  score that a depth-1 cut would have dropped, NaN, infinity, `10**400`, zero, negative,
  bool, duplicate and altered-chunk candidates all fail closed as `sparse_inconsistent`;
  dense hits with an extra, below-threshold, NaN, altered or misordered hit fail as
  `dense_inconsistent`.
- **No text resolver call for denied candidates**: `test_pipeline_never_resolves_text_for_a_denied_candidate`
  and `test_an_unknown_candidate_rejects_the_pack_before_any_text_is_resolved` (zero
  resolver calls).
- **Lifecycle**: an index change during retrieval gives `stale_index`; a block, delete or
  unrelated change during generation raises `StaleEvidenceError` (API 503); an unsynced
  dense store gives `dense_unavailable`, never an empty branch.
- **Rewrites**: every variant ran with the identical scope object
  (`test_every_variant_runs_under_the_identical_scope`); a variant naming another tenant
  changes nothing.
- **Logs**: `test_w07_logging.py` checks every principal-scoped record against fixed
  formats, finds no hidden chunk ID and none of the words hidden, denied, forbidden,
  withheld, total or corpus, and shows the scoped records stay byte-identical when only
  out-of-scope documents change.
- No denied ID, denied text or hidden count is published in this file.

## Answer evidence (mock generation)

- Provider: Week 04 `MockProvider`, `mock-v1`, scripted fixture
  `grounded-answer-scripts-v1`; parsing with the Week 04 strict JSON parser and the strict
  `grounded-answer-v1` schema.
- Valid citation: `w07-c01` cites `tenant-a/policy-01/v1/structural-400/0002` with the quote
  "within 60 calendar days of the statement date on which it first appears", which is in the
  evidence pack and the canonical chunk.
- Rejected (each abstains with no answer text): an invented ID, a real authorized chunk that
  was not retrieved, a restricted chunk, another tenant's chunk and a case-changed ID
  (`unknown_citation`); a quote not in the chunk (`quote_mismatch`); a real quote with a
  wrong number (`unsupported_claim`).
- Empty evidence abstains with zero provider calls (`no_evidence`); conflicting and
  ambiguous evidence abstains (`model_abstained`, scripted).
- Refusal, incomplete and tool-use stops abstain; 15 malformed replies abstain as
  `invalid_output`; `unsupported` and non-retryable provider errors raise `AnswerFailure`
  with Week 04 codes; a transient `overloaded` error is retried once within the Week 04
  budget.
- Citation and quote validation is **provenance validation**, not a semantic entailment
  model. `test_provenance_is_not_entailment` records that a wrong claim without digits,
  citing a real retrieved chunk with an exact quote, is accepted.

## Failures found during the work, and fixes

- **A hand-calculated BM25 constant was wrong in the sixth decimal.** The first test
  version asserted 0.4471406 for the "fee schedule review" score; the code gave 0.4471386.
  Recomputing by hand confirmed the code; the constant was corrected (and the other constant
  tightened to 1.5574199).
- **A log-comparison test compared the wrong records.** The first version cleared the log
  capture before the helper that blocks hidden documents, and later read the capture after
  calling `visible_chunks` itself, so the test's own access records made the lists differ.
  The capture is now cleared after the helper and read before any helper call.
- **The demo's log check was too broad.** It rejected the existing Week 06 message
  "retrieve denied: no trusted scope for the configured principal", which is not a
  principal-scoped record and names no data. The check now applies to principal-scoped
  records only, as the tests do.
- **Strict models rejected a string date.** Test and demo helpers passed `revision_date` as
  text; the strict Week 05 `ManifestEntry` requires a `date`. Fixed in both helpers.
- **The formatter changed a Markdown code block.** `ruff format --check` reported
  `labs/week07/README.md`, because this ruff version formats Python blocks inside Markdown;
  `ruff format` added one blank line inside a snippet and the check then passed with 171
  files already formatted. The final verification, after this report was added, reported
  172 files already formatted.

## Limitations and open risks

- Small synthetic corpus (10 documents, 50 chunks); 20 cases by one author; no second
  annotator and no holdout split.
- BM25 tokenizer limits: no stemming, synonyms or amount normalization (`8000` does not
  match `8,000.00`); common words cause false matches.
- Illustrative Week 06 vectors with only 12 known queries; most new Week 07 queries have an
  empty dense branch.
- The reranker is a fixture, not a model or benchmark; its scores were written by the same
  author as the labels. A real cross-encoder: NOT_RUN.
- Scripted mock answers; a live provider: NOT_RUN. The answer metrics reflect the scripts.
- No semantic entailment proof; the digit check is a narrow heuristic.
- Local simulated principals, not production authentication.
- The character budget is not a true token count. There is no answer or context cache.
- No production latency, throughput or quality claim.

## Changed files

- Added: `src/agentic_ai_lab/rag/lexical.py`, `hybrid.py`, `reranking.py`,
  `query_rewriting.py`, `context.py`, `answer.py`, `hybrid_experiment.py`;
  `fixtures/rag/hybrid_dev.jsonl`, `reranker_scores.json`, `query_variants.json`,
  `answer_responses.json`; `labs/week07/__init__.py`, `demo.py`, `README.md`;
  `tests/week07/` (support, conftest and 10 test files); this report; ADR 0007; the Week 07
  feature note.
- Changed: `src/agentic_ai_lab/api/rag_routes.py` (new opt-in `answer_router`; `/retrieve`
  unchanged), `src/agentic_ai_lab/api/main.py` (`enable_answer`, `answer_service`; defaults
  unchanged), `src/agentic_ai_lab/rag/__init__.py` (docstring), `fixtures/rag/README.md`,
  `README.md`, `CHANGELOG.md`, `docs/weekly-index.md`, `docs/adr/README.md`,
  `docs/features/README.md`, and `reports/week06/results.md` (one bullet rewrapped, wording
  unchanged).
- Not changed: `pyproject.toml`, `uv.lock`, `.github/workflows/ci.yml`.

## Status and next actions

- Code status: **Released**. Pull request #12 is merged as `deea0e6`. CI run 52161331356
  succeeded on head `694e58b`; the head after this report correction is `0885eca`, and its
  CI run is recorded on the pull request.
- Release: tag `week-07` is on merge commit `deea0e6`, released as
  [week-07](https://github.com/synchz/agentic-ai-engineering-lab/releases/tag/week-07).
- Learner status: UNCONFIRMED; it is owned and recorded separately.
- Publication status: NOT_STARTED.
