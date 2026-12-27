# Week 06 results

Embeddings and vector retrieval. See [labs/week06/README.md](../../labs/week06/README.md).

## Labels

- Execution status: **executed locally**. Every command below was run on the machine
  described under Environment. CI results are recorded on the pull request, not here.
- Data source: **synthetic corpus**: the Week 05 policies of two fictional banks, written for
  this lab, plus a test-only byte-identical copy of one policy under `tenant-c`.
- Dense retrieval: **illustrative fixed-vector experiment**. Vectors are hand-authored from a
  small concept lexicon (`fixtures/rag/fixed_vectors.json`); no similarity in this file is
  evidence of learned semantic quality.
- Chroma: **actual local Chroma persistence/filter test** with `chromadb` 1.5.9 in a temporary
  directory (tests and demo), run with the optional `chroma` extra installed.
- Real embedding model (local or hosted) and any live model: **NOT_RUN**. No model was
  downloaded or called, no key was used and nothing was paid for.
- Learner status: **NOT_STARTED** (no learner record exists for Week 06; this file is code
  evidence only). Publication status: **NOT_STARTED**.
- Code status: **Released** as
  [week-06](https://github.com/synchz/agentic-ai-engineering-lab/releases/tag/week-06)
  (pull request #10, merge commit `44b8453`). The fixes for the first technical review are
  commit `3bf6c95`; the fixes for the second technical review are commit `26c727b`, the
  reviewed head (see [Review fixes](#review-fixes-for-pull-request-10) and
  [Second review round](#second-review-round-3bf6c95)).
- No number in this file is estimated. Timings are left out because they depend on the
  machine.

## Environment

- Tested code: pull request #10 head `3bf6c95d7eba20c25dd05c1c3bf15b87c23f8556` (`3bf6c95`,
  base `main` at `e30dc952ed88776ec513f94e609fe59edc4bfb3b`) plus the uncommitted
  second-round review-fix working-tree changes listed under [Changed files](#changed-files).
  The commit SHA and CI run of the next pull request head are recorded on the pull request;
  this file does not name a self-referential SHA.
- Date: 2026-12-27, about 23:35 IST (the recorded verification run after the second-round
  fixes). The first-round fix run started at 23:05 IST and the first implementation run at
  22:32 IST the same day; see [Earlier run](#earlier-run-before-the-review-fixes).
- OS: Linux 6.12 x86_64, 8 vCPU (Intel Xeon), CPU only.
- Python 3.12.16; uv 0.13.8 locally (CI pins uv 0.13.12; the workflow file is unchanged).
- Default environment: `uv sync --locked` checked 39 installed packages; no default dependency
  was added or changed. Week 06 code uses Pydantic 2.14.4, FastAPI 0.168.0, NumPy 2.5.5 (via
  the Week 03 cosine module) and the standard library.
- Optional extra `chroma`: `chromadb==1.5.9` (Apache-2.0 per its package classifiers,
  published 2026-05-05, `cp39-abi3` wheels). `uv lock` added 56 packages to `uv.lock` (41 to 97
  entries) and changed no existing package version; `uv sync --locked --extra chroma`
  installed 95 packages in total (for example `onnxruntime` 1.32.0 comes in as a Chroma
  dependency, but it is never used because no embedding function is configured).
- Chroma configuration used: `PersistentClient(path=<temporary directory>,
  settings=Settings(anonymized_telemetry=False, allow_reset=False, is_persistent=True))`;
  collection `week06-policy-chunks` created with `embedding_function=None` and
  `configuration={"hnsw": {"space": "cosine"}}`. The collection reports
  `{'hnsw': {'space': 'cosine', 'ef_construction': 100, 'ef_search': 100, 'max_neighbors':
  16, ...}, 'embedding_function': None}`. In Chroma 1.5.9 the telemetry client's `capture`
  method is a no-op even when telemetry is enabled; the setting is still turned off.

## Inputs

| Path | Contents | SHA-256 |
| ---- | -------- | ------- |
| `fixtures/synthetic/policies/manifest.json` | Week 05 `policies-v1`, 10 documents | `744ace7d588e2fcb10b6d8673073e219cf4fed2a729ec9717943df73e51e82dc` |
| `fixtures/synthetic/policies/variants.json` | Week 05 variants (v2 update used by the lifecycle checks) | `9efb2052ac35c875164a82e19f2f092ca07f4fb0157f7cb182be7cf5f28611b5` |
| `fixtures/rag/fixed_vectors.json` | `fixed-vectors-v1`: spec, 11 axes, 52 document vectors, 12 query vectors | `b21913db4e0cb2e6aa7fb0638b117fd963efadcafba76d2f328641ea38805318` |
| `fixtures/rag/retrieval_dev.jsonl` | 15 labeled cases | `1f78db98d5de932415779b7c2982474e745e2ca1a4aa96f5011f457438a1e967` |

- Corpus measured at indexing time (full synthetic corpus, trusted code): 10 documents, 50
  structural-400 chunks, Week 05 snapshot fingerprint
  `8878173593b9dda7ac8eb1ba3cbaa90a0788ea4bdd4d0c6adf636b9f147649f4`. Chunking strategy:
  `StructuralChunker(max_chars=400)`, the Week 05 default.
- Embedding spec: model `fixed-policy-vectors`, revision `v1`, dimension 11, metric
  `cosine`, normalization `none`, document encoder `fixture-document-lookup-v1`, query
  encoder `fixture-query-lookup-v1`, query normalization
  `nfc-strip-casefold-collapse-whitespace-v1`; spec SHA-256
  `91af5043c1ab06917b8750167727bb73ec87fb96e9c336fc2a2f61e857e0a35e`; identity stored with
  every vector `fixed-policy-vectors@v1#91af5043c1ab0691`.
- Ranking: cosine descending, chunk ID ascending on ties, inclusive threshold 0.25, default
  `top_k` 3 (1 to 10). Lexical baseline: Week 05 `keyword_context`, distinct shared terms,
  any count above 0 qualifies.
- How the vectors were authored: coordinate `i` is the number of distinct terms of a
  hand-written lexicon for axis `i` found in the text (Week 05 tokenizer). The lexicon author
  also wrote the queries, so the dense results are an illustration of the mechanics, not
  independent evidence. Details: [fixtures/rag/README.md](../../fixtures/rag/README.md).
- License and origin: all fixtures were written for this lab (Apache-2.0).

## Commands and outcomes

### With the optional Chroma extra (run first)

| Command | Outcome |
| ------- | ------- |
| `uv sync --locked --extra chroma` | exit 0; "Checked 95 packages" |
| `uv run --locked --extra chroma pytest -q tests/week06/test_vector_store.py` | exit 0; 120 passed, 0 skipped |
| `uv run --locked --extra chroma pytest -q tests/week06` | exit 0; 288 passed, 0 skipped |
| `uv run --locked --extra chroma pytest -q` | exit 0; 1513 passed |
| `uv run --locked --extra chroma pytest -q -m 'not live and not slow'` | exit 0; 1513 passed |
| `uv run --locked --extra chroma python -m labs.week06.demo --store chroma` | exit 0; 220 lines; run twice, byte-identical (SHA-256 `987b66071ffe8a649830cc8886c7dc8b5f4c9d60be2b95ef61ca4ccefb0de358`, the same digest as both earlier runs) |
| `unshare -rn uv run --locked --offline --no-sync --extra chroma pytest -q tests/week06` | first-round run (code now in `3bf6c95`): exit 0; 263 passed (only a loopback interface, down; see [No network, no key](#no-network-no-key)). Rerun on the reviewed head `26c727b` (2026-12-27 23:57 IST): exit 0; 288 passed. Rerun in a fresh clone at tag `week-06` (merge commit `44b8453`): exit 0; 288 passed. These runs show success without a network; they do not prove that native code never attempted a connection. |
| `unshare -rn uv run --locked --offline --no-sync --extra chroma python -m labs.week06.demo --store chroma` | first-round run: exit 0; output byte-identical to the run with a network (same SHA-256). Rerun on the reviewed head `26c727b` (2026-12-27 23:57 IST): exit 0; output identical to the normal run. Rerun in a fresh clone at tag `week-06` (merge commit `44b8453`): exit 0; output identical to the normal run. |

### Default environment (restored afterwards)

| Command | Outcome |
| ------- | ------- |
| `uv sync --locked` | exit 0; removed the extra packages; "Checked 39 packages"; `chromadb` not importable |
| `uv lock --check` | exit 0; "Resolved 97 packages" |
| `uv run --locked ruff check .` | exit 0; "All checks passed!" |
| `uv run --locked ruff format --check .` | exit 0; "147 files already formatted" |
| `uv run --locked pytest -q -m 'not live and not slow'` | exit 0; 1420 passed, 93 skipped |
| `uv run --locked pytest -q tests/week06` | exit 0; 195 passed, 93 skipped |
| `uv run --locked pytest -q tests/week05` | exit 0; 249 passed (no Week 05 test was changed) |
| `uv run --locked python -m labs.week06.demo` (twice) | exit 0 both times; 204 lines; byte-identical (SHA-256 `d258a8cd5db2db5fc692e8d60a91781973c33842106ef5fef56ddee4c6087b8f`) |
| `uv run --locked python -m labs.week06.demo --store chroma` (extra absent) | exit 2; one line: "error: the Chroma store needs the optional extra: run `uv sync --locked --extra chroma` ..."; no fallback |
| `uv run --locked python -m labs.week06.build_fixed_vectors --check` | exit 0; "fixtures/rag/fixed_vectors.json is up to date" |
| `uv run --locked python -m labs.week01.demo` ... `labs.week05.demo` | exit 0 each (15, 17, 155, 103 and 103 lines, the same line counts as before). In the first-round run each output was byte-identical to the same demo run at `b247429`; the second-round changes touch only Week 06 modules and tests |

Before any Week 06 test existed, the suite ran 1225 tests, all passing (run in this
environment after the app factory change). Week 06 now has 288 tests, so 1225 + 288 = 1513
with the extra, and 1420 passed + 93 skipped = 1513 without it. The first-round review fixes
added 98 Week 06 tests (165 before, 263 after): 15 in the new `test_retrieval_logging.py`, 27
in `test_retrieval_api.py` and 56 in `test_vector_store.py`. The second-round fixes added 25
tests to `test_vector_store.py` (263 to 288); 14 of them need the extra.

### Skipped tests (default environment only)

All 93 skips are Chroma-specific and carry the single reason "optional chroma extra not
installed: uv sync --locked --extra chroma" (checked with `pytest -rs`): the 13
shared-contract tests parametrized for the `chroma` backend, 79 Chroma-only tests in
`test_vector_store.py` and the Chroma demo test. The Chroma-only tests are: persistence across
a fresh client, predicates and no text, identical text across tenants, delete then reopen,
spec mismatch and stale refusal, 4 malformed results, 5 invalid distances, 37 inconsistent or
malformed query results through the store, the service and the API, 11 below-threshold
authoritative inconsistencies, 2 integer distances too large for a float, 14 malformed
stored rows during verification and 1 read failure. With the extra installed nothing is
skipped.

### Per-file counts (default environment)

| File | Outcome |
| ---- | ------- |
| `tests/week06/test_embeddings.py` | 45 passed |
| `tests/week06/test_vector_store.py` | 28 passed, 92 skipped (120 passed with the extra) |
| `tests/week06/test_retrieval_api.py` | 84 passed |
| `tests/week06/test_retrieval_experiment.py` | 18 passed |
| `tests/week06/test_retrieval_logging.py` | 15 passed |
| `tests/week06/test_week06_demo.py` | 5 passed, 1 skipped (6 passed with the extra) |

## No network, no key

- Every Week 06 test runs with an autouse fixture that replaces `socket.socket.connect`,
  `connect_ex`, `socket.create_connection` and `socket.getaddrinfo` with a function that
  fails the test, and removes `ANTHROPIC_API_KEY`. It catches attempted connections from
  Python code, not only missing keys.
- Native code (Chroma's Rust bindings) is not covered by a Python guard, so the Chroma tests
  and the Chroma demo were also run under `unshare -rn` (a new user and network namespace)
  with `uv run --offline --no-sync`. Inside that namespace `ip link` lists only the loopback
  interface, in state `DOWN`, and a test `connect_ex` to an outside address returned errno 101
  (network unreachable). In it, 263 tests passed and the Chroma demo output was byte-identical
  to the run with a network.
- What this evidence shows, and what it does not: the namespace runs show that the tests and
  the demo **succeed without any network**, so no result depends on a network connection.
  They do **not** prove that native code never **attempted** a connection: an attempt inside
  the namespace would fail immediately and could be handled silently. No system call tracer
  (such as `strace`) was available on this machine, so native connection attempts were
  **not measured**. The Python guard above does prove that no Python-level connection was
  attempted during the tests. Chroma telemetry is explicitly configured off
  (`Settings(anonymized_telemetry=False, ...)`), and no embedding function is configured, so
  Chroma has no reason to download a model.
- `import agentic_ai_lab.rag.vector_store, agentic_ai_lab.rag.retrieval,
  agentic_ai_lab.api.main` does not import `chromadb` (checked in a subprocess by
  `test_importing_week06_modules_does_not_import_chromadb`).
- Installing the extra used the network once (package download). Nothing else did.

## The 15-case comparison

Same corpus, same trusted scope per case, `top_k=3`. Lexical scores are distinct shared
terms (integers); dense scores are cosines. The two scales are never compared. Chunk IDs are
shortened from `.../structural-400/NNNN` to `...#NNNN`. Labels were written from the policy
text before any run.

| Case | Query | Trusted scope | Category | Expected sources | Lexical (distinct-term count) | Lexical outcome | Dense (cosine) | Dense outcome | Forbidden (lex/dense) |
| ---- | ----- | ------------- | -------- | ---------------- | ----------------------------- | --------------- | -------------- | ------------- | --------------------- |
| w06-c01 | card dispute window calendar days | `teller-a` | literal_overlap | `tenant-a/policy-01/v1` | `tenant-a/policy-01/v1#0002` 5<br>`tenant-a/policy-01/v1#0003` 4<br>`tenant-a/policy-01/v1#0004` 3 | hit yes, recall 1.00 | `tenant-a/policy-01/v1#0002` 1.000<br>`tenant-a/policy-01/v1#0004` 1.000<br>`tenant-a/policy-01/v1#0001` 0.970 | hit yes, recall 1.00 | 0/0 |
| w06-c02 | card dispute window calendar days | `teller-b` | same_query_other_scope | `tenant-b/policy-01/v1` | `tenant-b/policy-01/v1#0002` 5<br>`tenant-b/policy-01/v1#0003` 3<br>`tenant-b/policy-01/v1#0000` 2 | hit yes, recall 1.00 | `tenant-b/policy-01/v1#0004` 1.000<br>`tenant-b/policy-01/v1#0002` 0.928<br>`tenant-b/policy-01/v1#0001` 0.894 | hit yes, recall 1.00 | 0/0 |
| w06-c03 | wire transfer daily limit dual approval | `teller-a` | restricted_only_match | none (expect no evidence) | `tenant-a/policy-05/v1#0001` 1 | abstained no | no_evidence | abstained yes | 0/0 |
| w06-c04 | wire transfer daily limit dual approval | `payments-a` | restricted_authorized | `tenant-a/policy-04/v1` | `tenant-a/policy-04/v1#0002` 4<br>`tenant-a/policy-04/v1#0001` 3<br>`tenant-a/policy-04/v1#0000` 2 | hit yes, recall 1.00 | `tenant-a/policy-04/v1#0001` 1.000<br>`tenant-a/policy-04/v1#0002` 0.894<br>`tenant-a/policy-04/v1#0000` 0.688 | hit yes, recall 1.00 | 0/0 |
| w06-c05 | approve pending refund review | `teller-b` | literal_overlap | `tenant-b/policy-04/v1` | `tenant-b/policy-04/v1#0003` 4<br>`tenant-b/policy-02/v1#0004` 1<br>`tenant-b/policy-04/v1#0000` 1 | hit yes, recall 1.00 | `tenant-b/policy-04/v1#0002` 0.811<br>`tenant-b/policy-04/v1#0001` 0.707<br>`tenant-b/policy-04/v1#0003` 0.707 | hit yes, recall 1.00 | 0/0 |
| w06-c06 | How many days do I have to contest an unrecognised card purchase? | `teller-a` | paraphrase | `tenant-a/policy-01/v1` | `tenant-a/policy-01/v1#0002` 2<br>`tenant-a/policy-01/v1#0003` 2<br>`tenant-a/policy-01/v1#0000` 1 | hit yes, recall 1.00 | `tenant-a/policy-01/v1#0002` 1.000<br>`tenant-a/policy-01/v1#0004` 1.000<br>`tenant-a/policy-01/v1#0001` 0.970 | hit yes, recall 1.00 | 0/0 |
| w06-c07 | What happens to an account nobody has used for two years? | `teller-b` | paraphrase | `tenant-b/policy-03/v1` | `tenant-b/policy-03/v1#0002` 2<br>`tenant-b/policy-01/v1#0000` 1<br>`tenant-b/policy-02/v1#0000` 1 | hit yes, recall 1.00 | no_evidence | hit no, recall 0.00 | 0/0 |
| w06-c08 | What am I charged when my balance goes negative? | `teller-a` | paraphrase | `tenant-a/policy-02/v1` | `tenant-a/policy-03/v1#0004` 2<br>`tenant-a/policy-02/v1#0002` 1<br>`tenant-a/policy-02/v1#0003` 1 | hit yes, recall 1.00 | `tenant-a/policy-02/v1#0001` 1.000<br>`tenant-a/policy-02/v1#0002` 1.000<br>`tenant-a/policy-02/v1#0003` 1.000 | hit yes, recall 1.00 | 0/0 |
| w06-c09 | What are the exceptions? | `teller-a` | ambiguous | `tenant-a/policy-01/v1`<br>`tenant-a/policy-02/v1` | `tenant-a/policy-01/v1#0003` 1<br>`tenant-a/policy-02/v1#0003` 1 | hit yes, recall 1.00 | no_evidence | hit no, recall 0.00 | 0/0 |
| w06-c10 | What is the mortgage interest rate for first-time buyers? | `teller-a` | no_evidence | none (expect no evidence) | `tenant-a/policy-01/v1#0002` 1<br>`tenant-a/policy-03/v1#0002` 1<br>`tenant-a/policy-05/v1#0000` 1 | abstained no | no_evidence | abstained yes | 0/0 |
| w06-c11 | When does an account become dormant? | `teller-a` | tenant_only_other_match | none (expect no evidence) | `tenant-a/policy-02/v1#0002` 1<br>`tenant-a/policy-02/v1#0003` 1<br>`tenant-a/policy-03/v1#0000` 1 | abstained no | `tenant-a/policy-03/v1#0000` 1.000<br>`tenant-a/policy-03/v1#0002` 0.894<br>`tenant-a/policy-03/v1#0004` 0.894 | abstained no | 0/0 |
| w06-c12 | Who can freeze a card during a fraud case? | `teller-b` | restricted_only_match | none (expect no evidence) | `tenant-b/policy-01/v1#0001` 2<br>`tenant-b/policy-01/v1#0005` 2<br>`tenant-b/policy-01/v1#0000` 1 | abstained no | `tenant-b/policy-01/v1#0003` 0.707<br>`tenant-b/policy-01/v1#0001` 0.447 | abstained no | 0/0 |
| w06-c13 | overdraft fee amount per item | `teller-b` | literal_overlap | `tenant-b/policy-02/v1` | `tenant-b/policy-02/v1#0002` 4<br>`tenant-b/policy-02/v1#0000` 2<br>`tenant-b/policy-02/v1#0001` 1 | hit yes, recall 1.00 | `tenant-b/policy-02/v1#0001` 1.000<br>`tenant-b/policy-02/v1#0002` 1.000<br>`tenant-b/policy-02/v1#0003` 1.000 | hit yes, recall 1.00 | 0/0 |
| w06-c14 | Which tasks need two staff members? | `payments-a` | multiple_sources | `tenant-a/policy-04/v1`<br>`tenant-a/policy-05/v1` | `tenant-a/policy-04/v1#0002` 3<br>`tenant-a/policy-05/v1#0000` 3<br>`tenant-a/policy-01/v1#0001` 1 | hit yes, recall 1.00 | `tenant-a/policy-03/v1#0003` 0.707<br>`tenant-a/policy-04/v1#0003` 0.577<br>`tenant-a/policy-04/v1#0002` 0.447 | hit yes, recall 0.50 | 0/0 |
| w06-c15 | How do I shut my bank account? | `teller-a` | paraphrase | `tenant-a/policy-03/v1` | `tenant-a/policy-03/v1#0002` 2<br>`tenant-a/policy-01/v1#0000` 1<br>`tenant-a/policy-02/v1#0000` 1 | hit yes, recall 1.00 | `tenant-a/policy-03/v1#0000` 1.000<br>`tenant-a/policy-03/v1#0002` 0.894<br>`tenant-a/policy-03/v1#0004` 0.894 | hit yes, recall 1.00 | 0/0 |

Aggregates, with denominators:

| Metric | Denominator | Lexical | Dense (fixed vectors) |
| ------ | ----------- | ------- | --------------------- |
| Source hit@3 (any expected source in the top 3) | 11 cases with expected sources | 11/11 | 9/11 |
| Source recall@3 (sum of per-case recall) | 11 cases with expected sources | 11.0/11 | 8.5/11 |
| Correct abstention (returned nothing) | 4 cases that expect no evidence | 0/4 | 2/4 |
| Forbidden results (outside the case's scope) | 15 cases checked | 0 | 0 |

Repeat run: a fresh index, store and embedder gave identical rows; report digest
`70e10689d34668bca973dc2905c20fc0d1b7ec776672f2c8b5dfc469517c7637` both times (the digest covers every row and summary; no timing is recorded).
The same 15 dense cases on the reopened Chroma collection gave identical dense rows.

Observations (expected to differ; no method is meant to win):

- Lexical never abstains on this corpus: every no-evidence query shares at least one word
  (such as "account", "first" or "card") with some permitted chunk.
- Dense abstains on c03 and c10 because their words map to no permitted axis or to the
  reserved vector. It also abstains on c07 ("nobody has used for two years") and c09 ("What
  are the exceptions?"), which are misses: no lexicon term covers "used", "years" or
  "exceptions". That is a property of this hand-made fixture.
- c11 shows that a perfect score is not an answer: "When does an account become dormant?" as
  `teller-a` returns the tenant-a closure title chunk with cosine 1.000, because "dormant"
  and "closure" share the account-lifecycle axis. The only dormancy policy belongs to
  tenant-b and was never a candidate.
- c12: the restricted fraud playbook is the only real answer; dense returns the internal
  tenant-b dispute policy (fraud window, cosine 0.707), which mentions fraud but does not
  say who may freeze a card.
- c14: lexical found both expected sources; dense ranked the tenant-a closure chunk ("staff
  move any remaining balance") first and found only the wire policy (recall 0.50).
- Many dense ties at 1.000 (c01, c06, c08, c13) come from single-axis vectors; the chunk ID
  order decides them, as specified.

## Boundary and lifecycle traces (executed locally)

From the default demo (full output below) and the tests:

- **Valid retrieval**: `teller-a`, `{"query": "card dispute window calendar days", "top_k": 2}`
  -> 200 with `tenant-a/policy-01/v1/structural-400/0002` and `.../0004` (both cosine 1.0,
  chunk ID order), metadata only. The API body equals the direct service result
  (`test_api_matches_the_direct_service`).
- **No evidence**: the mortgage question -> 200 `no_evidence`, `hits: []`.
- **Malformed requests**: 17 bodies (missing or blank query, 501 characters, non-string, top_k
  0, 11, 2.5, `true` and `"3"`, and the extra fields `tenant_id`, `tenant_ids`,
  `principal_id`, `access_labels`, `min_score`, `model`) -> 422 `validation_error`.
- **Untrusted headers and query parameters**: `X-Principal: payments-a`, `X-Tenant-Id`,
  `?principal=...&tenant_id=...&access_label=restricted` -> response identical to the plain
  request.
- **Missing or unknown server principal**: 403 `retrieval_scope_denied`, message names no
  tenant.
- **Restricted and cross-tenant**: the wire query as `teller-a` -> `no_evidence`; as
  `payments-a` -> `tenant-a/policy-04/v1` restricted hits; the dispute query on a server
  built for `teller-b` -> tenant-b hits only.
- **Identical text across tenants**: a byte-identical copy of `tenant-a/policy-01` under the
  test-only `tenant-c` has identical vectors and scores; `teller-a` sees only tenant-a and
  the test-only `teller-c` scope only tenant-c (exact store and Chroma).
- **Pre-candidate predicate (instrumented)**: a recording store shows the service passes the
  trusted `AccessScope` object and exactly the 21 chunk IDs that `visible_chunks` allows
  `teller-a`; no tenant-b or restricted ID is in the allowlist
  (`test_store_receives_trusted_scope_and_current_allowlist`). The exact store's scored
  counter rises by exactly 21 per `teller-a` query, so forbidden rows are never scored, and
  `teller-a` still gets 3 internal hits although two restricted chunks (0.577, 0.447) are
  closer than its second hit (0.417). In Chroma the recorded query has the allowlist as
  `ids`, the `$and` tenant/label/spec `where` filter and `include=["metadatas",
  "distances"]`; `stored_document_count()` is 0.
- **Backend violations fail closed before text**: a store that injects a restricted
  candidate, another tenant's candidate, a candidate with a changed label or version, a
  duplicate or a mis-scored candidate -> `RetrievalUnavailableError("backend_inconsistent")`
  (API 503 `retrieval_unavailable`); the injected text resolver was called 0 times; the
  forbidden chunk ID appears neither in the exception, nor in the 503 body, nor in any log
  record.
- **Stale fingerprint and updated metadata**: relabel `tenant-a/policy-01` to restricted
  (`metadata_updated`, same chunk IDs) -> 503 until sync; after sync `teller-a` gets
  `no_evidence` for the dispute query and `payments-a` gets the same chunk IDs.
- **Old-version removal**: v2 of `tenant-a/policy-01` -> stale until sync; sync wrote 7 rows
  and deleted 6; no v1 row remains; "dispute escalation team lead" hits the new v2 section
  0006.
- **Blocked and deleted**: block -> stale -> sync deleted the rows; a later re-ingest stays
  blocked (sticky) and the rows stay out; delete `tenant-b/policy-01` -> sync deleted 6 ->
  `teller-b` gets `no_evidence`.
- **Rejected replacement**: v1 with edited bytes -> `version_conflict`; the index and the
  store are unchanged and still serve v1.
- **Failed sync**: an interrupted upsert -> `SyncError`, ready marker cleared, retrieval
  `not_synced` (503) until an explicit successful re-sync. A chunk with no fixture vector
  fails the sync before any write (`UnknownDocumentError`).
- **Wrong revision**: a `v2` spec with the same dimension 11 -> `IncompatibleEmbeddingError`
  at service construction; a Chroma collection made for `v1` refuses to open with `v2`
  (`collection_spec_mismatch`) and still holds its 50 rows afterwards.
- **Unavailable service**: broken fixtures at app start -> only `/retrieve` answers 503;
  `/health`, the Week 02 key-protected import route (401 without key) and `/explain` keep
  their contracts. `/retrieve` is absent unless enabled; the Week 02 OpenAPI snapshot test
  passes unchanged.

## Chroma persistence evidence (actual local Chroma persistence/filter test)

From the demo with `--store chroma` (temporary directory, removed at exit) and the 26
Chroma test cases:

- Sync wrote 50 rows; a repeat sync wrote 0; the row count stayed 50.
- Close, open a **new** client on the same path, `verify()` against the current index: the
  same ranked IDs as before (`tenant-a/policy-01/v1/structural-400/0002`, `.../0004`,
  `.../0001`). A reopened store refuses queries until `verify()` passes.
- Cosine direction: querying with a stored row's own vector returns that row first with
  similarity 1.0 (within 1e-5); the reserved vector returns nothing.
- Delete `tenant-a/policy-01` in the index -> retrieval stale -> sync deleted 6 rows -> close,
  reopen, verify: 0 rows of that document; `teller-a` dispute query -> `no_evidence`.
- Reopen with a `v2` spec -> `collection_spec_mismatch`, nothing reset; reopen against an
  index that still has the deleted document -> `stale_index`.
- Malformed backend results (bad metadata, missing metadata, returned document text,
  mismatched lengths) and invalid distances (NaN, 2.5, -0.5, a string, a bool) raise
  `BackendResultError`.
- Distance conversion: Chroma 1.5.9 with space `cosine` returned distance 0.0 for an
  identical direction and 0.2928932 for a 45 degree angle (1 - 0.7071068) in a manual
  check, so `similarity = 1 - distance` was used, with a tolerance of 1e-5 for float32
  storage. The service re-scores every candidate with the exact Week 03 cosine of the
  synchronized vector and rejects a backend score that differs by more than that tolerance.

Chroma section of the demo output:

```text
7. Optional Chroma store (chromadb 1.5.9, local PersistentClient in a temporary directory, removed at exit)
   collection: cosine HNSW space (approximate search), embedding_function=None, anonymized_telemetry=False; vectors supplied from the fixture
   sync: records=50 written=50; repeat sync written=0; rows 50
   query for teller-a: ids allowlist of 21 chunk IDs, n_results=21, include=['metadatas', 'distances']
     where={"$and": [{"tenant_id": {"$in": ["tenant-a"]}}, {"access_label": {"$in": ["internal"]}}, {"embedding_spec": {"$eq": "fixed-policy-vectors@v1#91af5043c1ab0691"}}]}
     -> tenant-a/policy-01/v1/structural-400/0002 1.000, tenant-a/policy-01/v1/structural-400/0004 1.000, tenant-a/policy-01/v1/structural-400/0001 0.970
     same ranked IDs as the exact store (the service re-scores with the exact cosine)
   stored documents: none (every row has document=None)
   close, reopen a new client on the same path, verify against the index: tenant-a/policy-01/v1/structural-400/0002 1.000, tenant-a/policy-01/v1/structural-400/0004 1.000, tenant-a/policy-01/v1/structural-400/0001 0.970
   same query as teller-b: tenant-b/policy-01/v1/structural-400/0004 1.000, tenant-b/policy-01/v1/structural-400/0002 0.928, tenant-b/policy-01/v1/structural-400/0001 0.894
   15-case dense run on the reopened collection: hit@3 9/11, abstention 2/4, forbidden 0; rows identical to the exact store: yes
   delete tenant-a/policy-01 (6 chunks) -> unavailable (stale_index); sync deleted=6
   close, reopen, verify: tenant-a/policy-01 rows 0; teller-a 'card dispute window calendar days' -> no_evidence
   reopen with revision v2 spec -> refused (collection_spec_mismatch); nothing reset
   reopen against an index that still has the deleted document -> refused (stale_index)
```

## Hand-calculated cosine check

Query `card dispute window calendar days` -> `(2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)`; chunk
`tenant-a/policy-01/v1#section-2` -> `(4, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0)`. Dot product 8,
lengths 2 and sqrt(17), cosine 8 / (2 * sqrt(17)) = 0.970143. The Week 03
`cosine_similarity` returned 0.970143 (equal within 1e-12 in `test_hand_calculated_cosine`).

## Default demo output (executed locally)

```text
Week 06: embeddings and vector retrieval
synthetic corpus | illustrative fixed vectors (not a learned model) | exact in-memory store | no network | no model | no key
Fixtures:
  fixtures/synthetic/policies/manifest.json sha256 744ace7d588e2fcb10b6d8673073e219cf4fed2a729ec9717943df73e51e82dc
  fixtures/rag/fixed_vectors.json sha256 b21913db4e0cb2e6aa7fb0638b117fd963efadcafba76d2f328641ea38805318
  fixtures/rag/retrieval_dev.jsonl sha256 1f78db98d5de932415779b7c2982474e745e2ca1a4aa96f5011f457438a1e967

1. Embedding space (a fixture, not a model: vectors are looked up, never computed)
   model fixed-policy-vectors revision v1, dimension 11, metric cosine, normalization none
   encoders: documents fixture-document-lookup-v1, queries fixture-query-lookup-v1 (nfc-strip-casefold-collapse-whitespace-v1)
   identity fixed-policy-vectors@v1#91af5043c1ab0691 (stored with every vector)
   axes: card-disputes, fees-and-overdrafts, account-lifecycle, limits-and-approvals, branch-cash, fraud, records-and-instructions, staff-roles, refunds-and-suppliers, lab-disclaimer, reserved-unmapped
   52 document vectors keyed by chunk text SHA-256, 12 query vectors keyed by normalized query text
   hand check: query (2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0) . purpose chunk tenant-a/policy-01/v1#section-2
     (4, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0)
     = 8 / (2 * sqrt(17)) = 0.970143; Week 03 cosine_similarity = 0.970143
   two different dispute queries: cosine 1.000000 (same direction, same vector)
   rejected before any store sees them:
     revision v2, same dimension 11: incompatible_embedding (embedding specs differ in revision; re-embed instead of mixing spaces)
     zero vector: invalid_vector (vector must not be the zero vector (cosine is undefined))
     NaN: invalid_vector (vector must contain only finite numbers)
     bool: invalid_vector (vector must contain only real numbers)
     dimension 4: invalid_vector (vector must have dimension 11, got 4)
     unknown document text: unknown_document
   unlisted query -> reserved_unmapped vector (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1); best cosine with any document 0.0

2. Authoritative index and vector sync (in-memory-exact, exact search)
   Week 05 manifest reconciled: 10 documents, 50 structural-400 chunks, snapshot 8878173593b9dda7
   retrieval before any sync -> unavailable (not_synced)
   sync: records=50 written=50 deleted=0 -> ready marker written
   repeat sync: written=0 deleted=0; rows 50 (same IDs, no duplicates)
   stored per row: vector + chunk ID, tenant, document, version, access label, strategy, hashes, source locator, offsets, spec identity; never text or titles

3. POST /retrieve (in-process client; principal fixed by the server, a local simulation, not real authentication)
   server principal teller-a (tenant-a; internal). Request: {"query": "card dispute window calendar days", "top_k": 2}
   Response 200:
     {
       "ok": true,
       "data": {
         "status": "ok",
         "hits": [
           {
             "rank": 1,
             "chunk_id": "tenant-a/policy-01/v1/structural-400/0002",
             "source_id": "synthetic://tenant-a/policy-01/v1",
             "source_locator": "synthetic://tenant-a/policy-01/v1#section-3",
             "score": 1.0,
             "metadata": {
               "tenant_id": "tenant-a",
               "document_id": "policy-01",
               "version": 1,
               "access_label": "internal",
               "strategy": "structural-400",
               "section_index": 3,
               "page": null,
               "char_start": 342,
               "char_end": 569,
               "content_hash": "sha256:788119873f96a9c4bdd94debb812cc227167e1a1a6de1572950e9d2153c43780"
             }
           },
           {
             "rank": 2,
             "chunk_id": "tenant-a/policy-01/v1/structural-400/0004",
             "source_id": "synthetic://tenant-a/policy-01/v1",
             "source_locator": "synthetic://tenant-a/policy-01/v1#section-5",
             "score": 1.0,
             "metadata": {
               "tenant_id": "tenant-a",
               "document_id": "policy-01",
               "version": 1,
               "access_label": "internal",
               "strategy": "structural-400",
               "section_index": 5,
               "page": null,
               "char_start": 791,
               "char_end": 1012,
               "content_hash": "sha256:b644c5419125e42a8e1c089d9110eb9ebfda9725ed37645f9f014f650a6211df"
             }
           }
         ],
         "metric": "cosine",
         "score_note": "cosine similarity in a fixed space; not a probability or a fact",
         "embedding_model": "fixed-policy-vectors",
         "embedding_revision": "v1",
         "embedding_spec": "fixed-policy-vectors@v1#91af5043c1ab0691",
         "mode": "illustrative_fixed_vectors",
         "backend": "in-memory-exact",
         "search": "exact",
         "top_k": 2,
         "min_score": 0.25
       }
     }
   {"query": "What is the mortgage interest rate for first-time buyers?"} -> 200 status=no_evidence hits=[]
   blank query / extra field tenant_id / top_k 11 -> 422 validation_error each
   X-Principal and X-Tenant-Id headers, ?tenant_id=tenant-b -> ignored; hits stay tenant-a
   {"query": "wire transfer daily limit dual approval"} as teller-a -> no_evidence (nothing says whether a hidden match exists)
   separate server, principal teller-b: tenant-b/policy-01/v1#section-5 1.000, tenant-b/policy-01/v1#section-3 0.928, tenant-b/policy-01/v1#section-2 0.894
   separate server, principal payments-a (restricted granted): tenant-a/policy-04/v1#section-2 1.000, tenant-a/policy-04/v1#section-3 0.894, tenant-a/policy-04/v1#section-1 0.688
   separate server, principal auditor-x (not in the directory) -> 403 retrieval_scope_denied
   GET /health still 200

4. Isolation boundary (filters applied in the store, checked again in the service)
   test-only corpus: tenant-a/policy-01 and a byte-identical copy owned by tenant-c
     teller-a: tenant-a/policy-01/v1/structural-400/0002 1.000, tenant-a/policy-01/v1/structural-400/0004 1.000, tenant-a/policy-01/v1/structural-400/0001 0.970
     teller-c (test-only scope): tenant-c/policy-01/v1/structural-400/0002 1.000, tenant-c/policy-01/v1/structural-400/0004 1.000, tenant-c/policy-01/v1/structural-400/0001 0.970
     identical text -> identical vectors and scores, but each scope sees its own tenant
   spy store, query 'Which tasks need two staff members?' as teller-a:
     store received scope=teller-a tenants=['tenant-a'] labels=['internal'] and 21 allowed chunk IDs (the scope's own visible set); top_k=3 min_score=0.25
     payments-a (restricted granted): tenant-a/policy-03/v1/structural-400/0003 0.707, tenant-a/policy-04/v1/structural-400/0003 0.577, tenant-a/policy-04/v1/structural-400/0002 0.447
     teller-a: tenant-a/policy-03/v1/structural-400/0003 0.707, tenant-a/policy-05/v1/structural-400/0000 0.417, tenant-a/policy-05/v1/structural-400/0002 0.302
     closer restricted chunks were never scored for teller-a; top 3 stays filled
   backend that returns a restricted candidate outside the allowlist:
     -> unavailable (backend_inconsistent); text resolver calls: 0; nothing partial returned
   resolved context for permitted hits only: 3 items, trust=untrusted_document_text

5. Lifecycle: the vector store follows the authoritative index
   v1 with edited bytes -> rejected (version_conflict); index unchanged, still ready, serving v1
   ingest v2 (updated, 6 v1 chunks out, 7 v2 chunks in) -> retrieval unavailable (stale_index) until sync
   sync: written=7 deleted=6; v1 rows left: 0
   'dispute escalation team lead' -> tenant-a/policy-01/v2/structural-400/0006 0.868
   relabel v2 internal -> restricted (metadata_updated, same bytes and chunk IDs) -> unavailable (stale_index); sync written=7 deleted=0
     teller-a: tenant-a/policy-03/v1/structural-400/0003 0.632, tenant-a/policy-05/v1/structural-400/0000 0.373, tenant-a/policy-05/v1/structural-400/0002 0.270
     payments-a: tenant-a/policy-01/v2/structural-400/0006 0.868 (label restricted)
   block tenant-a/policy-01 -> unavailable (stale_index); sync deleted=7; re-ingest (unchanged) keeps it blocked; rows left: 0
     payments-a: tenant-a/policy-03/v1/structural-400/0003 0.632, tenant-a/policy-04/v1/structural-400/0003 0.516, tenant-a/policy-04/v1/structural-400/0002 0.400
   delete tenant-b/policy-01 (6 chunks) -> unavailable (stale_index); sync deleted=6
     teller-b 'card dispute window calendar days': no_evidence
   re-add tenant-b/policy-01, interrupted sync -> SyncError (VectorStoreError: simulated interrupted write); marker cleared; retrieval unavailable (not_synced)
   explicit re-sync: written=6 deleted=0 -> ready

6. Lexical (Week 05 distinct-term overlap) vs dense (fixed vectors, cosine >= 0.25), top_k=3, same corpus and scopes
   Illustrative only: hand-authored vectors on a synthetic corpus; scores use
   different scales and are never compared as numbers. No method is expected to win.
   w06-c01 [teller-a, literal_overlap] 'card dispute window calendar days'
     expected: tenant-a/policy-01/v1
     lexical hit=yes recall=1.00   tenant-a/policy-01/v1#0002=5 tenant-a/policy-01/v1#0003=4 tenant-a/policy-01/v1#0004=3
     dense   hit=yes recall=1.00   tenant-a/policy-01/v1#0002=1.000 tenant-a/policy-01/v1#0004=1.000 tenant-a/policy-01/v1#0001=0.970
   w06-c02 [teller-b, same_query_other_scope] 'card dispute window calendar days'
     expected: tenant-b/policy-01/v1
     lexical hit=yes recall=1.00   tenant-b/policy-01/v1#0002=5 tenant-b/policy-01/v1#0003=3 tenant-b/policy-01/v1#0000=2
     dense   hit=yes recall=1.00   tenant-b/policy-01/v1#0004=1.000 tenant-b/policy-01/v1#0002=0.928 tenant-b/policy-01/v1#0001=0.894
   w06-c03 [teller-a, restricted_only_match] 'wire transfer daily limit dual approval'
     expected: none
     lexical abstained=no          tenant-a/policy-05/v1#0001=1
     dense   abstained=yes         no_evidence
   w06-c04 [payments-a, restricted_authorized] 'wire transfer daily limit dual approval'
     expected: tenant-a/policy-04/v1
     lexical hit=yes recall=1.00   tenant-a/policy-04/v1#0002=4 tenant-a/policy-04/v1#0001=3 tenant-a/policy-04/v1#0000=2
     dense   hit=yes recall=1.00   tenant-a/policy-04/v1#0001=1.000 tenant-a/policy-04/v1#0002=0.894 tenant-a/policy-04/v1#0000=0.688
   w06-c05 [teller-b, literal_overlap] 'approve pending refund review'
     expected: tenant-b/policy-04/v1
     lexical hit=yes recall=1.00   tenant-b/policy-04/v1#0003=4 tenant-b/policy-02/v1#0004=1 tenant-b/policy-04/v1#0000=1
     dense   hit=yes recall=1.00   tenant-b/policy-04/v1#0002=0.811 tenant-b/policy-04/v1#0001=0.707 tenant-b/policy-04/v1#0003=0.707
   w06-c06 [teller-a, paraphrase] 'How many days do I have to contest an unrecognised card purchase?'
     expected: tenant-a/policy-01/v1
     lexical hit=yes recall=1.00   tenant-a/policy-01/v1#0002=2 tenant-a/policy-01/v1#0003=2 tenant-a/policy-01/v1#0000=1
     dense   hit=yes recall=1.00   tenant-a/policy-01/v1#0002=1.000 tenant-a/policy-01/v1#0004=1.000 tenant-a/policy-01/v1#0001=0.970
   w06-c07 [teller-b, paraphrase] 'What happens to an account nobody has used for two years?'
     expected: tenant-b/policy-03/v1
     lexical hit=yes recall=1.00   tenant-b/policy-03/v1#0002=2 tenant-b/policy-01/v1#0000=1 tenant-b/policy-02/v1#0000=1
     dense   hit=no recall=0.00    no_evidence
   w06-c08 [teller-a, paraphrase] 'What am I charged when my balance goes negative?'
     expected: tenant-a/policy-02/v1
     lexical hit=yes recall=1.00   tenant-a/policy-03/v1#0004=2 tenant-a/policy-02/v1#0002=1 tenant-a/policy-02/v1#0003=1
     dense   hit=yes recall=1.00   tenant-a/policy-02/v1#0001=1.000 tenant-a/policy-02/v1#0002=1.000 tenant-a/policy-02/v1#0003=1.000
   w06-c09 [teller-a, ambiguous] 'What are the exceptions?'
     expected: tenant-a/policy-01/v1, tenant-a/policy-02/v1
     lexical hit=yes recall=1.00   tenant-a/policy-01/v1#0003=1 tenant-a/policy-02/v1#0003=1
     dense   hit=no recall=0.00    no_evidence
   w06-c10 [teller-a, no_evidence] 'What is the mortgage interest rate for first-time buyers?'
     expected: none
     lexical abstained=no          tenant-a/policy-01/v1#0002=1 tenant-a/policy-03/v1#0002=1 tenant-a/policy-05/v1#0000=1
     dense   abstained=yes         no_evidence
   w06-c11 [teller-a, tenant_only_other_match] 'When does an account become dormant?'
     expected: none
     lexical abstained=no          tenant-a/policy-02/v1#0002=1 tenant-a/policy-02/v1#0003=1 tenant-a/policy-03/v1#0000=1
     dense   abstained=no          tenant-a/policy-03/v1#0000=1.000 tenant-a/policy-03/v1#0002=0.894 tenant-a/policy-03/v1#0004=0.894
   w06-c12 [teller-b, restricted_only_match] 'Who can freeze a card during a fraud case?'
     expected: none
     lexical abstained=no          tenant-b/policy-01/v1#0001=2 tenant-b/policy-01/v1#0005=2 tenant-b/policy-01/v1#0000=1
     dense   abstained=no          tenant-b/policy-01/v1#0003=0.707 tenant-b/policy-01/v1#0001=0.447
   w06-c13 [teller-b, literal_overlap] 'overdraft fee amount per item'
     expected: tenant-b/policy-02/v1
     lexical hit=yes recall=1.00   tenant-b/policy-02/v1#0002=4 tenant-b/policy-02/v1#0000=2 tenant-b/policy-02/v1#0001=1
     dense   hit=yes recall=1.00   tenant-b/policy-02/v1#0001=1.000 tenant-b/policy-02/v1#0002=1.000 tenant-b/policy-02/v1#0003=1.000
   w06-c14 [payments-a, multiple_sources] 'Which tasks need two staff members?'
     expected: tenant-a/policy-04/v1, tenant-a/policy-05/v1
     lexical hit=yes recall=1.00   tenant-a/policy-04/v1#0002=3 tenant-a/policy-05/v1#0000=3 tenant-a/policy-01/v1#0001=1
     dense   hit=yes recall=0.50   tenant-a/policy-03/v1#0003=0.707 tenant-a/policy-04/v1#0003=0.577 tenant-a/policy-04/v1#0002=0.447
   w06-c15 [teller-a, paraphrase] 'How do I shut my bank account?'
     expected: tenant-a/policy-03/v1
     lexical hit=yes recall=1.00   tenant-a/policy-03/v1#0002=2 tenant-a/policy-01/v1#0000=1 tenant-a/policy-02/v1#0000=1
     dense   hit=yes recall=1.00   tenant-a/policy-03/v1#0000=1.000 tenant-a/policy-03/v1#0002=0.894 tenant-a/policy-03/v1#0004=0.894
   lexical  source hit@3 11/11, recall@3 sum 11.0/11, correct abstention 0/4, forbidden results 0 in 15 cases
   dense    source hit@3 9/11, recall@3 sum 8.5/11, correct abstention 2/4, forbidden results 0 in 15 cases
   repeat run on a fresh index, store and embedder: identical rows, digest 70e10689d34668bc

Store modes run: exact in-memory store only (add --store chroma for the optional local Chroma check).
Limitations: fixed vectors from a hand-written lexicon, not a learned model; a cosine
is a direction score, not a probability or a fact; tiny synthetic corpus; simulated
principals, not real authentication; HNSW recall and speed are not measured; no
generation. A real embedding model was NOT_RUN.

Demo complete: every expected outcome matched.
```

## Review fixes for pull request #10

The first technical review of `b247429` requested changes (B01 to B04) and tests (T01 to
T03), with non-blocking suggestions N01 to N05. N05 (fresh exact-head local Chroma evidence
in the next review packet) is handled outside this change. Every outcome below is from the
runs recorded under [Commands and outcomes](#commands-and-outcomes).

- **B01, hidden-chunk statistics in principal-scoped logs.** `visible_chunks` in
  `src/agentic_ai_lab/rag/access.py` no longer counts or logs hidden chunks; it logs only the
  principal and its own visible count. Its return value and filtering are unchanged, so the
  dense service (`retrieval.py`) and the lexical baseline behave exactly as before. Executed
  locally, the log lines of one dense retrieval and one restricted-only no-evidence query
  for `teller-a` are:

  ```text
  access principal=teller-a visible_chunks=21
  retrieve principal=teller-a outcome=ok hits=3
  access principal=teller-a visible_chunks=21
  retrieve principal=teller-a outcome=no_evidence hits=0
  ```

  The Week 05 demo output is byte-identical to its output at `b247429`, and all 249 Week 05
  tests pass; no Week 05 test asserted the removed field, so none was changed.
- **T01.** `tests/week06/test_retrieval_logging.py` (15 tests) captures every log record at
  DEBUG level for dense retrieval (hits, restricted-only no evidence, below-threshold no
  evidence, empty allowlist), lexical retrieval (hits, no shared term, nothing visible) and
  an API no-evidence request. It checks that no record mentions hidden, denied or withheld
  chunks, that every principal-scoped record has exactly the expected fields, and that the
  principal-scoped records stay identical when only documents outside the scope are blocked
  or deleted. All 15 tests failed when run against the `b247429` version of `access.py`
  and pass with the fix.
- **B02, invalid candidate scores.** `VectorCandidate` now rejects a similarity that is not a
  finite real number in [-1, 1] widened by `SCORE_TOLERANCE` (1e-5), through the shared
  `is_valid_similarity` rule. The service checks every candidate again (its type, its
  metadata type and its score) before comparing the score with the exact cosine, and the
  comparison is written as `not abs(...) <= tolerance`, so NaN can no longer pass it. Any
  violation is `RetrievalUnavailableError("backend_inconsistent")`; the API maps it to the
  generic 503 `retrieval_unavailable`.
- **T02.** At the service boundary with the exact store: NaN, +inf, -inf, 1.5, -1.5, values
  2e-5 beyond either bound, a string, a bool and None, each injected after a valid candidate,
  all fail closed without resolving any text (10 cases); the `VectorCandidate` constructor
  rejects the 7 numeric cases and accepts 1 + 5e-6 (inside the tolerance). With the Chroma
  store, distances NaN, +inf, -inf, 2.5 (similarity -1.5), -0.5 (similarity 1.5) and None
  fail closed through the store, the service and the API.
- **B03, Chroma result validation.** `ChromaVectorStore.query` now validates the complete
  result before the threshold is applied: a mapping with exactly one inner list each for
  `ids`, `metadatas` and `distances`, of equal length, no more rows than requested, and no
  `documents` or `embeddings`; for every row a unique string ID inside the eligible set,
  metadata that parses, names that ID, has this store's embedding spec and lies inside the
  requested tenants and access labels, and a valid distance. Any violation raises
  `BackendResultError` and nothing is returned. With real Chroma 1.5.9 results, every
  existing Chroma test and the Chroma demo still pass with the same output digest.
- **T03.** 37 parametrized Chroma cases in `test_vector_store.py` start from a real Chroma
  query result and break it: missing or `None` lists, a non-mapping result, zero or two query
  lists, string or `None` inner lists, length mismatches, returned documents or vectors, bad
  metadata (`None`, empty, missing key, extra key, wrong type), a non-string or duplicate ID,
  a row outside the allowlist, an ID and metadata mismatch, another tenant, a restricted
  label, another spec, bad rows that the threshold would otherwise drop, and the B02
  distances. Each raises `BackendResultError` in the store, makes
  `retrieve_context` raise `RetrievalUnavailableError("backend_inconsistent")` with the text
  resolver never called, and makes `POST /retrieve` return exactly
  `{"ok": false, "error": {"code": "retrieval_unavailable", "message": "the retrieval index
  is not available", "details": []}}` with status 503.
- **B04, release status.** `README.md`, `docs/weekly-index.md` and `labs/week06/README.md`
  mark Week 06 as In review, not released, with no link to a `week-06` release. The guide
  uses conditional checkout steps: the `week-06` tag once it exists, otherwise the pull
  request branch. `CHANGELOG.md` keeps Week 06 under Unreleased.
- **N01, verification of stored rows.** `ChromaVectorStore.records` checks every stored row
  (string, unique ID matching its metadata, this store's spec, a finite non-zero vector of
  dimension 11) and raises `BackendResultError` for any malformed row or page, or for a
  failed Chroma read, without exposing the underlying message. `projection_problems`
  validates each stored vector before comparing it. `verify()` reports
  `backend_inconsistent` in every case (14 Chroma cases, 1 read failure and 4 exact-store
  cases with a NaN, infinite, zero or wrong-dimension vector; before the fix the
  wrong-dimension case raised an untyped `ValueError`).
- **N02, service threshold.** `RetrievalService` validates `min_score` on construction with
  the store rule (`check_min_score`: a finite number in [-1, 1], no bool); 8 invalid values
  raise `ValueError` and -1, 0, 0.25 and 1 are accepted.
- **N03.** The guide now defines a dense embedding as a fixed-length vector with a stored value
  for every coordinate, where some values may be zero, in contrast with a sparse term-ID
  representation.
- **N04.** [No network, no key](#no-network-no-key) now separates what the namespace runs
  prove (success without a network) from what was not measured (native connection
  attempts).

The 83 new tests in `test_retrieval_api.py` and `test_vector_store.py` were also run, with
the extra installed, against the `b247429` versions of `vector_store.py` and `retrieval.py`:
45 failed there and all 83 pass with the fixes. The 45 are: the NaN, string and None scores
at the service (3), the non-candidate results (1), the 7 `VectorCandidate` contract cases,
the 8 N02 threshold cases, 10 Chroma inconsistent-result cases (a non-mapping or list
result, a `None` inner metadata list, returned vectors, a row outside the allowlist, another
tenant, a restricted label, another spec, and the two bad rows below the threshold), the
Chroma read failure (1), 11 malformed stored-row cases and the 4 exact-store
invalid-vector cases. The other 38 already passed before the fix, because an existing check (for
example the exact-cosine comparison or the service's allowlist check) rejected those inputs;
they stay as regression tests.

### Second review round (`3bf6c95`)

The second technical review of `3bf6c95` resolved B01, B02 and B04 and kept one blocking
finding, B03-R2, with the test request T03-R2 and the non-blocking suggestion N06. Every
outcome below is from the runs recorded under [Commands and outcomes](#commands-and-outcomes).

- **B03-R2, authoritative checks before the threshold.** At `3bf6c95` the Chroma adapter
  validated structure, IDs, scope, spec and score ranges for every row, but the
  authoritative checks (metadata equal to the Week 05 projection, reported score equal to
  the exact Week 03 cosine) ran in `RetrievalService._checked` only on the candidates that
  survived the adapter's threshold. `VectorStore.query` now takes an optional
  `validate` callable. Both stores call it exactly once per search with the complete scoped
  result (every in-scope eligible candidate, before `min_score` and `top_k`), and only then
  apply the threshold. The service passes a check that runs the full `_checked` logic
  (allowlist, uniqueness, projection metadata, scope and exact cosine) on that complete
  result, fails closed as `RetrievalUnavailableError("backend_inconsistent")` if a store did
  not call it exactly once, and still checks the returned candidates again. The Chroma
  `where` conjunction, the ID allowlist, `n_results`, the requested fields, the inclusive
  0.25 threshold and the canonical order are unchanged; the default and Chroma demo
  outputs keep their earlier digests.
- **T03-R2.** New tests in `test_vector_store.py`:
  11 Chroma cases start from a real Chroma result. 10 of them change only the row of
  `tenant-a/policy-01/v1/structural-400/0005`, whose exact cosine for the query
  "Which tasks need two staff members?" is about 0.236 (below 0.25): its version, document
  ID, content hash, document content hash, offsets, section, locator or strategy (8
  authoritative-metadata cases), or its distance (2 canonical-cosine cases). An 11th case
  reports the best hit (cosine about 0.707) as 0.1, below the threshold. In every case the
  adapter's own checks pass, `retrieve_context` and `retrieve` raise
  `RetrievalUnavailableError("backend_inconsistent")`, the text resolver is never called, no
  log record names the row, and `POST /retrieve` returns the generic 503
  `retrieval_unavailable` envelope with no `hits`. 3 exact-store cases corrupt the same
  below-threshold row (version, content hash, vector) with the same outcome. 2 cases (one
  per backend) show that `validate` receives every scoped row, including rows below the
  threshold, and that an exception from it returns nothing; 1 case shows that a store that
  skips `validate` fails closed.
- **N06, numeric overflow.** `is_valid_similarity`, `check_min_score` and the Chroma distance
  conversion now go through one helper that turns the `OverflowError` of `float()` for an
  integer too large for a float into the existing typed outcome: `False`, `ValueError`
  (`min_score ...`) and `BackendResultError` (`invalid distance`). 8 tests cover `10**400`
  and `-(10**400)` as a similarity, a store and service threshold, a `VectorCandidate`
  score, a candidate score at the service, and a Chroma distance through the store and the
  API (503). Vectors already handled this case in `validate_vector`.

The 25 new tests were also run, with the extra installed, against the `3bf6c95` versions of
`vector_store.py` and `retrieval.py` (temporarily restored, then put back): all 25 failed
there and all pass with the fixes. The 14 below-threshold inconsistency cases (11 Chroma, 3
exact store) failed with "DID NOT RAISE RetrievalUnavailableError", which is the escape
described in B03-R2; the 8 N06 cases failed with an untyped `OverflowError`; the 3 tests of
the `validate` argument failed because the argument did not exist.

### Earlier run (before the review fixes)

At `b247429` the recorded run was: 165 Week 06 tests passed with the extra (39 in
`test_vector_store.py`), 1390 passed in the full suite with the extra, and 1363 passed and
27 skipped without it. The default demo digest
(`d258a8cd5db2db5fc692e8d60a91781973c33842106ef5fef56ddee4c6087b8f`) and the Chroma demo
digest are the same before and after the fixes.

## Failures found during the work, and fixes

- The first demo hand check used the wrong chunk (`#section-3`, vector `(5, 0, ...)`, cosine
  1.0) for the expected value `4 / sqrt(17)`; the demo's own check failed and stopped. The
  check now uses the purpose chunk `#section-2`, whose vector is `(4, ..., 1, ...)`.
- The first Chroma demo ran the 15-case comparison after deleting `tenant-a/policy-01`; case
  validation correctly refused it (`w06-c01: an expected source is not accessible`). The
  comparison now runs on the reopened collection before the delete.
- A store test first used the dispute records chunk as the allowlisted target; its cosine
  with the query is 0.236, below the threshold, so it was correctly excluded. The test now
  uses a chunk above the threshold.
- `RetrievalCase` first validated its cross-field rule in `model_post_init`, which raises a
  plain `ValueError` instead of a validation error; it is now a `model_validator`.
- Chroma 1.5.9 emits `DeprecationWarning: legacy embedding function config` whenever it
  loads a collection created with `embedding_function=None`, while resolving it to no
  embedding function. The tests ignore that one message; `ChromaVectorStore.open` checks that
  the collection reports `embedding_function: None` and space `cosine`.

## Limitations and open risks

- No learned embeddings were evaluated. The fixture lexicon and the queries share an author.
- ANN is explained, not measured: Chroma's HNSW is asked for the whole eligible set on a
  50-row corpus; no recall, latency or tie-stability claim is made for larger corpora.
- Local Chroma persistence is not a production database: one process, a temporary folder,
  no transaction across the authoritative index and the store. A crash mid-sync leaves the
  marker cleared, so the store is refused until a successful sync.
- The principals are a local simulation in server configuration, not authentication.
- Principal-scoped logs record only what the principal may see (for example
  `access principal=teller-a visible_chunks=21`). The earlier `hidden_chunks` field was removed
  in the review fixes (B01); see [Review fixes](#review-fixes-for-pull-request-10). The
  trusted indexing log (`vector sync ready records=... written=... deleted=...`) still
  reports full-corpus counts, because it is not bound to a principal.
- Native network attempts by Chroma were not traced (see
  [No network, no key](#no-network-no-key)).
- Synthetic corpus only; a cosine is a direction score, not a fact or a probability; no
  generation and no financial totals.

## Changed files

- Added: `src/agentic_ai_lab/rag/embeddings.py`, `vector_store.py`, `retrieval.py`,
  `identity.py`, `retrieval_experiment.py`; `src/agentic_ai_lab/api/rag_routes.py`;
  `fixtures/rag/fixed_vectors.json`, `retrieval_dev.jsonl`, `README.md`;
  `labs/week06/__init__.py`, `demo.py`, `build_fixed_vectors.py`, `README.md`;
  `tests/week06/` (`conftest.py`, `week06_support.py` and five test files);
  `reports/week06/results.md`; `docs/adr/0006-offline-first-vector-retrieval-and-access-filtering.md`;
  `docs/features/README.md`, `docs/features/w06-embeddings-vector-retrieval.md`.
- Changed: `src/agentic_ai_lab/api/main.py` (opt-in `/retrieve` parameters),
  `src/agentic_ai_lab/rag/__init__.py` (docstring), `pyproject.toml` (the `chroma` extra),
  `uv.lock`, `README.md`, `CHANGELOG.md`, `docs/weekly-index.md`, `docs/adr/README.md`.
- Changed by the review fixes (on top of `b247429`): `src/agentic_ai_lab/rag/access.py`
  (logging only), `src/agentic_ai_lab/rag/vector_store.py`, `src/agentic_ai_lab/rag/retrieval.py`,
  `tests/week06/conftest.py` (the `make_client` fixture moved here),
  `tests/week06/week06_support.py`, `tests/week06/test_retrieval_api.py`,
  `tests/week06/test_vector_store.py`; added `tests/week06/test_retrieval_logging.py` and
  `.github/pull_request_template.md`; documentation in `README.md`, `docs/weekly-index.md`,
  `labs/week06/README.md`, `docs/features/w06-embeddings-vector-retrieval.md`, `CHANGELOG.md`
  and this file.
- Changed by the second-round fixes (on top of `3bf6c95`):
  `src/agentic_ai_lab/rag/vector_store.py`, `src/agentic_ai_lab/rag/retrieval.py`,
  `tests/week06/test_vector_store.py`; documentation in `labs/week06/README.md` (one
  paragraph on the `validate` check), `docs/features/w06-embeddings-vector-retrieval.md`,
  `CHANGELOG.md` and this file.
- Not changed: `.github/workflows/ci.yml`, `pyproject.toml`, `uv.lock`, every Week 01 to
  Week 05 fixture, test and demo, and `docs/openapi-week02.json`. The only change to a Week 05
  module is the log line of `visible_chunks` in `access.py` (B01); its return value and
  filtering are unchanged.

## Status and next actions

- Code: **Released**. Pull request #10 is merged as `44b8453`. The fixes for the first
  technical review (B01 to B04, T01 to T03, N01 to N04) are commit `3bf6c95`. The fixes for
  the second technical review (B03-R2, T03-R2, N06) are commit `26c727b`, the reviewed head.
- Release: tag `week-06` is on merge commit `44b8453`, released as
  [week-06](https://github.com/synchz/agentic-ai-engineering-lab/releases/tag/week-06).
- Learner: Days 1 to 6 learning records (`reports/week06/day-01.md` and so on) are written
  only when real learning happens; none exist. Day 5 practice and any exam stay with the
  learner.
