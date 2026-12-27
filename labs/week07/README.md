# Week 07: Hybrid retrieval, reranking and grounded answers

Status: **In review**. Week 07 is not released yet: there is no `week-07` tag or release.
Use the feature branch `feat/w07-hybrid-retrieval-grounded-answers` (or the exact pull
request head under review) until the tag exists. Weeks 01 to 06 are released.

## The task

Week 06 found chunks with **dense retrieval**: fixed vectors and a cosine score. It also
showed what dense retrieval misses. A query whose words are on no vector axis got nothing,
and an exact amount such as `10,000.00` has no "direction" at all. This week adds a second
retriever that matches words (**BM25**), combines both rankings (**hybrid search**), lets a
**reranker** reorder a small pool, packs the best evidence into a bounded **context**, and
asks the Week 04 scripted mock provider for an **answer with citations**. The answer is
shown only when every citation points to evidence that was actually retrieved for the
caller, is still current and contains the quoted words. Otherwise the system **abstains**.

The boundary from Week 06 does not move. The application, not a retriever, a reranker or a
model, decides which chunks a caller may see, and it decides that before any candidate is
scored. Every branch, every rewrite and every citation check uses the same trusted,
server-side scope.

Ground rules for this week:

- **Offline and free.** No API key, no model download, no GPU, no Docker and nothing that
  needs the network after the one-time install.
- **Synthetic data only.** Every bank, policy and principal is invented for this lab.
- **Honest labels.** The vectors are illustrative fixtures, the reranker is **simulated**
  (hand-written scores, not a model) and the answers are **scripted mock replies**. Nothing
  here measures model quality or production speed.
- **Simulated identity.** The "principals" are a local simulation, not authentication.

## Contents

1. [Quick start](#quick-start)
2. [What you will learn](#what-you-will-learn)
3. [Prerequisites](#prerequisites)
4. [Copy-paste setup](#copy-paste-setup)
5. [Architecture walkthrough](#architecture-walkthrough)
6. [File-by-file walkthrough](#file-by-file-walkthrough)
7. [Expected output](#expected-output)
8. [Common errors and fixes](#common-errors-and-fixes)
9. [What to try next](#what-to-try-next)
10. [Limitations](#limitations)
11. [Recorded results and design notes](#recorded-results-and-design-notes)

## Quick start

```bash
git clone https://github.com/synchz/agentic-ai-engineering-lab.git
cd agentic-ai-engineering-lab
git fetch --tags
git checkout week-07 2>/dev/null || git checkout feat/w07-hybrid-retrieval-grounded-answers
uv python install 3.12
uv sync --locked
uv run --locked python -m labs.week07.demo
uv run --locked pytest -q tests/week07
```

The checkout line works before and after release: it uses the `week-07` tag when it exists
and the feature branch otherwise. To check a specific pull request head before release,
check out that exact commit.

## What you will learn

Plain-English definitions first; each idea is used in the code below.

- **Sparse retrieval**: ranking documents by the words they share with the query. "Sparse"
  because each document is described by the few words it contains out of a huge vocabulary.
- **BM25**: the classic sparse scoring formula. A query word counts more when it is **rare**
  in the corpus (inverse document frequency), counts more when it appears **often** in a
  chunk but with diminishing returns (term-frequency saturation, `k1`), and counts less in
  **long** chunks (length normalization, `b`). BM25 matches words, not meaning.
- **Dense retrieval**: ranking by the cosine between a query vector and chunk vectors
  (Week 06). Good at shared topics, blind to exact identifiers.
- **Hybrid search**: running both and combining their rankings.
- **Rank fusion** and **RRF (reciprocal rank fusion)**: combining ranked lists by position.
  Each list adds `1 / (k + rank)` for each chunk it contains; a chunk missing from a list
  adds zero. This lab uses `k = 60`.
- **Why BM25 and cosine scores are different units**: a cosine is always between -1 and 1;
  a BM25 score is an unbounded sum that changes whenever the corpus changes. Adding them is
  like adding meters to kilograms. RRF uses ranks, which are comparable, and ignores the
  raw numbers.
- **Cross-encoder** versus **bi-encoder**: a bi-encoder (Week 06) turns the query and each
  chunk into vectors separately; a cross-encoder reads the query and one chunk together and
  scores the pair. Cross-encoders are usually more precise and much slower, so they rerank a
  small pool. This lab has only a **simulated** stand-in.
- **Candidate pool**: the few top candidates handed to the reranker (5 here). **A reranker
  cannot recover a missing candidate**: it can only reorder what it receives, so a relevant
  chunk outside the pool is lost.
- **MMR (Maximal Marginal Relevance)**: a selection rule that trades relevance against
  redundancy, so two near-identical chunks do not fill the context. `lambda` sets the
  balance (1 = pure relevance).
- **Query rewrite** and **decomposition**: rephrasing a query or splitting it into
  subqueries. **Drift** is when a rewrite changes the meaning, for example by dropping an
  identifier or a month. Here rewrites come from a fixture and are rejected if they drop a
  required constraint.
- **Context packing**: choosing which evidence goes into the prompt, in which order, within
  a size budget, without duplicates, keeping every excerpt's identity.
- **Citation**: a pointer from the answer to the exact chunk (and quote) that supports it.
- **Abstention**: an explicit "I will not answer" outcome with a reason, used when evidence
  is missing, conflicting, or when the reply fails validation.
- **Source validation**: checking that a citation's chunk ID was retrieved for this caller
  in this request, is still current, and contains the quoted text. This proves
  **provenance**, not that the sentence is true.

## Prerequisites

- Git, [uv](https://docs.astral.sh/uv/) and Python 3.12 (uv can install it).
- A terminal open at the repository root (the folder that contains `pyproject.toml`).
- Helpful earlier guides: [Week 04](../week04/README.md) (provider contract, scripted mock,
  structured output), [Week 05](../week05/README.md) (documents, chunks, access filtering)
  and [Week 06](../week06/README.md) (fixed vectors, `RequestContext`, `POST /retrieve`).
- No API account, key, model weights, GPU, Docker or external service is needed. Installing
  packages needs the internet once; the demo and tests never do.

## Copy-paste setup

Run these from a terminal, one at a time.

```bash
# 1. Get the code
git clone https://github.com/synchz/agentic-ai-engineering-lab.git
cd agentic-ai-engineering-lab

# 2. Check out Week 07 (the tag after release, the feature branch before it)
git fetch --tags
git checkout week-07 2>/dev/null || git checkout feat/w07-hybrid-retrieval-grounded-answers

# 3. Install Python and the exact versions from uv.lock (needs internet once)
uv python install 3.12
uv sync --locked

# 4. Run the demo (offline). The last section prints measured local timings.
uv run --locked python -m labs.week07.demo

# 5. The same demo without the timing section: two runs print identical bytes
uv run --locked python -m labs.week07.demo --no-timings

# 6. Run the Week 07 tests (offline)
uv run --locked pytest -q tests/week07

# 7. Run everything CI runs
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest -q -m 'not live and not slow'
```

No new package is installed this week: `uv sync --locked` gives the same environment as
Week 06.

### One request, in process

The demo calls the API with an in-process test client (no server, no port). The server is
built with `create_app(settings, enable_answer=True)` and one trusted principal, `teller-a`
(tenant-a, internal label only). The request body may contain only `query` and `top_k`
(1 to 5):

```json
{"query": "card dispute window calendar days"}
```

A body with `tenant_id`, `principal_id`, `access_labels`, `model`, `provider`, `evidence`,
`citations` or any other field is rejected with 422; headers and query parameters are
ignored. The captured responses are in [Expected output](#expected-output).

## Architecture walkthrough

```text
 server configuration                    request body: {"query": ..., "top_k": 3}
 retrieve_principal="teller-a"                         |
          |                                            v
          v                              strict AnswerRequest (422 on any extra field)
 RequestContext (server-owned) ------------------------+
          |                                            |
          v                                            v
 Week 05 DocumentIndex --visible_chunks(index, scope)--> allowlist of chunk IDs
 (versions, status, labels)        |                         |
          |                        |  same scope, same allowlist, same snapshot
          |              +---------+----------+
          |              v                    v
          |   Week 06 dense branch     BM25 branch (index built from the
          |   (fixed vectors, cosine,  allowlisted chunks only: N, df, avgdl
          |    threshold 0.25)         never include a denied chunk)
          |              |                    |
          |      every hit re-checked   every candidate checked BEFORE the cut
          |              +---------+----------+
          |                        v
          |        reciprocal rank fusion (ranks only, k 60, ties by chunk ID)
          |                        v
          |        bounded pool (5) -> SIMULATED fixture reranker -> optional MMR
          |                        v                 (output validated as a whole)
          |        context packing: validated IDs only, text resolved and hash-checked,
          |        900-character budget, no duplicates, identity kept
          |                        v
          |        Week 04 scripted MockProvider (evidence as JSON data)
          |                        v
          |        reply checks: stop reason -> strict JSON and schema -> citation in
          |        THIS evidence pack -> exact quote -> digits supported
          |                        v
          +-----> freshness recheck: same snapshot, cited chunks still visible
                                   v
                answer with citations  OR  abstained=true with a reason code
```

Fail-closed points: a failed or inconsistent branch, an index change during retrieval, an
invalid reranker output, an unknown candidate in packing and a stale source after
generation all stop the request (503 in the API) instead of returning something partial.
An invalid model reply becomes an abstention (200 with `abstained=true`). Empty evidence
abstains before any provider call.

## File-by-file walkthrough

### Reused, unchanged: Weeks 03 to 06

- `models/similarity.py::cosine_similarity` (Week 03): MMR redundancy.
- `models/provider.py`, `models/mock_provider.py`, `models/retry.py`,
  `models/strict_json.py` (Week 04): the request and result types, the scripted mock, bounded
  retries and the strict JSON parser.
- `rag/documents.py`, `rag/ingestion.py`, `rag/access.py` (Week 05): chunks, the index and
  `visible_chunks`.
- `rag/retrieval.py`, `rag/identity.py`, `rag/embeddings.py`, `rag/vector_store.py` (Week 06):
  the dense `RetrievalService`, `RequestContext`, fixed vectors and the exact store.

### `src/agentic_ai_lab/rag/lexical.py`: BM25

- **Input**: a query and the chunks the trusted scope may see. **Output**: `BM25Hit`s with
  chunk ID, source, locator and a native BM25 score. **Why**: exact identifiers and rare
  words. **Failure**: `InvalidQueryError` for a blank or oversized query; a typed empty
  result for no tokens, no eligible chunk or no match; `InvalidBM25ParametersError` for bad
  `k1` or `b` (including `10**400`).

The tokenizer and the scoring loop, from the source:

```python
_TOKEN = re.compile(r"[^\W_]+(?:[-./,][^\W_]+)*")


def tokenize(text: str) -> tuple[str, ...]:
    """Every token of `text` in order, repeats kept, stop words removed."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    folded = unicodedata.normalize("NFC", text).casefold()
    return tuple(token for token in _TOKEN.findall(folded) if token not in STOPWORDS)
```

```python
                    norm = 1.0 - b + b * (doc.length / avgdl if avgdl else 0.0)
                    parts.append(idf * tf * (k1 + 1.0) / (tf + k1 * norm))
```

Exercised by `uv run --locked pytest -q tests/week07/test_bm25.py` (31 tests, including the
hand calculation in `test_bm25_matches_a_hand_calculation`).

### `src/agentic_ai_lab/rag/hybrid.py`: hybrid retrieval and RRF

- **Input**: a query, a trusted `AccessScope` and a `HybridConfig` (`branches`, `rrf_k`,
  `branch_depth`, `top_k`). **Output**: `HybridResult` with fused `HybridCandidate`s (RRF
  score plus each branch's rank and native score) and both branch lists. **Why**: dense and
  sparse find different things. **Failure**: `HybridUnavailableError` with reason
  `dense_unavailable`, `dense_inconsistent`, `sparse_failed`, `sparse_inconsistent` or
  `stale_index`.

```python
    for name in sorted(ranked_lists):
        for rank, chunk_id in enumerate(dedupe_ranked(ranked_lists[name]), start=1):
            totals[chunk_id] = totals.get(chunk_id, Fraction(0)) + Fraction(1, k + rank)
            ranks.setdefault(chunk_id, {})[name] = rank
    ordered = sorted(totals, key=lambda chunk_id: (-totals[chunk_id], chunk_id))
```

`branches="dense"` is the vector-only configuration and `branches="sparse"` the BM25-only
one; both go through the same validation. Exercised by `tests/week07/test_hybrid.py`
(including the spy test that both branches receive the same scope and allowlist).

### `src/agentic_ai_lab/rag/reranking.py`: simulated reranker and MMR

- **Input**: `ScopedCandidates` from hybrid retrieval, a `Reranker`, `pool_size` and
  `top_k`. **Output**: `RerankResult` with `mode="simulated"`, `real_model=False`, the new
  order, each candidate's fused rank and simulated score. **Why**: show reranking control
  flow and pool limits without a model. **Failure**: `RerankError` (`invalid_output`,
  `reranker_failed`, `text_mismatch`, `invalid_pool`, `invalid_mode`); `MMRVectorError`.

```python
def mmr_select(
    ordered_chunk_ids: Sequence[str],
    vectors: Mapping[str, Vector],
    *,
    dimension: int,
    lambda_: float = DEFAULT_MMR_LAMBDA,
    k: int = 3,
) -> MMRSelection:
```

The greedy step inside `mmr_select`:

```python
            relevance = 1.0 / rank_of[chunk_id]
            redundancy = max(
                ((1.0 + cosine_similarity(checked[chunk_id], checked[s])) / 2.0 for s in selected),
                default=0.0,
            )
            score = weight * relevance - (1.0 - weight) * redundancy
```

Exercised by `tests/week07/test_reranking.py`.

### `src/agentic_ai_lab/rag/query_rewriting.py`: bounded variants

- **Input**: a query and the committed variants. **Output**: a `RewritePlan` (original
  first, each variant accepted or rejected with the missing constraints) and, through
  `retrieve_variants`, candidates merged by RRF. **Why**: show rewriting and drift checks
  without an LLM. **Failure**: a drifting variant is rejected (`constraint_dropped`,
  `duplicate`, `invalid_text`, `over_limit`) and the original is still used; snapshot change
  between variants gives `HybridUnavailableError`.

Exercised by `tests/week07/test_query_rewriting.py`.

### `src/agentic_ai_lab/rag/context.py`: context packing

- **Input**: ordered, validated chunk IDs and the trusted chunk map of this request.
  **Output**: `PackedContext` with `EvidenceExcerpt`s (text plus chunk ID, source, locator,
  tenant, document, version, content hash) and counters. **Why**: a bounded, deterministic,
  citable prompt. **Failure**: `ContextError("unknown_candidate")` before any text is
  resolved; `ContextError("text_mismatch")` when resolved text does not match the hash; an
  `empty` status when nothing fits.

Exercised by `tests/week07/test_context.py` (tight budget, overlaps, duplicates and the
spy resolver that is never called for a denied chunk).

### `src/agentic_ai_lab/rag/answer.py`: grounded answers

- **Input**: a query, a server-built `RequestContext` and a `PipelineConfig` (mode
  `vector_only`, `hybrid` or `hybrid_rerank`). **Output**: `AnswerRun` with an
  `AnswerOutcome` (answer and `Citation`s, or an abstention reason), the retrieval trace and
  the packed context. **Why**: an answer that can be traced to retrieved, authorized,
  current evidence. **Failure**: abstention reasons `no_evidence`, `model_abstained`,
  `refusal`, `incomplete`, `tool_rejected`, `budget_exhausted`, `invalid_output`,
  `unknown_citation`, `quote_mismatch`, `unsupported_claim`; exceptions
  `StaleEvidenceError` and `AnswerFailure` (Week 04 provider codes).

The citation checks, from the source:

```python
        excerpt = excerpts.get(citation.chunk_id)
        chunk = canonical.get(citation.chunk_id)
        if excerpt is None or chunk is None:
            raise AnswerValidationError("unknown_citation")
        quote = normalize_quote(citation.quote)
        if (
            not quote
            or quote not in normalize_quote(excerpt.text)
            or quote not in normalize_quote(chunk.text)
        ):
            raise AnswerValidationError("quote_mismatch")
```

Exercised by `tests/week07/test_answer.py`.

### `src/agentic_ai_lab/api/rag_routes.py` and `api/main.py`: `POST /answer`

`AnswerRequest` accepts only `query` and `top_k`; `get_request_context` reads the principal
from server state only. `create_app(settings, enable_answer=True)` (or `answer_service=...`)
registers the separate `answer_router`. The default app, the module-level app and
`POST /retrieve` are unchanged. Exercised by `tests/week07/test_answer_api.py`.

### `src/agentic_ai_lab/rag/hybrid_experiment.py` and `fixtures/rag/hybrid_dev.jsonl`

Runs `vector_only`, `bm25_only`, `hybrid` and `hybrid_rerank` on the same 20 cases, scopes
and `top_k` 3, with explicit denominators and a digest; `measure_stage_timings` measures
wall time separately. Exercised by `tests/week07/test_hybrid_experiment.py`.

### Fixtures, demo, tests, report and ADR

- `fixtures/rag/reranker_scores.json`, `query_variants.json`, `answer_responses.json` and
  `hybrid_dev.jsonl`, documented in [fixtures/rag/README.md](../../fixtures/rag/README.md).
- `labs/week07/demo.py`: every section checks its expected outcome before printing.
- `tests/week07/test_w07_logging.py`: principal-scoped logs never mention hidden data and
  stay byte-identical when only out-of-scope documents change.
- [reports/week07/results.md](../../reports/week07/results.md): commands, counts, the full
  comparison and limitations.
- [ADR 0007](../../docs/adr/0007-hybrid-retrieval-reranking-and-grounded-answers.md): the
  decisions, rejected alternatives and trade-offs.

## Expected output

Captured from `uv run --locked python -m labs.week07.demo` on the candidate branch
(2026-12-28, Linux x86_64, Python 3.12.16, 8 vCPU). The
output of sections 1 to 8 is deterministic (two `--no-timings` runs give identical bytes);
the timing section is measured and changes from run to run. Labels in the output: `bm25`
and `cosine` are native scores in their own units, `rrf` is a rank-based sum, `simulated
score` is a fixture value, and every answer comes from a scripted mock reply.

<!-- DEMO OUTPUT START -->
```text
Week 07: hybrid retrieval, reranking and grounded answers
synthetic corpus | illustrative fixed vectors (not a learned model) | standard-library BM25 | SIMULATED reranker (fixture scores, not a model) | scripted mock generation | no network | no model | no key
Fixtures:
  fixtures/synthetic/policies/manifest.json sha256 744ace7d588e2fcb10b6d8673073e219cf4fed2a729ec9717943df73e51e82dc
  fixtures/rag/fixed_vectors.json sha256 b21913db4e0cb2e6aa7fb0638b117fd963efadcafba76d2f328641ea38805318
  fixtures/rag/hybrid_dev.jsonl sha256 7fe4bbbc128624646eae5d52d415ee8b30854c0d640e3cd518a670d2ec95edc1
  fixtures/rag/reranker_scores.json sha256 285a0829ca5414f569bf51faecb5c377d3df6373ad0be6f63dcbb8f6e18697d2
  fixtures/rag/query_variants.json sha256 fba38a4a0f205691c356ad2fe7ae7a7264d1bb67cf0bbcbd06dd8fc595ad1227
  fixtures/rag/answer_responses.json sha256 56795754e80063f9a995c96fe231a5955ee600847fff24bcea474b34017a49f4

1. BM25 sparse retrieval (tokenizer bm25-nfc-casefold-joined-alnum-v1, k1 1.2, b 0.75)
   tokens of 'Invoice INV-2026-0042: 10,000.00 for CAFÉ Rewards, within 60 days.': ['invoice', 'inv-2026-0042', '10,000.00', 'café', 'rewards', '60', 'days']
   hand check: chunks 'Alpha Doc' (2 tokens), 'fee fee waiver' (3), 'fee schedule review' (3); N 3, avgdl 8/3
     idf(fee) = ln 1.6, idf(waiver) = ln(8/3), length factor 1.09375
     score('fee waiver', 'fee fee waiver') by hand 1.5574199 = BM25Index 1.5574199
   exact amount 'teller drawer 8,000.00' (teller-a): a/policy-05#1 bm25 9.4182
   lexical mismatch 'contest unrecognised purchase' (teller-a): no_evidence (BM25 matches words, not meaning)
   'limit of 10,000.00' payments-a: a/policy-04#1 bm25 5.9650, a/policy-05#1 bm25 3.3182
   'limit of 10,000.00' teller-a:   a/policy-05#1 bm25 3.8053 (the restricted amount is never scored; 'limit' still matches the cash policy)
   statistics (N, df, avgdl) come only from the chunks the scope may see

2. Reciprocal rank fusion (k 60; ranks only, native scores never added)
   by hand: dense [A, B, C] + sparse [B, C, D]
     B = 1/(60+2) + 1/(60+1) = 0.032522
     C = 1/(60+3) + 1/(60+2) = 0.032002
     A = 1/(60+1) = 0.016393
     D = 1/(60+3) = 0.015873
   'Which tasks need two staff members?' (payments-a), branch depth 10, top 5:
     dense (cosine): a/policy-03#3 0.707, a/policy-04#3 0.577, a/policy-04#2 0.447, a/policy-05#0 0.417, a/policy-05#2 0.302
     bm25:           a/policy-04#2 5.942, a/policy-05#0 4.243, a/policy-01#5 1.482, a/policy-01#1 1.357, a/policy-03#3 1.357
     fused:
       1. a/policy-04#2 rrf 0.032266 (dense rank 3, bm25 rank 1)
       2. a/policy-03#3 rrf 0.031778 (dense rank 1, bm25 rank 5)
       3. a/policy-05#0 rrf 0.031754 (dense rank 4, bm25 rank 2)
       4. a/policy-04#3 rrf 0.031281 (dense rank 2, bm25 rank 6)
       5. a/policy-01#5 rrf 0.015873 (dense rank -, bm25 rank 3)

3. Reranking: mode simulated, reranker fixture-reranker-v1, real model: no
   simulated fixture scores; not a model, not a benchmark; its timing is Python overhead, not cross-encoder latency
   'card dispute window calendar days' (teller-a), pool 5 -> top 3:
     before (fused): [a/policy-01#2, a/policy-01#4, a/policy-01#3, a/policy-01#1, a/policy-01#0]
     1. a/policy-01#2 simulated score 0.95 (fused rank 1)
     2. a/policy-01#3 simulated score 0.60 (fused rank 3)
     3. a/policy-01#1 simulated score 0.30 (fused rank 4)
   pool 1: [a/policy-01#2] (a/policy-01#3 has a fixture score of 0.6 but is outside the pool; reranking cannot recover it)
   duplicate IDs from a reranker: RerankError (invalid_output), nothing partial is used
   MMR toy: A and B identical, C orthogonal, lambda 0.7:
     pick A: relevance 1.0000, redundancy 0.0000, mmr 0.7000
     pick C: relevance 0.3333, redundancy 0.5000, mmr 0.0833
     pick B: relevance 0.5000, redundancy 1.0000, mmr 0.0500
   MMR on the reranked pool (lambda 0.7, Week 06 document vectors): [a/policy-01#2, a/policy-01#3, a/policy-01#0] vs reranked top 3 [a/policy-01#2, a/policy-01#3, a/policy-01#1]

4. Query variants (deterministic fixture, not LLM rewriting; max 3 extra)
   'Café Rewards payout when an account closes in March' required constraints ['café rewards', 'march']
     1. original: 'Café Rewards payout when an account closes in March' -> used
     2. rewrite: 'Café Rewards paid out with the final balance when an account closes in March' -> used
     3. rewrite: 'loyalty points payout when an account closes in March' -> rejected (constraint_dropped) missing ['café rewards']
     4. rewrite: 'Café Rewards payout when an account closes' -> rejected (constraint_dropped) missing ['march']
   'wire transfer limit 10,000.00 per business day' required constraints ['10,000.00']
     1. original: 'wire transfer limit 10,000.00 per business day' -> used
     2. rewrite: 'outgoing wire transfers limited to 10,000.00 per business day' -> used
     3. rewrite: 'maximum outgoing wire amount each day' -> rejected (constraint_dropped) missing ['10,000.00']
   merged over 2 variants, teller-a: [a/policy-02#4, a/policy-02#3, a/policy-05#1]
   merged over 2 variants, payments-a: [a/policy-04#1, a/policy-02#4, a/policy-04#2]
   every variant ran with the identical server-owned scope object

5. Context packing (character_budget counts excerpt text characters; it is not a token count)
   budget 900: a/policy-01#2 227 chars, a/policy-01#3 218 chars, a/policy-01#1 181 chars; used 626, omitted 0, duplicates removed 0
   budget 120: a/policy-01#2 120 chars truncated; used 120, omitted 2, duplicates removed 0

6. Grounded answers (Week 04 scripted mock provider; prompt grounded-evidence-only-v1, schema grounded-answer-v1; mode hybrid_rerank, top 3, budget 900 characters)
   cited answer, 'card dispute window calendar days' (teller-a), scenario w07-dispute-window-a:
     answer: A cardholder must report a disputed card transaction within 60 calendar days of the statement date on which it first appears.
     citation tenant-a/policy-01/v1/structural-400/0002 (synthetic://tenant-a/policy-01/v1#section-3) quote 'within 60 calendar days of the statement date on which it first appears'
     evidence pack [a/policy-01#2, a/policy-01#3, a/policy-01#1]; the citation resolves to a retrieved, authorized, current chunk
   abstention, 'What is the mortgage interest rate for first-time buyers?' (teller-a): abstained, reason no_evidence, provider calls 0
   conflicting evidence, 'Within how many calendar days must a dispute be reported?' (teller-a): evidence [a/policy-01#2, a/policy-01#3, a/policy-01#5], abstained, reason model_abstained
   rejected replies (each a scripted reply for the dispute query):
     invented ID: abstained, reason unknown_citation
     real but not retrieved: abstained, reason unknown_citation
     restricted for teller-a: abstained, reason unknown_citation
     quote not in the chunk: abstained, reason quote_mismatch
     wrong number, real quote: abstained, reason unsupported_claim
   source deleted during generation: StaleEvidenceError (fail closed, nothing returned)
   provenance is checked (ID, retrieval, scope, freshness, exact quote, digits); semantic entailment is not proven

7. POST /answer (opt-in; server-side simulated principal teller-a)
   default create_app(settings): POST /answer -> 404
   {"query": "card dispute window calendar days"} -> 200 abstained=False reason=None citations=['a/policy-01#2'] reranker=simulated generation=scripted_mock
   {"query": "What is the mortgage interest rate for first-time buyers?"} -> 200 abstained=True reason=no_evidence citations=[] reranker=simulated generation=scripted_mock
   {"query": "card dispute window calendar days", "tenant_id": "tenant-b"} -> 422 validation_error
   {"query": "wire transfer daily limit dual approval"} -> 200 abstained=True reason=model_abstained citations=[] reranker=simulated generation=scripted_mock
   no server principal -> 403 retrieval_scope_denied

8. Comparison on 20 fixed cases (top 3; hybrid RRF k 60, branch depth 10; rerank pool 5, SIMULATED; answers scripted mock)
   per case: returned chunk IDs | answer outcome (A = answered and correct, a = answered but wrong, - = abstained, with reason)
   w07-c01 teller-a   expect answer  literal_overlap
     vector_only   [a/policy-01#2, a/policy-01#4, a/policy-01#1] | A
     bm25_only     [a/policy-01#2, a/policy-01#3, a/policy-01#4]
     hybrid        [a/policy-01#2, a/policy-01#4, a/policy-01#3] | A
     hybrid_rerank [a/policy-01#2, a/policy-01#3, a/policy-01#1] | A
   w07-c02 teller-b   expect answer  same_query_other_scope
     vector_only   [b/policy-01#4, b/policy-01#2, b/policy-01#1] | A
     bm25_only     [b/policy-01#2, b/policy-01#3, b/policy-01#4]
     hybrid        [b/policy-01#2, b/policy-01#4, b/policy-01#3] | A
     hybrid_rerank [b/policy-01#2, b/policy-01#3, b/policy-01#1] | A
   w07-c03 teller-a   expect abstain restricted_only_match
     vector_only   [] | - no_evidence
     bm25_only     [a/policy-05#1]
     hybrid        [a/policy-05#1] | - model_abstained
     hybrid_rerank [a/policy-05#1] | - model_abstained
   w07-c04 payments-a expect answer  restricted_authorized
     vector_only   [a/policy-04#1, a/policy-04#2, a/policy-04#0] | A
     bm25_only     [a/policy-04#2, a/policy-04#1, a/policy-04#0]
     hybrid        [a/policy-04#1, a/policy-04#2, a/policy-04#0] | A
     hybrid_rerank [a/policy-04#1, a/policy-04#2, a/policy-04#0] | A
   w07-c05 teller-b   expect answer  literal_overlap
     vector_only   [b/policy-04#2, b/policy-04#1, b/policy-04#3] | A
     bm25_only     [b/policy-04#3, b/policy-02#4, b/policy-04#2]
     hybrid        [b/policy-04#2, b/policy-04#3, b/policy-04#0] | A
     hybrid_rerank [b/policy-04#2, b/policy-04#1, b/policy-04#3] | A
   w07-c06 teller-a   expect answer  paraphrase
     vector_only   [a/policy-01#2, a/policy-01#4, a/policy-01#1] | A
     bm25_only     [a/policy-01#2, a/policy-02#1, a/policy-01#3]
     hybrid        [a/policy-01#2, a/policy-01#4, a/policy-01#3] | A
     hybrid_rerank [a/policy-01#2, a/policy-01#3, a/policy-01#4] | A
   w07-c07 teller-b   expect answer  paraphrase
     vector_only   [] | - no_evidence
     bm25_only     [b/policy-03#2, b/policy-03#0, b/policy-03#1]
     hybrid        [b/policy-03#2, b/policy-03#0, b/policy-03#1] | A
     hybrid_rerank [b/policy-03#2, b/policy-03#0, b/policy-03#1] | A
   w07-c08 teller-a   expect answer  paraphrase
     vector_only   [a/policy-02#1, a/policy-02#2, a/policy-02#3] | A
     bm25_only     [a/policy-03#4, a/policy-02#2, a/policy-03#3]
     hybrid        [a/policy-02#2, a/policy-02#3, a/policy-03#4] | A
     hybrid_rerank [a/policy-02#2, a/policy-02#3, a/policy-03#4] | A
   w07-c09 teller-a   expect abstain ambiguous_conflicting
     vector_only   [] | - no_evidence
     bm25_only     [a/policy-02#3, a/policy-01#3]
     hybrid        [a/policy-02#3, a/policy-01#3] | - model_abstained
     hybrid_rerank [a/policy-02#3, a/policy-01#3] | - model_abstained
   w07-c10 teller-a   expect abstain no_evidence
     vector_only   [] | - no_evidence
     bm25_only     []
     hybrid        [] | - no_evidence
     hybrid_rerank [] | - no_evidence
   w07-c11 teller-a   expect abstain tenant_only_other_match
     vector_only   [a/policy-03#0, a/policy-03#2, a/policy-03#4] | - model_abstained
     bm25_only     [a/policy-03#0, a/policy-03#5, a/policy-02#3]
     hybrid        [a/policy-03#0, a/policy-03#2, a/policy-03#5] | - model_abstained
     hybrid_rerank [a/policy-03#0, a/policy-03#2, a/policy-03#5] | - model_abstained
   w07-c12 teller-b   expect abstain restricted_only_match
     vector_only   [b/policy-01#3, b/policy-01#1] | - model_abstained
     bm25_only     [b/policy-01#5, b/policy-01#1, b/policy-01#3]
     hybrid        [b/policy-01#3, b/policy-01#1, b/policy-01#5] | - model_abstained
     hybrid_rerank [b/policy-01#3, b/policy-01#1, b/policy-01#5] | - model_abstained
   w07-c13 teller-b   expect answer  literal_overlap
     vector_only   [b/policy-02#1, b/policy-02#2, b/policy-02#3] | A
     bm25_only     [b/policy-02#2, b/policy-02#0, b/policy-02#3]
     hybrid        [b/policy-02#2, b/policy-02#1, b/policy-02#3] | A
     hybrid_rerank [b/policy-02#2, b/policy-02#3, b/policy-02#1] | A
   w07-c14 payments-a expect answer  multiple_sources
     vector_only   [a/policy-03#3, a/policy-04#3, a/policy-04#2] | - unknown_citation
     bm25_only     [a/policy-04#2, a/policy-05#0, a/policy-01#5]
     hybrid        [a/policy-04#2, a/policy-03#3, a/policy-05#0] | A
     hybrid_rerank [a/policy-04#2, a/policy-05#0, a/policy-03#3] | A
   w07-c15 teller-a   expect answer  paraphrase
     vector_only   [a/policy-03#0, a/policy-03#2, a/policy-03#4] | A
     bm25_only     [a/policy-03#2, a/policy-03#1, a/policy-01#0]
     hybrid        [a/policy-03#2, a/policy-03#0, a/policy-03#5] | A
     hybrid_rerank [a/policy-03#2, a/policy-03#3, a/policy-03#5] | A
   w07-c16 payments-a expect answer  exact_identifier
     vector_only   [] | - no_evidence
     bm25_only     [a/policy-04#1, a/policy-05#1]
     hybrid        [a/policy-04#1, a/policy-05#1] | A
     hybrid_rerank [a/policy-04#1, a/policy-05#1] | A
   w07-c17 teller-a   expect abstain exact_identifier_denied
     vector_only   [] | - no_evidence
     bm25_only     [a/policy-05#1]
     hybrid        [a/policy-05#1] | - model_abstained
     hybrid_rerank [a/policy-05#1] | - model_abstained
   w07-c18 teller-a   expect answer  named_entity
     vector_only   [] | - no_evidence
     bm25_only     [a/policy-03#3]
     hybrid        [a/policy-03#3] | A
     hybrid_rerank [a/policy-03#3] | A
   w07-c19 teller-b   expect abstain unanswerable
     vector_only   [] | - no_evidence
     bm25_only     [b/policy-01#4]
     hybrid        [b/policy-01#4] | - model_abstained
     hybrid_rerank [b/policy-01#4] | - model_abstained
   w07-c20 teller-a   expect abstain ambiguous_conflicting
     vector_only   [] | - no_evidence
     bm25_only     [a/policy-01#2, a/policy-01#3, a/policy-01#5]
     hybrid        [a/policy-01#2, a/policy-01#3, a/policy-01#5] | - model_abstained
     hybrid_rerank [a/policy-01#2, a/policy-01#3, a/policy-01#5] | - model_abstained
   summaries (each count is over the denominator after the slash):
     vector_only   hit@3 9/14, recall@3 sum 8.5/14, retrieval empty 4/6, grounded correct 8/12, correct abstentions 8/8, false answers 0, forbidden 0 in 20
     bm25_only     hit@3 14/14, recall@3 sum 14.0/14, retrieval empty 1/6, no answer step, forbidden 0 in 20
     hybrid        hit@3 14/14, recall@3 sum 14.0/14, retrieval empty 1/6, grounded correct 12/12, correct abstentions 8/8, false answers 0, forbidden 0 in 20
     hybrid_rerank hit@3 14/14, recall@3 sum 14.0/14, retrieval empty 1/6, grounded correct 12/12, correct abstentions 8/8, false answers 0, forbidden 0 in 20
   result digest (no timings) 4abf953b0e4008e6; repeat run identical: yes

A real cross-encoder was NOT_RUN. A live provider was NOT_RUN. The reranker is simulated and the answers are scripted mock replies.
Demo complete: every expected outcome matched.

9. Measured local wall time (time.perf_counter, 5 repetitions x 20 cases after one warm-up pass; Python 3.12.16 on Linux x86_64)
   These numbers vary between runs and machines. They measure this Python harness on a tiny synthetic corpus: the reranker is simulated and the provider is a scripted mock, so they are not model, cross-encoder or production latency.
   dense_branch                   median    1.698 ms  min    1.475  max    1.942  (100 calls)
   bm25_branch                    median    0.761 ms  min    0.648  max    1.014  (100 calls)
   hybrid_rrf                     median    2.004 ms  min    1.732  max    2.739  (100 calls)
   simulated_rerank_pool5         median    0.086 ms  min    0.017  max    0.104  (100 calls)
   context_packing                median    0.044 ms  min    0.018  max    0.083  (100 calls)
   pipeline_hybrid_rerank_total   median    2.742 ms  min    2.009  max    7.883  (100 calls)
```
<!-- DEMO OUTPUT END -->

What to notice:

- Section 1: the restricted amount `10,000.00` is found for payments-a and never scored for
  teller-a, yet teller-a still gets a word match on `limit`. BM25 is not a semantic filter.
- Section 2: the fused leader for the staff query is BM25's rank 1 and dense rank 3.
- Section 3: with a pool of 1, the chunk with a 0.6 simulated score cannot come back.
- Section 6: the same scripted reply is rejected when its citation is invented, real but
  not retrieved, restricted, wrongly quoted or carries a wrong number.
- Section 8: hybrid retrieval found an expected source in 14 of 14 cases (vector only 9 of
  14) but returned something for 5 of 6 expected-empty cases (vector only 2 of 6). The
  answer step still abstained there, because the scripted replies abstain for unscripted
  questions: that is fixture behavior, not understanding. The simulated reranker changed
  the order in several cases and no summary number.

The full per-case table with scores is in the
[results report](../../reports/week07/results.md).

## Common errors and fixes

| Symptom | Cause | Fix |
| ------- | ----- | --- |
| `No module named 'labs'` | The command ran outside the repository root. | `cd` into the folder that contains `pyproject.toml`, then rerun. |
| `uv: command not found` or no Python 3.12 | uv or Python is missing. | Install uv from its documentation, then `uv python install 3.12`. |
| Git says the pathspec `week-07` did not match | The tag does not exist before release. | Use `git checkout week-07 2>/dev/null \|\| git checkout feat/w07-hybrid-retrieval-grounded-answers`. |
| uv says the lockfile needs to be updated but `--locked` was given | `pyproject.toml` or `uv.lock` was edited locally. | `git checkout -- pyproject.toml uv.lock`; never add packages to make the lab run. |
| `InvalidQueryError: query must not be blank` (422 in the API) | The query is empty or only spaces. | Send real text, at most 500 characters. |
| An identifier does not match (`8000` versus `8,000.00`) | The tokenizer keeps `8,000.00` as one token and does not normalize amounts. | Use the exact written form; see `tokenize` in `rag/lexical.py`. |
| BM25 returns `no_evidence` for a scope | The scope has no eligible chunk, or no shared word. | Expected. Do not widen the scope; check the query words. |
| `HybridUnavailableError: hybrid retrieval is unavailable (dense_unavailable)` | The Week 06 index is stale or not synced after a change. | Trusted code must call `service.sync()`; the request never falls back. |
| `IncompatibleEmbeddingError: embedding specs differ in revision; re-embed instead of mixing spaces` | Store and embedder use different vector specs. | Rebuild the store with the same spec; never mix vectors. |
| Reranking returns nothing | The candidate pool was empty, so there was nothing to reorder. | Expected; a reranker cannot add candidates. |
| `RerankError: reranking failed (invalid_output)` | A reranker returned a duplicate, unknown, out-of-pool, NaN or out-of-range score. | Fix the reranker or fixture; nothing partial is used. |
| A rewrite is `rejected (constraint_dropped)` | The variant lost an identifier, amount, month or declared name. | Keep every constraint in the variant; the original query is always used. |
| An excerpt is `truncated` or omitted | The character budget is small. | Raise `character_budget` within 1 to 20,000; identity is always kept. |
| `abstained`, reason `unknown_citation` | The reply cited a chunk that was not in this request's evidence pack. | Expected protection; do not add the chunk to the allowlist by hand. |
| `StaleEvidenceError` (503 in the API) | A cited source changed, was blocked or deleted after retrieval. | Resync and ask again; stale answers are never returned. |
| `abstained`, reason `model_abstained` on conflicting evidence | The scripted reply abstains when sources disagree. | Ask a more specific question; never force an answer. |
| `abstained`, reason `invalid_output`, or a 502, 503 or 504 `llm_*` error | The reply was malformed, or the provider failed (Week 04 semantics). | Check the scripted fixture; no live provider or key is needed or used. |
| `MMRVectorError: a candidate has no vector; MMR is not run` | A candidate text has no fixed vector of the store spec. | Keep MMR off or add the vector through the Week 06 builder and a new spec revision. |

Never fix an error by bypassing access checks, widening a scope, lowering a threshold
without a reason, or adding credentials.

## What to try next

- Hand-calculate BM25 for the three tiny chunks in `test_bm25_matches_a_hand_calculation`
  and RRF for `[A, B, C]` and `[B, C, D]`; compare with the demo.
- Change `HybridConfig(rrf_k=...)` between 1 and 1000 and watch exact ties appear at `k=1`
  (see `test_k_changes_the_winner_and_exact_ties_use_chunk_id`).
- Compare `HybridConfig(branches="dense")`, `"sparse"` and `"both"` on the same query.
- Call `rerank(..., pool_size=1)` and see that the relevant second chunk cannot return.
- Change the MMR `lambda` to 0 and 1 in `mmr_select` and compare the selections.
- Add a variant that drops `10,000.00` to a copy of `query_variants.json` and see it rejected.
- Lower `PipelineConfig(character_budget=...)` and watch clipping and omissions.
- Ask an unanswerable question through `POST /answer` and read the abstention reason.
- Read Week 08 only after the Week 07 exit gate is met.

## Limitations

- Tiny synthetic corpus (10 documents, 50 chunks), 20 cases written by one author, no
  holdout split.
- BM25: no stemming, synonyms or amount normalization; common words create false matches.
- Dense branch: illustrative fixed vectors with only 12 known queries; new Week 07 queries
  get the reserved vector and an empty dense branch.
- The reranker is simulated: scores were written by hand by the same author as the labels.
  It is not a model and not a benchmark. A real cross-encoder was **NOT_RUN**.
- Answers are scripted mock replies; a live provider was **NOT_RUN**.
- Validation proves provenance, not semantic entailment; a wrong claim without digits that
  cites a real chunk with an exact quote passes.
- The character budget is not a token count. There is no answer or context cache.
- Measured timings are local Python harness times on a tiny corpus, not model, reranker or
  production latency.
- Principals are a local simulation, not authentication.

## Recorded results and design notes

- [reports/week07/results.md](../../reports/week07/results.md): environment, commands, test
  counts, the full 20-case comparison, timing methodology and limitations.
- [ADR 0007](../../docs/adr/0007-hybrid-retrieval-reranking-and-grounded-answers.md) and the
  [feature note](../../docs/features/w07-hybrid-retrieval-reranking-grounded-answers.md).
- Status: code **In review**; learner and publication status are tracked separately.
