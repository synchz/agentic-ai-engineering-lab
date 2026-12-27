# W07: Hybrid retrieval, reranking and grounded answers

Status: **In review**. Week 07 is not released: no `week-07` tag or release exists, and this
note describes the implementation on the branch `feat/w07-hybrid-retrieval-grounded-answers`.

## Requirement

Answer questions about the Week 05 synthetic policies with evidence that was actually
retrieved for the trusted principal, or abstain. Combine the released Week 06 dense
retrieval with a transparent BM25 sparse retriever, fuse the two rankings by reciprocal rank
fusion, optionally reorder a bounded candidate pool with a reranker, pack authorized
evidence into a bounded context, and generate a structured answer through the existing
Week 04 scripted mock provider. Every citation must resolve to a retrieved, currently
authorized source with an exact quote. The application stays the authority for identity,
tenant permissions, current versions and source resolution. The default path must be
offline, deterministic and free of new dependencies, models and keys.

## Use cases

- A trusted server, configured for one simulated principal, answers `POST /answer` with an
  answer and validated citations, or an explicit abstention with a reason code.
- A learner searches for an exact amount (`10,000.00`, `8,000.00`) or a named scheme
  (`Café Rewards`) that fixed vectors cannot represent, and BM25 finds it inside the scope.
- A learner fuses dense and BM25 rankings by hand and checks the result against the code.
- A learner reorders a candidate pool with the simulated reranker, shrinks the pool and sees
  that reranking cannot recover a missing source, and changes the MMR lambda.
- A learner tries a rewrite that drops an identifier or a month and sees it rejected.
- A learner compares vector-only, BM25-only, hybrid and simulated-rerank configurations on
  the same 20 cases, scopes and `top_k`, including cases where hybrid is worse.

## Acceptance criteria

- BM25 agrees with a hand calculation (within 1e-9), keeps exact identifiers whole, records
  a lexical mismatch as an empty result, returns typed empty results for blank, stop-word
  only, empty-scope and no-match queries, orders ties by chunk ID, and uses only the
  statistics of the chunks the scope may see (scores unchanged when hidden documents change;
  denied text never tokenized).
- RRF matches hand-calculated values, counts repeats inside one list once, gives a missing
  item zero, breaks exact ties by chunk ID, never mixes raw scores (scaling BM25 scores by
  1000 changes no fused rank), handles empty branches, and repeats identically.
- Both branches receive the same scope and the same allowlist; a failed, unsynced or
  inconsistent branch, an index change between branches and any invalid candidate (out of
  scope, duplicate, altered, NaN, infinite, zero, negative, bool or an integer too large for
  a float) fail closed before any cut, with no text resolved.
- The fake reranker is labeled `simulated`, reorders only its bounded pool, is repeatable,
  rejects invalid output as a whole and cannot add a source; MMR shows a relevance and
  diversity trade-off with deterministic ties and fails closed on a missing or invalid vector.
- The original query is always used; rewrites that drop a required identifier, month or
  declared phrase are rejected; every variant runs with the identical trusted scope.
- Packed context stays within its character budget, keeps citation identity and order,
  removes repeats and overlaps, clips only before whitespace, and never resolves text for a
  candidate outside the validated set.
- A valid answer cites only chunks of its evidence pack with exact quotes; invented,
  unretrieved, other-tenant, restricted, wrong-quote and wrong-number citations abstain;
  empty evidence abstains without a provider call; refusal, incomplete, tool and malformed
  replies abstain; provider errors keep the Week 04 codes; a source changed after retrieval
  fails closed.
- `POST /answer` is opt-in, strict (only `query` and `top_k`), uses only the server-side
  principal, and maps errors to the existing envelopes; the default app, the module-level
  app, `POST /retrieve` and the Week 02 OpenAPI paths are unchanged.
- The 20-case comparison runs every configuration on identical inputs with explicit
  denominators, zero forbidden results and a reproducible digest.
- No principal-scoped log line carries hidden counts, names or statistics.
- Weeks 01 to 06 tests and demos still pass.

## What was implemented

- `src/agentic_ai_lab/rag/lexical.py`: tokenizer `bm25-nfc-casefold-joined-alnum-v1`,
  `BM25Parameters` (`k1` 1.2, `b` 0.75, validated), immutable `BM25Index`, the
  `SparseRetriever` protocol, `BM25Retriever` (a fresh scope-local index per search),
  `BM25Hit`, `BM25Result` and `bm25_search`.
- `src/agentic_ai_lab/rag/hybrid.py`: `reciprocal_rank_fusion` (exact fractions),
  `HybridConfig` (`branches`, `rrf_k` 60, `branch_depth` 10, `top_k` 3), `HybridRetriever`
  with dense and sparse validation, `HybridCandidate`, `HybridResult`, `ScopedCandidates`
  and `HybridUnavailableError`.
- `src/agentic_ai_lab/rag/reranking.py`: the `Reranker` protocol, `FixtureReranker` (mode
  `simulated`), `rerank` with pool and output validation, `mmr_select`,
  `document_vectors`, `RerankError` and `MMRVectorError`.
- `src/agentic_ai_lab/rag/query_rewriting.py`: `required_constraints`, `plan_variants`,
  `FixtureRewriter` (at most 3 extra variants) and `retrieve_variants` (RRF merge).
- `src/agentic_ai_lab/rag/context.py`: `pack_context` (default budget 900 characters, at
  most 5 excerpts, clip only before whitespace with at least 60 characters),
  `EvidenceExcerpt`, `PackedContext` and `ContextError`.
- `src/agentic_ai_lab/rag/answer.py`: `build_answer_prompt` (`grounded-evidence-only-v1`),
  `GroundedAnswerReply` (`grounded-answer-v1`), `validate_reply`, `generate_answer` (Week 04
  `call_with_retry`), `AnswerScripts`, `PipelineConfig` (`hybrid_rerank` by default, pool 5),
  `GroundedAnswerService`, `AnswerOutcome`, `StaleEvidenceError` and `AnswerFailure`.
- `src/agentic_ai_lab/rag/hybrid_experiment.py`: `HybridCase`, `run_hybrid_comparison`
  over four configurations and `measure_stage_timings`.
- `src/agentic_ai_lab/api/rag_routes.py` and `api/main.py`: the opt-in `answer_router` with
  `POST /answer`, `AnswerRequest`, `AnswerData` and `create_app(enable_answer=...,
  answer_service=...)`.
- Fixtures: `fixtures/rag/hybrid_dev.jsonl` (20 cases), `reranker_scores.json` (39 simulated
  pair scores), `query_variants.json` (3 entries) and `answer_responses.json` (14 scripted
  scenarios), documented in `fixtures/rag/README.md`.
- `labs/week07/demo.py`, `labs/week07/README.md`, `reports/week07/results.md` and
  [ADR 0007](../adr/0007-hybrid-retrieval-reranking-and-grounded-answers.md).
- No dependency, lockfile or CI change. No answer, context or prompt cache.

## Out of scope and known limits

- No real cross-encoder, no hosted or live model and no model download: **NOT_RUN**. The
  reranker is simulated and its timings measure Python overhead only.
- Answers are scripted mock replies chosen by server principal and normalized query; they
  do not read the prompt and are not model output. Unscripted questions abstain by default.
- Citation, quote, digit and freshness checks prove provenance, not semantic entailment. A
  wrong claim without digits that cites a real retrieved chunk with an exact quote passes.
- BM25 has no stemming or synonyms; common words create false matches (for example `limit`
  for teller-a in `w07-c17`). Hybrid retrieval returned something for 5 of 6 expected-empty
  cases, against 2 of 6 for vector only.
- The fixed vectors are illustrative and only 12 queries have vectors, so the dense branch
  is empty for most new Week 07 queries.
- Character budgets approximate prompt size; they are not token counts.
- The freshness recheck fails closed on any index change after retrieval.
- Principals are a local simulation, not production authentication. The corpus and labels
  are tiny, synthetic and written by one author; there is no holdout set and no claim of
  retrieval quality, model quality or production latency.

## Tests and evidence

- `tests/week07/`: `test_bm25.py`, `test_hybrid.py`, `test_reranking.py`,
  `test_query_rewriting.py`, `test_context.py`, `test_answer.py`, `test_answer_api.py`,
  `test_hybrid_experiment.py`, `test_w07_logging.py` and `test_week07_demo.py`. Every test
  blocks Python-level network connections and removes any provider key from the
  environment.
- Commands, counts, the per-case comparison, timing methodology and limits are recorded in
  [reports/week07/results.md](../../reports/week07/results.md). That file is the source of
  the observed numbers; this note repeats none it does not also show.
- Code status: **In review**. Learner status and publication status are tracked separately
  and are not implied by this note.

## Follow-ups

- Review the pull request at its exact head; release and tag only after approval.
- Week 08 evaluation: reuse the comparison harness and its denominators, add holdout cases
  and a second annotator.
- Optional, with a separate approval: a pinned, licensed local cross-encoder behind the
  `Reranker` protocol with offline evidence, and a live provider run labeled as such.
- Consider a lexical normalizer for amounts written without separators and an evaluation of
  the false-match rate of the BM25 branch on expected-empty cases.
