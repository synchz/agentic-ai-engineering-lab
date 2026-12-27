# RAG flow and the evaluation boundary

This note describes the end-to-end retrieval-augmented generation (RAG) flow built in Weeks 05
to 07 and the Week 08 evaluation around it. It is the first architecture note in this folder;
the earlier context lives in ADRs [0005](../adr/0005-manifest-bound-document-ids-and-structural-chunking.md),
[0006](../adr/0006-offline-first-vector-retrieval-and-access-filtering.md),
[0007](../adr/0007-hybrid-retrieval-reranking-and-grounded-answers.md) and
[0008](../adr/0008-rag-evaluation-dataset-and-release-gate.md). Everything runs offline on
synthetic data.

## The serving flow (Weeks 05 to 07)

```text
 Week 05  manifest.json (+ trusted updates) --> DocumentIndex
          Document / Chunk: tenant, document, version, chunk ID, content hash, access label
                                   |
 Week 06  server config --> principal ID --> SIMULATED_PRINCIPALS --> RequestContext(AccessScope)
          (never from a request body, a document or a model reply)
                                   |
                     visible_chunks(index, scope)   <-- the access boundary:
                     tenant, label, active, current      everything below sees only this set
                                   |
             +---------------------+---------------------+
             |                                           |
   dense branch (Week 06)                      sparse branch (Week 07)
   fixed vectors, cosine >= 0.25,              scope-local BM25 (statistics from
   store filters before scoring                the allowlist only)
             |                                           |
             +------------- RRF (ranks only) ------------+
                                   |
             simulated rerank of a bounded pool (optional), MMR (optional)
                                   |
             top k chunks --> pack_context (character budget, identity kept)
                                   |
             Week 04 provider (scripted MockProvider) --> strict JSON reply
                                   |
             validate_reply: citation in this evidence pack, exact quote,
             digits quoted; freshness recheck of snapshot and cited chunks
                                   |
             AnswerOutcome: answer + citations, or abstention with a reason
```

Properties that the evaluation relies on:

- Identity, permissions, current versions and source resolution belong to the application.
  The scope is built on the server and passed unchanged to both branches.
- Filtering happens before any candidate is scored, so a denied chunk is never scored,
  reranked, packed, cited, serialized or logged.
- Every stage fails closed: a stale index, an inconsistent branch, a bad reranker output, an
  unknown candidate or a changed source makes the request unavailable instead of partial.
- An answer leaves the pipeline only with validated citations; otherwise it abstains.
  Validation proves provenance, not semantic entailment.

## The evaluation flow (Week 08)

```text
 fixtures/rag/eval_v1.jsonl (30 labeled cases)    eval_v1_manifest.json (frozen holdout)
                 |                                              |
   load_dataset: strict JSONL --> validate_dataset against the corpus and the principal
   directory (sources current and visible, facts in sources, no out-of-scope identifier,
   groups, split) --> verify_frozen (dataset, holdout membership and digest, corpus)
                 |
   EvaluationHarness.run(split, config)        <-- baseline and candidate, same inputs
     for each case:                                RunFingerprint records them all
       RequestContext from the server directory (the case only names a fixture key)
       GroundedAnswerService.answer(query, context, config)   <-- the serving flow above
       repeat select() must reproduce the selection
       capture the case's log records
     ----------------------------------------------------------  the evaluation boundary
       exposure count: returned, pool, packed and cited chunks outside the scope
       leak scan: rows and log records naming out-of-scope documents or hidden counts
       retrieval metrics (source level, k 3): recall, precision, RR, hit, nDCG
         expected-empty cases --> abstention cohort, never a retrieval denominator
       answer checks: citation re-validation, abstention, exact facts, verdict
       failure taxonomy (13 categories, pipeline order)
                 |
   EvaluationRun (safe rows, summary with numerators and denominators, digest)
   RunTimings (measured local wall time, outside the digest)
                 |
   evaluate_gate(baseline, candidate, eval_gate_v1.json, manifest)
     hard invariants on both runs --> non-regression on the frozen holdout --> pass or fail
```

**Where the evaluation boundary sits.** The evaluator sits outside the serving pipeline and
cannot widen it. It calls the released `GroundedAnswerService` with the same server-built
`RequestContext` a real request would get, and it reads only what the pipeline returns: IDs,
traces, the packed context and the validated outcome. It never loads unrestricted corpus text
for a case, and it never re-implements access logic for retrieval. Its own uses of the
corpus are trusted evaluation code: validating labels, computing the visible set it checks
exposure against, and re-validating citations. A finding of exposure or a leak is a hard
gate failure, never a metric trade-off.

**What leaves the evaluator.** Rows hold IDs that the case's principal may see, labels,
counts and verdicts; no chunk text, answer text or quote. The demo writes them to the ignored
`eval-runs/week08/` directory and prints a safe summary. The gate output names cases and
checks only. The corpus fingerprint is a trusted run attribute and is never written into a
principal-scoped record.

**Development and holdout.** The development split (21 cases) is for iteration and probes.
The frozen holdout (9 cases) runs once per configuration for the gate. Any later tuning
uses development data, and a new candidate needs a new dataset version to be judged on an
unseen holdout.

## Known limits

Small synthetic corpus and dataset, one author, illustrative fixed vectors, a simulated
reranker, scripted mock generation, local simulated principals, source-level metrics that can
hide chunk-level ranking, and provenance checks that do not prove entailment. No model judge
runs. See the [Week 08 results](../../reports/week08/results.md).
