# Week 06 retrieval fixtures

Everything in this folder is synthetic and was written for this lab (Apache-2.0, the
repository license). The corpus is the Week 05 policy set in
[`../synthetic/policies`](../synthetic/policies); no text is copied from any real policy.

## `fixed_vectors.json`

The fixed embedding space used by default. It is a fixture, not a model: at run time the
embedder only looks vectors up and never computes one from text.

- **Spec**: model ID `fixed-policy-vectors`, revision `v1`, dimension 11, metric `cosine`,
  normalization `none` (vectors are stored as authored; cosine does not depend on length),
  document encoder `fixture-document-lookup-v1`, query encoder `fixture-query-lookup-v1`,
  query normalization `nfc-strip-casefold-collapse-whitespace-v1`. Its identity, stored with
  every vector, is `fixed-policy-vectors@v1#91af5043c1ab0691` (the first 16 hex digits of
  the SHA-256 of the whole spec).
- **Axes**: ten named topics (card disputes, fees and overdrafts, account lifecycle, limits
  and approvals, branch cash, fraud, records and instructions, staff roles, refunds and
  suppliers, lab disclaimer) and one reserved axis (index 10).
- **Document vectors** (52): one per distinct structural-400 chunk text of the committed
  manifest and of the `tenant-a/policy-01` v2 variant, keyed by the SHA-256 of the exact
  chunk text. `example_source` names one locator with that text, as a reading aid only.
  The same text in another tenant gets the same vector.
- **Query vectors** (12): keyed by the normalized query text only. No case ID, principal or
  expected source appears, so a label can never select a vector.
- **Reserved vector**: a query that is not listed gets `(0, ..., 0, 1)`. Every document
  vector has 0 on that axis, so its cosine with any document is 0 and it never passes the
  0.25 threshold. This is fixture behavior only, not open-domain semantics.

### How the numbers were made

`labs/week06/build_fixed_vectors.py` holds a short hand-written lexicon per axis (general
banking words and a few synonyms). Coordinate `i` of a text is the number of distinct
lexicon terms of axis `i` that the text contains, using the Week 05 `query_terms`
tokenizer (lower-case ASCII words, stop words removed). Generic words such as account, card,
bank, policy and customer belong to no axis.

The lexicon was written by the same author as the 15 queries. It is therefore **not**
independent evidence, and the resulting similarities show how ranking, thresholds and
filters behave, not how a learned model would rank. Several limits follow directly from the
method and are visible in the comparison: many chunks share a direction and tie at cosine
1.0, a query whose words are in no axis (for example "two years" for dormancy) gets the
reserved vector, and an axis word in an unrelated chunk (for example "closing" in a cash
count) adds false similarity.

### Regenerating

The committed file must equal the builder output; a test checks this.

```bash
uv run --locked python -m labs.week06.build_fixed_vectors --check   # verify
uv run --locked python -m labs.week06.build_fixed_vectors           # rewrite
```

Re-embedding is required, and the revision must change (for example to `v2`), whenever a
lexicon term, an axis, the tokenizer, the chunker or the query normalization changes. A
store built with `v1` refuses `v2` vectors even though the dimension is the same.

## `retrieval_dev.jsonl`

Exactly 15 labeled cases, one JSON object per line. Fields:

| Field | Meaning |
| ----- | ------- |
| `case_id` | `w06-c01` to `w06-c15` |
| `query` | the query text |
| `server_fixture_id` | the server-owned simulated principal the offline runner uses (`teller-a`, `payments-a`, `teller-b`); never sent to the API |
| `expected_accessible_source_ids` | version-bound source URIs that answer the query and that this principal may read |
| `expect_no_evidence` | true exactly when no accessible source answers it |
| `category` | the scenario type |
| `rationale` | why the label is what it is |

Labels were written from the policy text and metadata before any run, not from retrieved
results. Three queries are reused from the Week 05 demo (`card dispute window calendar
days`, `wire transfer daily limit dual approval`, `approve pending refund review`); twelve
cases were added to reach 15. No earlier retrieval dataset existed in the repository.

Coverage: literal overlap (c01, c05, c13), the same query under two scopes (c01/c02 and
c03/c04), restricted data denied and granted (c03, c04, c12), a source only in the other
tenant (c11), paraphrases (c06, c07, c08, c15), an ambiguous query with two acceptable
sources (c09), two related sources (c14) and an out-of-domain question (c10). Four cases
expect no evidence; in three of them (c03, c11, c12) a forbidden source would otherwise
match.

Limits: 15 cases on 10 short synthetic documents are a teaching set. The labels reflect one
author's reading; there is no second annotator and no holdout split.
