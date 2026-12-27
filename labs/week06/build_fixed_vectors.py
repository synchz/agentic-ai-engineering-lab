"""Write `fixtures/rag/fixed_vectors.json`, the Week 06 fixed embedding fixture.

Run with: uv run --locked python -m labs.week06.build_fixed_vectors
Check only (exit 1 when the committed file differs): add `--check`.

How the vectors are authored, in the open:

1. The space has one named axis per topic in `LEXICON` plus one reserved axis.
2. Each axis has a short hand-written list of terms (general banking vocabulary and a few
   common synonyms). The list was written by the lab author, who also wrote the 15 queries,
   so it is NOT independent evidence of anything.
3. A text is split into terms with the Week 05 `query_terms` function (lower-case ASCII
   words, stop words removed). Coordinate `i` is the number of distinct terms of axis `i`
   that appear in the text. Generic words (account, card, bank, policy, customer) belong to
   no axis.
4. Document vectors are computed for every structural-400 chunk of the committed Week 05
   manifest and of the tenant-a/policy-01 v2 variant used by the lifecycle demo, keyed by
   the SHA-256 of the chunk text. A chunk with no lexicon term would get a zero vector,
   which is invalid, so the build fails instead.
5. Query vectors are computed for the 15 queries in `fixtures/rag/retrieval_dev.jsonl`
   (query text only, never the labels) and for `EXTRA_QUERIES`. A query with no lexicon
   term is left out, so at run time it gets the reserved vector and no hit.

At run time nothing is computed from text: the embedder only looks the vectors up. This
file is the authoring tool, kept so every number in the fixture can be explained.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Final

from agentic_ai_lab.rag.access import query_terms
from agentic_ai_lab.rag.documents import PolicyManifest, load_manifest
from agentic_ai_lab.rag.embeddings import (
    QUERY_NORMALIZATION,
    EmbeddingSpec,
    FixedVectorFixture,
    normalize_query,
)
from agentic_ai_lab.rag.ingestion import DocumentIndex

REPO_ROOT: Final = Path(__file__).resolve().parents[2]
POLICY_DIR: Final = REPO_ROOT / "fixtures" / "synthetic" / "policies"
CASES_PATH: Final = REPO_ROOT / "fixtures" / "rag" / "retrieval_dev.jsonl"
OUTPUT_PATH: Final = REPO_ROOT / "fixtures" / "rag" / "fixed_vectors.json"
EXTRA_VARIANTS: Final = ("variants/tenant-a-policy-01-v2.md",)

LEXICON: Final[tuple[tuple[str, tuple[str, ...]], ...]] = (
    (
        "card-disputes",
        (
            "dispute",
            "disputes",
            "disputed",
            "contest",
            "chargeback",
            "unrecognised",
            "unrecognized",
            "recognise",
            "cardholder",
            "purchase",
            "window",
        ),
    ),
    (
        "fees-and-overdrafts",
        ("fee", "fees", "charge", "charged", "charges", "overdraft", "overdrawn", "negative"),
    ),
    (
        "account-lifecycle",
        ("close", "closed", "closing", "closure", "shut", "dormant", "inactive", "reactivated"),
    ),
    (
        "limits-and-approvals",
        ("limit", "limits", "limited", "approval", "approve", "approver", "wire", "transfer"),
    ),
    ("branch-cash", ("cash", "teller", "drawer", "safe", "count", "branch")),
    ("fraud", ("fraud", "stolen", "lost", "freeze", "freezing", "suspected")),
    ("records-and-instructions", ("record", "records", "notes", "note", "written", "instructions")),
    ("staff-roles", ("staff", "manager", "team", "lead", "owner", "members", "member")),
    ("refunds-and-suppliers", ("refund", "refunds", "refunded", "supplier", "suppliers", "vendor")),
    ("lab-disclaimer", ("synthetic", "fictional", "teaching")),
    ("reserved-unmapped", ()),
)
RESERVED_AXIS: Final = len(LEXICON) - 1

SPEC: Final = EmbeddingSpec(
    model_id="fixed-policy-vectors",
    revision="v1",
    dimension=len(LEXICON),
    metric="cosine",
    normalization="none",
    document_encoder="fixture-document-lookup-v1",
    query_encoder="fixture-query-lookup-v1",
    query_normalization=QUERY_NORMALIZATION,
)

EXTRA_QUERIES: Final = (
    "dispute escalation team lead",
    "suspected fraud window",
)
"""Demo-only queries that are not part of the 15 labeled cases."""


class BuildError(Exception):
    """The fixture cannot be built from the committed inputs."""


def vector_for(text: str) -> tuple[float, ...]:
    """Distinct lexicon terms per axis. The reserved axis is always zero."""
    terms = set(query_terms(text))
    return tuple(float(len(terms.intersection(axis_terms))) for _, axis_terms in LEXICON)


def _corpus_chunks() -> list[tuple[str, str, str]]:
    """(content hash, example source locator, text) for every chunk to embed."""
    manifest = load_manifest(POLICY_DIR / "manifest.json")
    variants = load_manifest(POLICY_DIR / "variants.json")
    extra = tuple(entry for entry in variants.documents if entry.path in EXTRA_VARIANTS)
    seen: dict[str, tuple[str, str, str]] = {}
    for entries in (manifest.documents, extra):
        index = DocumentIndex()
        report = index.ingest_manifest(
            PolicyManifest(manifest_version="build-v1", documents=entries), POLICY_DIR
        )
        if report.failures:
            raise BuildError(f"ingestion failed: {report.failures[0].source_uri}")
        for record in index.records():
            for chunk in record.chunks:
                seen.setdefault(
                    chunk.content_hash, (chunk.content_hash, chunk.locator.uri, chunk.text)
                )
    return [seen[key] for key in sorted(seen)]


def _queries() -> list[str]:
    queries: list[str] = []
    for line in CASES_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            queries.append(json.loads(line)["query"])
    return queries + list(EXTRA_QUERIES)


def build() -> FixedVectorFixture:
    documents = []
    for digest, source, text in _corpus_chunks():
        vector = vector_for(text)
        if not any(vector):
            raise BuildError(f"{source}: no lexicon term, the vector would be zero")
        documents.append({"content_hash": digest, "example_source": source, "vector": vector})
    queries: dict[str, tuple[float, ...]] = {}
    for query in _queries():
        normalized = normalize_query(query)
        vector = vector_for(normalized)
        if any(vector):
            queries[normalized] = vector
    return FixedVectorFixture.model_validate(
        {
            "fixture_version": "fixed-vectors-v1",
            "provenance": "hand_written_concept_lexicon",
            "spec": SPEC,
            "axes": [
                {"index": i, "name": name, "terms": terms}
                for i, (name, terms) in enumerate(LEXICON)
            ],
            "reserved_axis": RESERVED_AXIS,
            "documents": documents,
            "queries": [{"query": q, "vector": queries[q]} for q in sorted(queries)],
        },
        strict=False,
    )


def render(fixture: FixedVectorFixture) -> str:
    """Stable JSON text: two-space indent, one vector per line."""
    data: dict[str, Any] = fixture.model_dump(mode="json")
    vectors: list[str] = []

    def placeholder(values: list[float]) -> str:
        vectors.append(json.dumps(values))
        return f"@@VECTOR{len(vectors) - 1}@@"

    for section in ("documents", "queries"):
        for entry in data[section]:
            entry["vector"] = placeholder(entry["vector"])
    for axis in data["axes"]:
        axis["terms"] = placeholder(axis["terms"])
    text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    for i, vector in enumerate(vectors):
        text = text.replace(f'"@@VECTOR{i}@@"', vector, 1)
    return text


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    try:
        text = render(build())
    except BuildError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    if args == ["--check"]:
        current = OUTPUT_PATH.read_text(encoding="utf-8") if OUTPUT_PATH.exists() else ""
        if current != text:
            print(f"{OUTPUT_PATH.relative_to(REPO_ROOT)} is out of date", file=sys.stderr)
            return 1
        print(f"{OUTPUT_PATH.relative_to(REPO_ROOT)} is up to date")
        return 0
    if args:
        print("usage: python -m labs.week06.build_fixed_vectors [--check]", file=sys.stderr)
        return 2
    OUTPUT_PATH.write_text(text, encoding="utf-8")
    print(f"Wrote {OUTPUT_PATH.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
