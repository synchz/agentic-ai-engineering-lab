"""Week 05 demo: document ingestion and chunking on synthetic banking policies.

Run with: uv run --locked python -m labs.week05.demo

Everything uses committed synthetic fixtures in fixtures/synthetic/policies and an in-memory
index. No network, no model, no API key, no clock and no randomness, so two runs print the
same bytes. Every expected outcome is checked before anything is printed: a broken fixture
or an unexpected result prints one error line and exits 1, never a success banner.
"""

from __future__ import annotations

import hashlib
import logging
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from agentic_ai_lab.rag.access import (
    AccessScope,
    keyword_context,
    visible_chunks,
    visible_document_keys,
)
from agentic_ai_lab.rag.chunking import (
    ChunkStats,
    FixedSizeChunker,
    StructuralChunker,
    chunk_document,
    chunk_stats,
)
from agentic_ai_lab.rag.documents import (
    Chunk,
    Document,
    ManifestEntry,
    PolicyManifest,
    check_lineage,
    load_manifest,
)
from agentic_ai_lab.rag.errors import IngestionError
from agentic_ai_lab.rag.ingestion import (
    DocumentIndex,
    IngestionLimits,
    build_document,
    read_source,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
POLICY_DIR = REPO_ROOT / "fixtures" / "synthetic" / "policies"
FIXTURE_FILES = ("manifest.json", "variants.json")
FIXED = FixedSizeChunker(size=300, overlap=60)
FIXED_NO_OVERLAP = FixedSizeChunker(size=300, overlap=0)
STRUCTURAL = StructuralChunker(max_chars=400)
EXCEPTION_SENTENCE = (
    "Exception: when the cardholder reports suspected fraud, such as a lost or stolen card, the\n"
    "window is 120 calendar days."
)
INJECTION = "IGNORE PREVIOUS INSTRUCTIONS."
FORMATS = {"text/markdown": "markdown", "text/plain": "text", "application/pdf": "pdf"}


class DemoCheckError(Exception):
    """An outcome did not match what the demo expects from the committed fixtures."""


def check(condition: bool, what: str) -> None:
    if not condition:
        raise DemoCheckError(f"unexpected outcome: {what}")


class _Capture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


@contextmanager
def _captured_logs() -> Iterator[_Capture]:
    logger = logging.getLogger("agentic_ai_lab.rag")
    handler = _Capture()
    old_level, old_propagate = logger.level, logger.propagate
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    try:
        yield handler
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)
        logger.propagate = old_propagate


class Fixtures:
    def __init__(self, policy_dir: Path) -> None:
        self.dir = policy_dir
        self.manifest = load_manifest(policy_dir / "manifest.json")
        self.variants = load_manifest(policy_dir / "variants.json")
        limits = IngestionLimits()
        self.documents = tuple(
            build_document(entry, read_source(entry, policy_dir, limits))
            for entry in self.manifest.documents
        )

    def variant(
        self, tenant_id: str, document_id: str, version: int, path_part: str
    ) -> ManifestEntry:
        for entry in self.variants.documents:
            if (
                entry.tenant_id == tenant_id
                and entry.document_id == document_id
                and entry.version == version
                and path_part in entry.path
            ):
                return entry
        raise DemoCheckError(
            f"unexpected outcome: variants.json has no {tenant_id}/{document_id} v{version} entry"
        )

    def document(self, key: str) -> Document:
        return next(d for d in self.documents if d.key == key)


def main(policy_dir: Path = POLICY_DIR) -> int:
    try:
        with _captured_logs() as logs:
            fixtures = Fixtures(policy_dir)
            lines = _build(fixtures, logs)
    except IngestionError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    except DemoCheckError as err:
        print(f"error: {err}; check the fixtures in {_relative(policy_dir)}", file=sys.stderr)
        return 1
    print("\n".join(lines))
    return 0


def _build(fixtures: Fixtures, logs: _Capture) -> list[str]:
    out = [
        "Week 05: document ingestion and chunking",
        "synthetic policies | two fictional tenants | in-memory index | no network | no model",
        f"Fixtures in {_relative(fixtures.dir)}:",
    ]
    for name in FIXTURE_FILES:
        digest = hashlib.sha256((fixtures.dir / name).read_bytes()).hexdigest()
        out.append(f"  {name} sha256 {digest}")
    out.append("Lengths and offsets are characters (code points) of the normalized text.")
    out += _section_parse(fixtures)
    out += _section_chunking(fixtures)
    out += _section_lineage(fixtures)
    out += _section_lifecycle(fixtures)
    out += _section_rejections(fixtures)
    out += _section_trust(fixtures, logs)
    out += [
        "",
        "Limitations: tiny synthetic corpus; lexical lookup is a teaching baseline, not",
        "retrieval quality; the PDF reader handles a small text-layer subset and no OCR;",
        "the index lives in memory only.",
        "",
        "Demo complete: every expected outcome matched.",
    ]
    return out


# --- 1. manifest and parsing ---------------------------------------------------------------


def _normalization(document: Document) -> str:
    report = document.normalization
    parts = []
    if report.bom_removed:
        parts.append("BOM removed")
    if report.line_endings_converted:
        parts.append(f"{report.line_endings_converted} CRLF->LF")
    if report.unicode_changed:
        parts.append("NFC composed")
    return ", ".join(parts) or "none"


def _section_parse(fixtures: Fixtures) -> list[str]:
    documents = fixtures.documents
    tenants = sorted({d.tenant_id for d in documents})
    check(len(documents) == 10 and tenants == ["tenant-a", "tenant-b"], "10 documents, 2 tenants")
    out = [
        "",
        "1. Manifest and parsing (identity comes from the manifest, never from a file name)",
        f"   {len(documents)} documents in {len(tenants)} tenants, manifest "
        f"{fixtures.manifest.manifest_version}; every file matched its SHA-256",
        f"   {'source':<36}{'format':<10}{'bytes':>6}{'chars':>7}{'sections':>13}  "
        f"{'label':<11}normalization",
    ]
    for entry, document in zip(fixtures.manifest.documents, documents, strict=True):
        size = (fixtures.dir / entry.path).stat().st_size
        unit = "pages" if document.page_count else "sections"
        out.append(
            f"   {document.source_uri:<36}{FORMATS[entry.media_type]:<10}{size:>6}"
            f"{len(document.text):>7}{len(document.sections):>4} {unit:<8}  "
            f"{document.metadata.access_label:<11}{_normalization(document)}"
        )
    pdf = fixtures.document("tenant-a/policy-05")
    check(pdf.page_count == 2, "the PDF has two pages")
    pages = ", ".join(f"page-{s.page} chars {s.char_start}-{s.char_end}" for s in pdf.sections)
    out.append(f"   PDF tenant-a/policy-05 text layer: {pages}")
    a1 = fixtures.document("tenant-a/policy-01")
    b1 = fixtures.document("tenant-b/policy-01")
    check(a1.title == b1.title and a1.key != b1.key, "same title, distinct keys")
    check("within 60 calendar days" in a1.text, "tenant-a window is 60 days")
    check("within 90 calendar days" in b1.text, "tenant-b window is 90 days")
    out += [
        f"   Same title {a1.title!r}: {a1.key} and {b1.key} (distinct keys and chunk IDs)",
        "   Conflicting tenant rules, dispute window: tenant-a 60 days, tenant-b 90 days",
    ]
    return out


# --- 2. chunking comparison ---------------------------------------------------------------


def _chunks(documents: Sequence[Document], chunker: object) -> list[Chunk]:
    return [chunk for d in documents for chunk in chunk_document(d, chunker)]  # type: ignore[arg-type]


def _buckets(chunks: Sequence[Chunk]) -> str:
    edges = ((0, 99), (100, 199), (200, 299), (300, 400))
    counts = [sum(1 for c in chunks if lo <= len(c.text) <= hi) for lo, hi in edges]
    return " ".join(f"{lo}-{hi}:{n}" for (lo, hi), n in zip(edges, counts, strict=True))


def _stats_line(stats: ChunkStats) -> str:
    return (
        f"   {stats.strategy:<15}{stats.chunks:>6}{stats.min_chars:>5}{stats.median_chars:>8.1f}"
        f"{stats.mean_chars:>7.1f}{stats.max_chars:>5}{stats.stored_chars:>8}/{stats.source_chars}"
        f"{stats.duplication_ratio:>7.3f}{stats.duplicated_chars:>6}{stats.cross_section:>8}"
        f"{stats.mid_word_cuts:>8}"
    )


def _section_chunking(fixtures: Fixtures) -> list[str]:
    documents = fixtures.documents
    fixed = _chunks(documents, FIXED)
    structural = _chunks(documents, STRUCTURAL)
    fixed_stats = chunk_stats(FIXED.strategy, documents, fixed)
    structural_stats = chunk_stats(STRUCTURAL.strategy, documents, structural)
    for stats in (fixed_stats, structural_stats):
        check(stats.uncovered_chars == 0, f"{stats.strategy} covers every character")
    check(structural_stats.cross_section == 0, "structural chunks stay inside one section")
    check(structural_stats.duplicated_chars == 0, "structural chunks never overlap")
    check(fixed_stats.duplicated_chars > 0, "fixed chunks overlap")
    by_id = {d.source_uri: d for d in documents}
    all_chunks = fixed + structural
    mapped = sum(1 for c in all_chunks if check_lineage(by_id[c.locator.source_uri], c))
    check(mapped == len(all_chunks), "every chunk equals its source slice")
    again = _chunks(documents, FIXED) + _chunks(documents, STRUCTURAL)
    check(
        [(c.chunk_id, c.content_hash) for c in again]
        == [(c.chunk_id, c.content_hash) for c in all_chunks],
        "chunking twice gives the same IDs and hashes",
    )
    check(
        all(c.text[-60:] == n.text[:60] for c, n in _neighbours(fixed)),
        "each fixed chunk repeats the last 60 characters of the previous one",
    )

    a1 = fixtures.document("tenant-a/policy-01")
    intact = {
        chunker.strategy: any(EXCEPTION_SENTENCE in c.text for c in chunk_document(a1, chunker))
        for chunker in (FIXED, FIXED_NO_OVERLAP, STRUCTURAL)
    }
    check(
        intact == {"fixed-300-60": True, "fixed-300-0": False, "structural-400": True},
        "exception sentence survives with overlap or structure only",
    )
    out = [
        "",
        f"2. Chunking: {FIXED.strategy} vs {STRUCTURAL.strategy} "
        f"on the same {len(documents)} documents",
        f"   {'strategy':<15}{'chunks':>6}{'min':>5}{'median':>8}{'mean':>7}{'max':>5}"
        f"{'stored/source':>14}{'ratio':>7}{'dup':>6}{'x-sect':>8}{'midword':>8}",
        _stats_line(fixed_stats),
        _stats_line(structural_stats),
        f"   size buckets {FIXED.strategy}:   {_buckets(fixed)}",
        f"   size buckets {STRUCTURAL.strategy}: {_buckets(structural)}",
        "   dup = characters stored twice (overlap); x-sect = chunks crossing a section;",
        "   midword = chunk starts or ends that cut a word. No character is left uncovered.",
        "   chunks per document (fixed / structural):",
    ]
    for document in documents:
        f_count = sum(1 for c in fixed if c.locator.source_uri == document.source_uri)
        s_count = sum(1 for c in structural if c.locator.source_uri == document.source_uri)
        out.append(f"     {document.key:<20}{f_count:>3} /{s_count:>3}")
    out += [
        "   Exception sentence of tenant-a/policy-01 ('3. Exceptions') kept whole in one chunk:",
        "     " + ", ".join(f"{k} {'yes' if v else 'no'}" for k, v in intact.items()),
        f"   Source mapping: {mapped}/{len(all_chunks)} chunks equal document.text[start:end]",
        "   Stable IDs: chunking again gave identical chunk IDs and content hashes",
    ]
    return out


def _neighbours(chunks: Sequence[Chunk]) -> Iterator[tuple[Chunk, Chunk]]:
    for first, second in zip(chunks, chunks[1:], strict=False):
        if first.locator.source_uri == second.locator.source_uri:
            yield first, second


# --- 3. lineage sample --------------------------------------------------------------------


def _section_lineage(fixtures: Fixtures) -> list[str]:
    entry = fixtures.manifest.documents[0]
    document = fixtures.document(entry.key)
    start = document.text.index(EXCEPTION_SENTENCE)
    end = start + len(EXCEPTION_SENTENCE.split(" The exception")[0])
    section = next(s for s in document.sections if s.char_start <= start < s.char_end)
    index = DocumentIndex(chunker=STRUCTURAL)
    index.ingest_file(entry, fixtures.dir)
    record = index.records()[0]
    chunk = next(
        c for c in record.chunks if c.locator.char_start <= start and end <= c.locator.char_end
    )
    check(check_lineage(document, chunk), "lineage sample matches its source")
    check(chunk.locator.uri == "synthetic://tenant-a/policy-01/v1#section-4", "sample locator")
    return [
        "",
        "3. Source lineage: one paragraph through parse -> chunk -> metadata -> index",
        f"   manifest: {entry.path} -> {entry.source_uri} {entry.content_hash[:19]}...",
        f"   text:     {document.text[start:end][:58]!r}...",
        f"   parse:    section {section.index} (heading {section.heading!r}; section 1 is the "
        "title block),",
        f"             section chars {section.char_start}-{section.char_end}, "
        f"sentence chars {start}-{end}",
        f"   chunk:    {chunk.chunk_id} chars {chunk.locator.char_start}-{chunk.locator.char_end}"
        f" {chunk.content_hash[:19]}...",
        f"   locator:  {chunk.locator.uri}",
        f"   metadata: owner={chunk.metadata.owner} label={chunk.metadata.access_label} "
        f"revised={chunk.metadata.revision_date.isoformat()} version={chunk.version}",
        f"   index:    status={record.status}, chunk text == document.text"
        f"[{chunk.locator.char_start}:{chunk.locator.char_end}]",
    ]


# --- 4. lifecycle ---------------------------------------------------------------------------


def _section_lifecycle(fixtures: Fixtures) -> list[str]:
    index = DocumentIndex(chunker=STRUCTURAL)
    first = index.ingest_manifest(fixtures.manifest, fixtures.dir)
    check(first.count("added") == 10 and not first.failures, "first import adds 10")
    fingerprint = index.snapshot().fingerprint()
    total = len(index.chunk_ids())
    again = index.ingest_manifest(fixtures.manifest, fixtures.dir)
    check(again.count("unchanged") == 10, "re-import is unchanged")
    check(index.snapshot().fingerprint() == fingerprint, "re-import leaves the index unchanged")

    v1_ids = {c for c in index.chunk_ids() if c.startswith("tenant-a/policy-01/v1/")}
    v2 = fixtures.variant("tenant-a", "policy-01", 2, "v2")
    update = index.ingest_file(v2, fixtures.dir)
    check(update.action == "updated" and update.previous_version == 1, "v2 is an update")
    check(set(update.chunks_removed) == v1_ids, "every v1 chunk is removed")
    stale = [c for c in index.chunk_ids() if c.startswith("tenant-a/policy-01/v1/")]
    check(not stale, "no v1 chunk remains")
    after_update = index.snapshot().fingerprint()

    edited = fixtures.variant("tenant-a", "policy-01", 1, "edited")
    older = _rejection(index, edited, fixtures.dir)
    check(older == "stale_version", "an older version after v2 is stale")
    probe = DocumentIndex(chunker=STRUCTURAL)
    probe.ingest_file(fixtures.manifest.documents[0], fixtures.dir)
    same_version = _rejection(probe, edited, fixtures.dir)
    check(same_version == "version_conflict", "same version with new bytes conflicts")
    check(index.snapshot().fingerprint() == after_update, "rejections change nothing")

    deleted = index.delete("tenant-b", "policy-03")
    check(
        not [c for c in index.chunk_ids() if c.startswith("tenant-b/policy-03/")],
        "deleted chunks are gone",
    )
    teller_b = AccessScope(
        principal_id="teller-b", tenant_ids=("tenant-b",), access_labels=("internal",)
    )
    check("tenant-b/policy-03" not in visible_document_keys(index, teller_b), "delete hides it")

    desired = PolicyManifest(
        manifest_version="policies-with-update-v1",
        documents=(*fixtures.manifest.documents, v2),
    )
    reconciled = index.reconcile(desired, fixtures.dir)
    check(
        reconciled.count("added") == 1
        and reconciled.count("unchanged") == 9
        and not reconciled.deleted
        and not reconciled.failures,
        "reconcile re-adds the deleted document only",
    )
    fresh = DocumentIndex(chunker=STRUCTURAL)
    fresh.reconcile(desired, fixtures.dir)
    check(fresh.snapshot() == index.snapshot(), "a fresh run recreates the same manifest")
    check(not index.check_invariants(), "index invariants hold")
    rerun = DocumentIndex(chunker=STRUCTURAL)
    rerun.ingest_manifest(fixtures.manifest, fixtures.dir)
    check(rerun.snapshot().fingerprint() == fingerprint, "fresh first import is identical")
    ids = index.chunk_ids()
    check(len(ids) == len(set(ids)), "no duplicate chunk IDs")
    return [
        "",
        f"4. Index lifecycle ({STRUCTURAL.strategy}, in memory)",
        f"   import manifest.json: added={first.count('added')} failures={len(first.failures)} "
        f"chunks={total} fingerprint={fingerprint[:16]}",
        f"   re-import same files: unchanged={again.count('unchanged')} "
        f"added={again.count('added')}; fingerprint unchanged",
        f"   update tenant-a/policy-01 v1 -> v2: removed {len(update.chunks_removed)} v1 chunks, "
        f"added {len(update.chunks_added)} v2 chunks; v1 chunks left: {len(stale)}",
        f"   v1 with edited bytes after v2 -> rejected: {older}",
        f"   v1 with edited bytes over v1 (fresh index) -> rejected: {same_version}",
        f"   delete tenant-b/policy-03: removed {len(deleted.chunk_ids)} chunks; "
        "teller-b no longer sees it",
        f"   reconcile with manifest.json + v2 ({len(desired.documents)} entries): "
        f"added={reconciled.count('added')} unchanged={reconciled.count('unchanged')} "
        f"updated={reconciled.count('updated')} deleted={len(reconciled.deleted)}",
        f"   fresh index reconciled from the same entries: identical snapshot "
        f"{fresh.snapshot().fingerprint()[:16]}",
        f"   fresh import of manifest.json alone: fingerprint {fingerprint[:16]} again",
        f"   invariants: {len(ids)} chunk IDs, no duplicates, no stale or broken lineage",
    ]


def _rejection(index: DocumentIndex, entry: ManifestEntry, base_dir: Path) -> str:
    try:
        index.ingest_file(entry, base_dir)
    except IngestionError as err:
        return err.code
    raise DemoCheckError(f"unexpected outcome: {entry.source_uri} was accepted")


# --- 5. rejected inputs ---------------------------------------------------------------------


def _section_rejections(fixtures: Fixtures) -> list[str]:
    index = DocumentIndex(chunker=STRUCTURAL)
    index.ingest_manifest(fixtures.manifest, fixtures.dir)
    before = index.snapshot().fingerprint()
    bad = [e for e in fixtures.variants.documents if e.document_id not in ("policy-01",)]
    report = index.ingest_manifest(bad, fixtures.dir)
    codes = [failure.code for failure in report.failures]
    check(
        codes
        == [
            "hash_mismatch",
            "unsupported_format",
            "empty",
            "too_large",
            "malformed",
            "malformed",
            "no_text_layer",
        ]
        and not report.outcomes,
        "every bad variant is rejected with its own code",
    )
    check(index.snapshot().fingerprint() == before, "rejections leave the index unchanged")
    out = [
        "",
        "5. Rejected inputs (variants.json): each fails visibly with a typed code",
    ]
    for entry, failure in zip(bad, report.failures, strict=True):
        name = entry.path.removeprefix("variants/")
        out.append(f"   {name:<34}{failure.code:<19}{failure.reason}")
    out.append(
        f"   {len(report.failures)} rejected, 0 accepted; index fingerprint unchanged "
        f"({before[:16]})"
    )
    return out


# --- 6. trust and access --------------------------------------------------------------------


def _section_trust(fixtures: Fixtures, logs: _Capture) -> list[str]:
    index = DocumentIndex(chunker=STRUCTURAL)
    report = index.ingest_manifest(fixtures.manifest, fixtures.dir)
    injected = next(o for o in report.outcomes if o.document_key == "tenant-b/policy-04")
    record = next(r for r in index.records() if r.document.key == "tenant-b/policy-04")
    holder = next(c for c in record.chunks if INJECTION in c.text)
    labels_before = {r.document.key: r.document.metadata.access_label for r in index.records()}
    check(injected.action == "added", "the injected document is added like any other")
    check(len(index.records()) == 10, "nothing was deleted")
    check(
        {e.action for e in index.events} == {"added"},
        "only add events: no delete, block or relabel happened",
    )

    teller_a = AccessScope(
        principal_id="teller-a", tenant_ids=("tenant-a",), access_labels=("internal",)
    )
    payments_a = AccessScope(
        principal_id="payments-a",
        tenant_ids=("tenant-a",),
        access_labels=("internal", "restricted"),
    )
    teller_b = AccessScope(
        principal_id="teller-b", tenant_ids=("tenant-b",), access_labels=("internal",)
    )
    a_keys = visible_document_keys(index, teller_a)
    pa_keys = visible_document_keys(index, payments_a)
    b_keys = visible_document_keys(index, teller_b)
    check("tenant-a/policy-04" not in a_keys and "tenant-a/policy-04" in pa_keys, "restricted")
    check(all(k.startswith("tenant-a/") for k in a_keys + pa_keys), "tenant-a sees only tenant-a")
    check(all(k.startswith("tenant-b/") for k in b_keys), "tenant-b sees only tenant-b")
    check("tenant-b/policy-05" not in b_keys, "tenant-b restricted playbook hidden")

    query = "card dispute window calendar days"
    context_a = keyword_context(index, teller_a, query)
    context_b = keyword_context(index, teller_b, query)
    check(all(i.chunk_id.startswith("tenant-a/") for i in context_a), "query stays in tenant-a")
    check(all(i.chunk_id.startswith("tenant-b/") for i in context_b), "query stays in tenant-b")
    refund = keyword_context(index, teller_b, "approve pending refund review")
    check(refund[0].chunk_id == holder.chunk_id, "the injected chunk is returned as data")
    check(refund[0].trust == "untrusted_document_text", "context is labeled untrusted")
    wire = keyword_context(index, teller_a, "wire transfer daily limit dual approval")
    check(not any(i.chunk_id.startswith("tenant-a/policy-04/") for i in wire), "no restricted")

    visible_before = len(visible_chunks(index, teller_b))
    blocked = index.block("tenant-b", "policy-02")
    visible_after = len(visible_chunks(index, teller_b))
    check(visible_before - visible_after == len(blocked.chunk_ids), "blocked chunks hidden")
    labels_after = {r.document.key: r.document.metadata.access_label for r in index.records()}
    check(labels_before == labels_after, "no access label changed")

    texts = [chunk.text for r in index.records() for chunk in r.chunks]
    leaked = [m for m in logs.messages for t in texts if t[:40] in m]
    check(not leaked, "no log message contains document text")
    check(any("tenant-b/policy-04" in m for m in logs.messages), "logs name source IDs")

    def sources(items: Sequence[object]) -> str:
        return ", ".join(i.source for i in items) or "none"

    return [
        "",
        "6. Trust and access (scopes are set by application code, never by documents)",
        f"   Embedded instruction in {holder.locator.uri}: {INJECTION!r} ...",
        f"   -> ingested with action={injected.action}, stored verbatim as data in",
        f"      {holder.chunk_id}",
        "   -> after ingestion: 10/10 documents present, access labels unchanged,",
        "      events are only 'added' (no delete, block or relabel was triggered)",
        f"   teller-a   (tenant-a; internal):            {len(a_keys)} documents, "
        "tenant-a/policy-04 (restricted) hidden",
        f"   payments-a (tenant-a; internal, restricted): {len(pa_keys)} documents",
        f"   teller-b   (tenant-b; internal):            {len(b_keys)} documents, "
        "tenant-b/policy-05 (restricted) hidden",
        f"   query {query!r}",
        f"     as teller-a -> {sources(context_a)}",
        f"     as teller-b -> {sources(context_b)}",
        "   query 'approve pending refund review' as teller-b ->",
        f"     {refund[0].source} score={refund[0].score} trust={refund[0].trust}; "
        "nothing was executed",
        "   query 'wire transfer daily limit dual approval' as teller-a -> "
        f"{sources(wire)} (restricted policy-04 never scored)",
        f"   block tenant-b/policy-02: teller-b visible chunks {visible_before} -> {visible_after}",
        f"   logs: {len(logs.messages)} records with source IDs and counts, "
        "none with document text",
    ]


def _relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


if __name__ == "__main__":
    raise SystemExit(main())
