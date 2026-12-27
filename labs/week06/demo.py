"""Week 06 demo: embeddings, scoped vector retrieval and the 15-case comparison.

Run with: uv run --locked python -m labs.week06.demo
Optional local Chroma store (needs `uv sync --locked --extra chroma`):
    uv run --locked --extra chroma python -m labs.week06.demo --store chroma

Everything uses the committed Week 05 synthetic policies, the committed fixed vectors in
fixtures/rag/fixed_vectors.json and an exact in-memory vector store. No network, no model,
no API key, no clock and no randomness, so two runs print the same bytes. The API part uses
an in-process client with a fake merchant transport and a temporary database. Every
expected outcome is checked before anything is printed: an unexpected result prints one
error line and exits 1, never a success banner.

The vectors are illustrative fixtures, not a learned model: no similarity printed here is
evidence of semantic quality.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import sys
import tempfile
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient

from agentic_ai_lab.api.main import create_app
from agentic_ai_lab.api.settings import Settings
from agentic_ai_lab.models.similarity import cosine_similarity
from agentic_ai_lab.models.strict_json import FixtureError
from agentic_ai_lab.rag.access import AccessScope, visible_chunks
from agentic_ai_lab.rag.documents import (
    ManifestEntry,
    PolicyManifest,
    load_manifest,
    make_source_uri,
)
from agentic_ai_lab.rag.embeddings import (
    DEFAULT_VECTORS_PATH,
    EmbeddingError,
    FixedVectorEmbedder,
    FixedVectorFixture,
    IncompatibleEmbeddingError,
    InvalidVectorError,
    UnknownDocumentError,
    check_compatible,
    validate_vector,
)
from agentic_ai_lab.rag.errors import IngestionError
from agentic_ai_lab.rag.identity import SIMULATED_PRINCIPALS
from agentic_ai_lab.rag.ingestion import DocumentIndex
from agentic_ai_lab.rag.retrieval import (
    DEFAULT_POLICY_DIR,
    RetrievalResult,
    RetrievalService,
    RetrievalUnavailableError,
    SyncError,
    load_policy_index,
)
from agentic_ai_lab.rag.retrieval_experiment import (
    DEFAULT_CASES_PATH,
    ComparisonReport,
    MethodSummary,
    load_cases,
    run_comparison,
)
from agentic_ai_lab.rag.vector_store import (
    ChromaNotInstalledError,
    CollectionSpecMismatchError,
    InMemoryVectorStore,
    VectorCandidate,
    VectorStoreError,
    require_chroma,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
POLICY_DIR = DEFAULT_POLICY_DIR
FIXTURE_FILES = (
    POLICY_DIR / "manifest.json",
    DEFAULT_VECTORS_PATH,
    DEFAULT_CASES_PATH,
)
DISPUTE_QUERY = "card dispute window calendar days"
NO_EVIDENCE_QUERY = "What is the mortgage interest rate for first-time buyers?"
WIRE_QUERY = "wire transfer daily limit dual approval"
STAFF_QUERY = "Which tasks need two staff members?"
ESCALATION_QUERY = "dispute escalation team lead"
TELLER_A = SIMULATED_PRINCIPALS["teller-a"]
PAYMENTS_A = SIMULATED_PRINCIPALS["payments-a"]
TELLER_B = SIMULATED_PRINCIPALS["teller-b"]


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
    handler = _Capture()
    loggers = [logging.getLogger("agentic_ai_lab"), logging.getLogger("chromadb")]
    saved = [(lg, lg.level, lg.propagate) for lg in loggers]
    for lg in loggers:
        lg.addHandler(handler)
        lg.setLevel(logging.INFO)
        lg.propagate = False
    try:
        yield handler
    finally:
        for lg, level, propagate in saved:
            lg.removeHandler(handler)
            lg.setLevel(level)
            lg.propagate = propagate


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args not in ([], ["--store", "memory"], ["--store", "chroma"]):
        print("usage: python -m labs.week06.demo [--store memory|chroma]", file=sys.stderr)
        return 2
    use_chroma = args == ["--store", "chroma"]
    try:
        if use_chroma:
            require_chroma()  # fail before any work, never fall back silently
        with _captured_logs() as logs, tempfile.TemporaryDirectory() as tmp:
            lines = _build(Path(tmp), logs)
            if use_chroma:
                lines += _section_chroma(Path(tmp))
            lines += _footer(use_chroma)
            _check_logs(logs)
    except ChromaNotInstalledError as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    except (IngestionError, FixtureError, EmbeddingError, SyncError) as err:
        print(f"error: {type(err).__name__}: {err}", file=sys.stderr)
        return 1
    except DemoCheckError as err:
        print(f"error: {err}; check the fixtures in fixtures/rag", file=sys.stderr)
        return 1
    print("\n".join(lines))
    return 0


def _build(tmp: Path, logs: _Capture) -> list[str]:
    embedder = FixedVectorEmbedder.from_fixture()
    out = [
        "Week 06: embeddings and vector retrieval",
        "synthetic corpus | illustrative fixed vectors (not a learned model) | exact in-memory"
        " store | no network | no model | no key",
        "Fixtures:",
    ]
    for path in FIXTURE_FILES:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        out.append(f"  {path.relative_to(REPO_ROOT)} sha256 {digest}")
    out += _section_spec(embedder)
    index = load_policy_index(POLICY_DIR)
    service = RetrievalService(index, InMemoryVectorStore(embedder.spec), embedder)
    out += _section_sync(index, service)
    out += _section_api(service, tmp)
    out += _section_boundary(embedder, tmp)
    out += _section_lifecycle(embedder)
    out += _section_comparison(index, service, embedder)
    return out


# --- 1. embedding space ---------------------------------------------------------------------


def _section_spec(embedder: FixedVectorEmbedder) -> list[str]:
    spec = embedder.spec
    fixture = embedder.fixture
    axes = ", ".join(axis.name for axis in fixture.axes)
    # Hand calculation: query (2, 0, ...) and the tenant-a card dispute purpose chunk
    # (4, 0, ..., staff 1, ...): dot 8, lengths 2 and sqrt(17), cosine 8 / (2 * sqrt(17)).
    query = embedder.embed_query(DISPUTE_QUERY)
    by_source = {e.example_source: e for e in fixture.documents}
    window = tuple(by_source["synthetic://tenant-a/policy-01/v1#section-2"].vector)
    by_hand = 4 / math.sqrt(17)
    computed = cosine_similarity(query.vector, window)
    check(abs(computed - by_hand) < 1e-12, "hand cosine equals the Week 03 cosine")
    paraphrase = embedder.embed_query(
        "How many days do I have to contest an unrecognised card purchase?"
    )
    between = cosine_similarity(query.vector, paraphrase.vector)
    check(between == 1.0, "two dispute queries point the same way in this space")
    again = FixedVectorEmbedder.from_fixture()
    check(again.embed_query(DISPUTE_QUERY) == query, "same input and spec, same vector")

    rejections: list[str] = []
    v2 = _respecified(fixture, revision="v2")
    try:
        check_compatible(spec, v2.spec)
    except IncompatibleEmbeddingError as err:
        rejections.append(f"revision v2, same dimension {v2.spec.dimension}: {err.code} ({err})")
    zero = (0.0,) * spec.dimension
    bad_inputs: list[tuple[str, object]] = [
        ("zero vector", zero),
        ("NaN", (math.nan,) + zero[1:]),
        ("bool", (True,) + zero[1:]),
        ("dimension 4", (1.0, 0.0, 0.0, 0.0)),
    ]
    for label, values in bad_inputs:
        try:
            validate_vector(values, spec.dimension)
        except InvalidVectorError as err:
            rejections.append(f"{label}: {err.code} ({err})")
    try:
        embedder.embed_document("Text that is not in the committed corpus.")
    except UnknownDocumentError as err:
        rejections.append(f"unknown document text: {err.code}")
    check(len(rejections) == 6, "every invalid input is rejected")
    unmapped = embedder.embed_query(NO_EVIDENCE_QUERY)
    check(unmapped.query_match == "reserved_unmapped", "an unlisted query is unmapped")
    orthogonal = max(cosine_similarity(unmapped.vector, tuple(e.vector)) for e in fixture.documents)
    check(orthogonal == 0.0, "the reserved vector is orthogonal to every document vector")
    return [
        "",
        "1. Embedding space (a fixture, not a model: vectors are looked up, never computed)",
        f"   model {spec.model_id} revision {spec.revision}, dimension {spec.dimension}, "
        f"metric {spec.metric}, normalization {spec.normalization}",
        f"   encoders: documents {spec.document_encoder}, queries {spec.query_encoder} "
        f"({spec.query_normalization})",
        f"   identity {spec.identity} (stored with every vector)",
        f"   axes: {axes}",
        f"   {len(fixture.documents)} document vectors keyed by chunk text SHA-256, "
        f"{len(fixture.queries)} query vectors keyed by normalized query text",
        f"   hand check: query {_vec(query.vector)} . purpose chunk "
        "tenant-a/policy-01/v1#section-2",
        f"     {_vec(window)}",
        f"     = 8 / (2 * sqrt(17)) = {by_hand:.6f}; Week 03 cosine_similarity = {computed:.6f}",
        f"   two different dispute queries: cosine {between:.6f} (same direction, same vector)",
        "   rejected before any store sees them:",
        *[f"     {line}" for line in rejections],
        f"   unlisted query -> {unmapped.query_match} vector {_vec(unmapped.vector)}; "
        f"best cosine with any document {orthogonal:.1f}",
    ]


def _respecified(fixture: FixedVectorFixture, **changes: Any) -> FixedVectorFixture:
    data = fixture.model_dump()
    data["spec"] = {**data["spec"], **changes}
    return FixedVectorFixture.model_validate(data, strict=False)


def _vec(vector: Sequence[float]) -> str:
    return "(" + ", ".join(f"{v:g}" for v in vector) + ")"


# --- 2. index and sync ----------------------------------------------------------------------


def _section_sync(index: DocumentIndex, service: RetrievalService) -> list[str]:
    check(not service.is_ready, "a new service is not ready before a sync")
    try:
        service.retrieve(DISPUTE_QUERY, TELLER_A)
        raise DemoCheckError("unexpected outcome: retrieval before sync succeeded")
    except RetrievalUnavailableError as err:
        before = err.reason
    first = service.sync()
    store = service.store
    check(first.record_count == 50 and first.written == 50, "50 chunks projected")
    second = service.sync()
    check(second.written == 0 and second.deleted == 0, "a repeat sync writes nothing")
    check(len(store.ids()) == 50, "no duplicate rows")
    marker = store.marker()
    check(marker is not None and marker.source_fingerprint == first.source_fingerprint, "marker")
    documents = len(index.records())
    return [
        "",
        f"2. Authoritative index and vector sync ({store.backend}, {store.search_kind} search)",
        f"   Week 05 manifest reconciled: {documents} documents, {len(index.chunk_ids())} "
        f"structural-400 chunks, snapshot {first.source_fingerprint[:16]}",
        f"   retrieval before any sync -> unavailable ({before})",
        f"   sync: records={first.record_count} written={first.written} deleted={first.deleted}"
        " -> ready marker written",
        f"   repeat sync: written={second.written} deleted={second.deleted}; "
        f"rows {len(store.ids())} (same IDs, no duplicates)",
        "   stored per row: vector + chunk ID, tenant, document, version, access label, "
        "strategy, hashes, source locator, offsets, spec identity; never text or titles",
    ]


# --- 3. API --------------------------------------------------------------------------------


@contextmanager
def _client(service: RetrievalService, tmp: Path, principal: str | None) -> Iterator[TestClient]:
    def merchant(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"detail": "not used by this demo"})

    settings = Settings(
        db_path=tmp / f"week06-{principal}.sqlite3",
        merchant_service_url="http://merchants.test",
        upstream_retry_delay_s=0.0,
    )
    app = create_app(
        settings,
        merchant_transport=httpx.MockTransport(merchant),
        retrieval_service=service,
        retrieve_principal=principal,
    )
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client


def _post(client: TestClient, body: object, **options: Any) -> httpx.Response:
    return client.post("/retrieve", json=body, **options)


def _sources(data: dict[str, Any]) -> str:
    hits = data["hits"]
    if not hits:
        return "none"
    return ", ".join(
        f"{h['source_locator'].removeprefix('synthetic://')} {h['score']:.3f}" for h in hits
    )


def _section_api(service: RetrievalService, tmp: Path) -> list[str]:
    request = {"query": DISPUTE_QUERY, "top_k": 2}
    with _client(service, tmp, "teller-a") as client:
        response = _post(client, request)
        check(response.status_code == 200, "teller-a retrieval succeeds")
        body = response.json()
        direct = service.retrieve(DISPUTE_QUERY, TELLER_A, 2)
        check(body["data"] == direct.model_dump(mode="json"), "API equals the direct service")
        check("text" not in json.dumps(body["data"]["hits"]), "no text field in hits")
        empty = _post(client, {"query": NO_EVIDENCE_QUERY}).json()
        check(empty["data"]["status"] == "no_evidence" and not empty["data"]["hits"], "empty")
        blank = _post(client, {"query": "   "})
        extra = _post(client, {"query": DISPUTE_QUERY, "tenant_id": "tenant-b"})
        big_k = _post(client, {"query": DISPUTE_QUERY, "top_k": 11})
        for bad in (blank, extra, big_k):
            check(bad.status_code == 422, "malformed requests are 422")
            check(bad.json()["error"]["code"] == "validation_error", "validation code")
        spoof = _post(
            client,
            {"query": DISPUTE_QUERY},
            headers={"X-Principal": "teller-b", "X-Tenant-Id": "tenant-b"},
            params={"tenant_id": "tenant-b", "principal": "payments-a"},
        ).json()
        check(
            all(h["metadata"]["tenant_id"] == "tenant-a" for h in spoof["data"]["hits"]),
            "headers and query parameters cannot change the scope",
        )
        wire_a = _post(client, {"query": WIRE_QUERY}).json()["data"]
        check(wire_a["status"] == "no_evidence", "teller-a gets no restricted wire policy")
        health = client.get("/health").status_code
    with _client(service, tmp, "teller-b") as client:
        tenant_b = _post(client, {"query": DISPUTE_QUERY}).json()["data"]
    check(all(h["metadata"]["tenant_id"] == "tenant-b" for h in tenant_b["hits"]), "tenant-b")
    with _client(service, tmp, "payments-a") as client:
        wire_pa = _post(client, {"query": WIRE_QUERY}).json()["data"]
    check(wire_pa["hits"][0]["metadata"]["access_label"] == "restricted", "restricted granted")
    with _client(service, tmp, "auditor-x") as client:
        unknown = _post(client, {"query": DISPUTE_QUERY})
    check(unknown.status_code == 403, "an unknown server principal is denied")
    pretty = json.dumps(body, indent=2).splitlines()
    return [
        "",
        "3. POST /retrieve (in-process client; principal fixed by the server, a local "
        "simulation, not real authentication)",
        f"   server principal teller-a (tenant-a; internal). Request: {json.dumps(request)}",
        "   Response 200:",
        *[f"     {line}" for line in pretty],
        f"   {json.dumps({'query': NO_EVIDENCE_QUERY})} -> 200 status=no_evidence hits=[]",
        "   blank query / extra field tenant_id / top_k 11 -> 422 validation_error each",
        "   X-Principal and X-Tenant-Id headers, ?tenant_id=tenant-b -> ignored; hits stay "
        "tenant-a",
        f"   {json.dumps({'query': WIRE_QUERY})} as teller-a -> {wire_a['status']} "
        "(nothing says whether a hidden match exists)",
        f"   separate server, principal teller-b: {_sources(tenant_b)}",
        f"   separate server, principal payments-a (restricted granted): {_sources(wire_pa)}",
        f"   separate server, principal auditor-x (not in the directory) -> {unknown.status_code} "
        f"{unknown.json()['error']['code']}",
        f"   GET /health still {health}",
    ]


# --- 4. isolation boundary ------------------------------------------------------------------


class _SpyStore(InMemoryVectorStore):
    """Records what the service asks the store, and can break the contract on purpose."""

    def __init__(self, spec: Any, leak: Callable[[], VectorCandidate] | None = None) -> None:
        super().__init__(spec)
        self.calls: list[dict[str, Any]] = []
        self._leak = leak

    def query(self, query_vector: Any, **kwargs: Any) -> tuple[VectorCandidate, ...]:
        self.calls.append(kwargs)
        found = super().query(query_vector, **kwargs)
        if self._leak is not None:
            return (self._leak(), *found)
        return found


def _copy_corpus(tmp: Path) -> Path:
    """A test-only corpus: tenant-a/policy-01 and an identical copy owned by tenant-c."""
    folder = tmp / "identical-text"
    folder.mkdir()
    source = load_manifest(POLICY_DIR / "manifest.json").documents[0]
    data = (POLICY_DIR / source.path).read_bytes()
    (folder / "a.md").write_bytes(data)
    (folder / "c.md").write_bytes(data)
    copy = source.model_copy(
        update={
            "tenant_id": "tenant-c",
            "owner": "card-operations-c",
            "path": "c.md",
            "source_uri": make_source_uri("tenant-c", "policy-01", 1),
        }
    )
    manifest = PolicyManifest(
        manifest_version="identical-text-v1",
        documents=(source.model_copy(update={"path": "a.md"}), ManifestEntry(**copy.model_dump())),
    )
    (folder / "manifest.json").write_text(manifest.model_dump_json(), encoding="utf-8")
    return folder


def _section_boundary(embedder: FixedVectorEmbedder, tmp: Path) -> list[str]:
    folder = _copy_corpus(tmp)
    twin_index = load_policy_index(folder)
    twin = RetrievalService(twin_index, InMemoryVectorStore(embedder.spec), embedder)
    twin.sync()
    teller_c = AccessScope(
        principal_id="teller-c", tenant_ids=("tenant-c",), access_labels=("internal",)
    )
    as_a = twin.retrieve(DISPUTE_QUERY, TELLER_A)
    as_c = twin.retrieve(DISPUTE_QUERY, teller_c)
    check(all(h.metadata.tenant_id == "tenant-a" for h in as_a.hits), "twin: tenant-a only")
    check(all(h.metadata.tenant_id == "tenant-c" for h in as_c.hits), "twin: tenant-c only")
    check([h.score for h in as_a.hits] == [h.score for h in as_c.hits], "identical scores")
    records = twin.store.records()
    a_vec = records["tenant-a/policy-01/v1/structural-400/0002"].vector
    c_vec = records["tenant-c/policy-01/v1/structural-400/0002"].vector
    check(a_vec == c_vec, "identical text, identical vector")

    index = load_policy_index(POLICY_DIR)
    spy = _SpyStore(embedder.spec)
    service = RetrievalService(index, spy, embedder)
    service.sync()
    granted = service.retrieve(STAFF_QUERY, PAYMENTS_A)
    internal = service.retrieve(STAFF_QUERY, TELLER_A)
    call = spy.calls[-1]
    check(call["scope"] == TELLER_A, "the trusted scope reaches the store")
    eligible = call["eligible_chunk_ids"]
    check(eligible == {c.chunk_id for c in visible_chunks(index, TELLER_A)}, "allowlist")
    restricted_scores = [h.score for h in granted.hits if h.metadata.access_label == "restricted"]
    check(len(internal.hits) == 3, "authorized top-k stays filled")
    check(
        all(h.metadata.access_label == "internal" for h in internal.hits)
        and max(restricted_scores) > internal.hits[1].score,
        "a closer restricted chunk does not crowd out permitted hits",
    )

    forbidden_id = "tenant-a/policy-04/v1/structural-400/0003"
    forbidden = index.records()[3].chunks[3]
    check(forbidden.chunk_id == forbidden_id, "the restricted chunk used for the leak test")
    leak_record = spy.records()[forbidden_id]

    staff_vector = embedder.embed_query(STAFF_QUERY).vector

    def leak() -> VectorCandidate:
        score = cosine_similarity(staff_vector, leak_record.vector)
        return VectorCandidate(metadata=leak_record.metadata, similarity=score)

    resolved: list[str] = []
    leaky = RetrievalService(
        index,
        _SpyStore(embedder.spec, leak=leak),
        embedder,
        text_resolver=lambda chunk: resolved.append(chunk.chunk_id) or chunk.text,
    )
    leaky.sync()
    try:
        leaky.retrieve_context(STAFF_QUERY, TELLER_A)
        raise DemoCheckError("unexpected outcome: a leaked candidate was accepted")
    except RetrievalUnavailableError as err:
        leak_reason = err.reason
    check(not resolved, "the text resolver never ran for the rejected batch")
    _, context = service.retrieve_context(STAFF_QUERY, TELLER_A)
    check(all(item.trust == "untrusted_document_text" for item in context), "context labeled")
    return [
        "",
        "4. Isolation boundary (filters applied in the store, checked again in the service)",
        "   test-only corpus: tenant-a/policy-01 and a byte-identical copy owned by tenant-c",
        f"     teller-a: {_hit_ids(as_a)}",
        f"     teller-c (test-only scope): {_hit_ids(as_c)}",
        "     identical text -> identical vectors and scores, but each scope sees its own tenant",
        f"   spy store, query {STAFF_QUERY!r} as teller-a:",
        f"     store received scope=teller-a tenants={list(call['scope'].tenant_ids)} "
        f"labels={list(call['scope'].access_labels)} and {len(eligible)} allowed chunk IDs "
        f"(the scope's own visible set); top_k={call['top_k']} min_score={call['min_score']}",
        f"     payments-a (restricted granted): {_hit_ids(granted)}",
        f"     teller-a: {_hit_ids(internal)}",
        "     closer restricted chunks were never scored for teller-a; top 3 stays filled",
        "   backend that returns a restricted candidate outside the allowlist:",
        f"     -> unavailable ({leak_reason}); text resolver calls: {len(resolved)}; "
        "nothing partial returned",
        f"   resolved context for permitted hits only: {len(context)} items, "
        f"trust={context[0].trust}",
    ]


def _hit_ids(result: RetrievalResult) -> str:
    if not result.hits:
        return result.status
    return ", ".join(f"{h.chunk_id} {h.score:.3f}" for h in result.hits)


# --- 5. lifecycle ---------------------------------------------------------------------------


class _FailingStore(InMemoryVectorStore):
    """Fails the next upsert once, like an interrupted write."""

    fail_next = False

    def upsert(self, records: Any) -> int:
        if self.fail_next:
            self.fail_next = False
            raise VectorStoreError("simulated interrupted write")
        return super().upsert(records)


def _unavailable(service: RetrievalService, scope: AccessScope = TELLER_A) -> str:
    try:
        service.retrieve(DISPUTE_QUERY, scope)
    except RetrievalUnavailableError as err:
        return err.reason
    raise DemoCheckError("unexpected outcome: a stale index answered")


def _section_lifecycle(embedder: FixedVectorEmbedder) -> list[str]:
    variants = load_manifest(POLICY_DIR / "variants.json")
    manifest = load_manifest(POLICY_DIR / "manifest.json")
    v2 = next(e for e in variants.documents if e.path.endswith("policy-01-v2.md"))
    edited = next(e for e in variants.documents if e.path.endswith("policy-01-v1-edited.md"))
    index = load_policy_index(POLICY_DIR)
    store = _FailingStore(embedder.spec)
    service = RetrievalService(index, store, embedder)
    service.sync()
    out = ["", "5. Lifecycle: the vector store follows the authoritative index"]

    probe = DocumentIndex()
    probe.ingest_file(manifest.documents[0], POLICY_DIR)
    try:
        index.ingest_file(edited, POLICY_DIR)
        raise DemoCheckError("unexpected outcome: conflicting bytes were accepted")
    except IngestionError as err:
        rejected = err.code
    check(service.is_ready, "a rejected replacement keeps the old version serving")
    still = service.retrieve(DISPUTE_QUERY, TELLER_A)
    check(still.hits[0].metadata.version == 1, "v1 still served")
    out.append(
        f"   v1 with edited bytes -> rejected ({rejected}); index unchanged, still ready, "
        f"serving v{still.hits[0].metadata.version}"
    )

    update = index.ingest_file(v2, POLICY_DIR)
    stale = _unavailable(service)
    report = service.sync()
    after = service.retrieve(ESCALATION_QUERY, TELLER_A)
    check(not [c for c in store.ids() if c.startswith("tenant-a/policy-01/v1/")], "no v1 rows")
    check(after.hits[0].chunk_id == "tenant-a/policy-01/v2/structural-400/0006", "v2 hit")
    out += [
        f"   ingest v2 ({update.action}, {len(update.chunks_removed)} v1 chunks out, "
        f"{len(update.chunks_added)} v2 chunks in) -> retrieval unavailable ({stale}) until sync",
        f"   sync: written={report.written} deleted={report.deleted}; v1 rows left: 0",
        f"   {ESCALATION_QUERY!r} -> {after.hits[0].chunk_id} {after.hits[0].score:.3f}",
    ]

    relabel = v2.model_copy(update={"access_label": "restricted"})
    changed = index.ingest_file(ManifestEntry(**relabel.model_dump()), POLICY_DIR)
    stale = _unavailable(service)
    report = service.sync()
    teller = service.retrieve(ESCALATION_QUERY, TELLER_A)
    payments = service.retrieve(ESCALATION_QUERY, PAYMENTS_A)
    check(changed.action == "metadata_updated", "relabel is a metadata update")
    check(all(h.document_id != "policy-01" for h in [x.metadata for x in teller.hits]), "hidden")
    check(payments.hits[0].chunk_id == after.hits[0].chunk_id, "same chunk ID after relabel")
    out += [
        f"   relabel v2 internal -> restricted ({changed.action}, same bytes and chunk IDs)"
        f" -> unavailable ({stale}); sync written={report.written} deleted={report.deleted}",
        f"     teller-a: {_hit_ids(teller)}",
        f"     payments-a: {payments.hits[0].chunk_id} {payments.hits[0].score:.3f} "
        f"(label {payments.hits[0].metadata.access_label})",
    ]

    index.block("tenant-a", "policy-01")
    stale = _unavailable(service, PAYMENTS_A)
    report = service.sync()
    again = index.ingest_file(ManifestEntry(**relabel.model_dump()), POLICY_DIR)
    service.sync()
    rows = [c for c in store.ids() if c.startswith("tenant-a/policy-01/")]
    blocked_result = service.retrieve(ESCALATION_QUERY, PAYMENTS_A)
    check(not rows and again.action == "unchanged", "blocked rows removed and block is sticky")
    out += [
        f"   block tenant-a/policy-01 -> unavailable ({stale}); sync deleted={report.deleted}; "
        f"re-ingest ({again.action}) keeps it blocked; rows left: {len(rows)}",
        f"     payments-a: {_hit_ids(blocked_result)}",
    ]

    removed = index.delete("tenant-b", "policy-01")
    stale = _unavailable(service, TELLER_B)
    report = service.sync()
    gone = service.retrieve(DISPUTE_QUERY, TELLER_B)
    check(not any(h.document_id == "policy-01" for h in [x.metadata for x in gone.hits]), "gone")
    out += [
        f"   delete tenant-b/policy-01 ({len(removed.chunk_ids)} chunks) -> unavailable "
        f"({stale}); sync deleted={report.deleted}",
        f"     teller-b {DISPUTE_QUERY!r}: {_hit_ids(gone)}",
    ]

    index.ingest_file(manifest.documents[5], POLICY_DIR)
    store.fail_next = True
    try:
        service.sync()
        raise DemoCheckError("unexpected outcome: an interrupted sync succeeded")
    except SyncError as err:
        failure = err.reason
    check(store.marker() is None and not service.is_ready, "failed sync leaves no marker")
    interrupted = _unavailable(service, TELLER_B)
    recovered = service.sync()
    check(service.is_ready, "an explicit sync recovers")
    out += [
        f"   re-add tenant-b/policy-01, interrupted sync -> SyncError ({failure}); "
        f"marker cleared; retrieval unavailable ({interrupted})",
        f"   explicit re-sync: written={recovered.written} deleted={recovered.deleted} -> ready",
    ]
    return out


# --- 6. 15-case comparison ------------------------------------------------------------------


def _brief(summary: MethodSummary) -> str:
    return (
        f"hit@3 {summary.hit_cases}/{summary.nonempty_cases}, abstention "
        f"{summary.abstained_cases}/{summary.empty_cases}, forbidden {summary.forbidden_results}"
    )


def _summary_line(name: str, summary: MethodSummary) -> str:
    return (
        f"   {name:<8} source hit@3 {summary.hit_cases}/{summary.nonempty_cases}, "
        f"recall@3 sum {summary.recall_sum:.1f}/{summary.nonempty_cases}, "
        f"correct abstention {summary.abstained_cases}/{summary.empty_cases}, "
        f"forbidden results {summary.forbidden_results} in {summary.checked_cases} cases"
    )


def _cell(
    source_ids: Sequence[str], chunk_ids: Sequence[str], scores: Sequence[float], dense: bool
) -> str:
    if not chunk_ids:
        return "no_evidence" if dense else "(empty)"
    parts = []
    for chunk_id, score in zip(chunk_ids, scores, strict=True):
        short = chunk_id.replace("/structural-400/", "#")
        parts.append(f"{short}={score:.3f}" if dense else f"{short}={int(score)}")
    return " ".join(parts)


def _section_comparison(
    index: DocumentIndex, service: RetrievalService, embedder: FixedVectorEmbedder
) -> list[str]:
    cases = load_cases()
    check(len(cases) == 15, "exactly 15 cases")
    first = run_comparison(cases, index, service, SIMULATED_PRINCIPALS)
    rerun_index = load_policy_index(POLICY_DIR)
    rerun_service = RetrievalService(
        rerun_index, InMemoryVectorStore(embedder.spec), FixedVectorEmbedder.from_fixture()
    )
    rerun_service.sync()
    second = run_comparison(cases, rerun_index, rerun_service, SIMULATED_PRINCIPALS)
    check(first == second and first.digest() == second.digest(), "repeat run is identical")
    check(first.lexical.forbidden_results == 0 and first.dense.forbidden_results == 0, "none")
    return [
        "",
        "6. Lexical (Week 05 distinct-term overlap) vs dense (fixed vectors, cosine >= 0.25), "
        "top_k=3, same corpus and scopes",
        "   Illustrative only: hand-authored vectors on a synthetic corpus; scores use",
        "   different scales and are never compared as numbers. No method is expected to win.",
        *_rows(first),
        _summary_line("lexical", first.lexical),
        _summary_line("dense", first.dense),
        f"   repeat run on a fresh index, store and embedder: identical rows, digest "
        f"{first.digest()[:16]}",
    ]


def _rows(report: ComparisonReport) -> list[str]:
    lines: list[str] = []
    for row in report.rows:
        expected = ", ".join(s.removeprefix("synthetic://") for s in row.expected) or "none"
        lines.append(f"   {row.case_id} [{row.principal}, {row.category}] {row.query!r}")
        lines.append(f"     expected: {expected}")
        for name, outcome, dense in (("lexical", row.lexical, False), ("dense", row.dense, True)):
            if outcome.hit is not None:
                verdict = f"hit={'yes' if outcome.hit else 'no'} recall={outcome.recall:.2f}"
            else:
                verdict = f"abstained={'yes' if outcome.abstained else 'no'}"
            cell = _cell(outcome.source_ids, outcome.chunk_ids, outcome.scores, dense)
            lines.append(f"     {name:<8}{verdict:<22}{cell}")
    return lines


# --- 7. optional Chroma ---------------------------------------------------------------------


def _section_chroma(tmp: Path) -> list[str]:
    from agentic_ai_lab.rag.vector_store import ChromaVectorStore

    embedder = FixedVectorEmbedder.from_fixture()
    path = tmp / "chroma"
    index = load_policy_index(POLICY_DIR)
    store = ChromaVectorStore.open(path, embedder.spec)
    try:
        service = RetrievalService(index, store, embedder)
        first = service.sync()
        result = service.retrieve(DISPUTE_QUERY, TELLER_A)
        query = store.last_query or {}
        repeat = service.sync()
        count = len(store.ids())
        stored_text = store.stored_document_count()
    finally:
        store.close()
    check(query.get("include") == ["metadatas", "distances"], "no documents requested")
    check(stored_text == 0, "Chroma holds no document text")
    check(repeat.written == 0 and count == 50, "repeat upsert does not duplicate")
    exact = RetrievalService(
        load_policy_index(POLICY_DIR), InMemoryVectorStore(embedder.spec), embedder
    )
    exact.sync()
    check(result.hits == exact.retrieve(DISPUTE_QUERY, TELLER_A).hits, "same hits as exact")

    reopened = ChromaVectorStore.open(path, embedder.spec)
    try:
        service = RetrievalService(index, reopened, embedder)
        service.verify()
        after_reopen = service.retrieve(DISPUTE_QUERY, TELLER_A)
        check(after_reopen.hits == result.hits, "same ranked IDs after reopen")
        as_b = service.retrieve(DISPUTE_QUERY, TELLER_B)
        comparison = run_comparison(load_cases(), index, service, SIMULATED_PRINCIPALS)
        removed = index.delete("tenant-a", "policy-01")
        stale = _unavailable(service)
        deleted = service.sync()
    finally:
        reopened.close()
    check(all(h.metadata.tenant_id == "tenant-b" for h in as_b.hits), "tenant filter")

    third = ChromaVectorStore.open(path, embedder.spec)
    try:
        service = RetrievalService(index, third, embedder)
        service.verify()
        rows = [c for c in third.ids() if c.startswith("tenant-a/policy-01/")]
        after_delete = service.retrieve(DISPUTE_QUERY, TELLER_A)
    finally:
        third.close()
    check(not rows and after_delete.status == "no_evidence", "deleted rows gone after reopen")
    check(comparison.dense.forbidden_results == 0, "no forbidden results on Chroma")
    exact_rows = run_comparison(load_cases(), exact.index, exact, SIMULATED_PRINCIPALS).rows
    same_rows = [r.dense for r in comparison.rows] == [r.dense for r in exact_rows]

    v2_spec = _respecified(embedder.fixture, revision="v2").spec
    try:
        ChromaVectorStore.open(path, v2_spec).close()
        raise DemoCheckError("unexpected outcome: a v2 spec opened a v1 collection")
    except CollectionSpecMismatchError as err:
        mismatch = err.code
    fresh_index = load_policy_index(POLICY_DIR)
    stale_reopen = ChromaVectorStore.open(path, embedder.spec)
    try:
        try:
            RetrievalService(fresh_index, stale_reopen, embedder).verify()
            raise DemoCheckError("unexpected outcome: a stale collection was accepted")
        except RetrievalUnavailableError as err:
            refused = err.reason
    finally:
        stale_reopen.close()
    import chromadb

    where = json.dumps(query.get("where"))
    return [
        "",
        f"7. Optional Chroma store (chromadb {chromadb.__version__}, local PersistentClient in a"
        " temporary directory, removed at exit)",
        "   collection: cosine HNSW space (approximate search), embedding_function=None, "
        "anonymized_telemetry=False; vectors supplied from the fixture",
        f"   sync: records={first.record_count} written={first.written}; repeat sync written="
        f"{repeat.written}; rows {count}",
        f"   query for teller-a: ids allowlist of {len(query.get('ids', []))} chunk IDs, "
        f"n_results={query.get('n_results')}, include={query.get('include')}",
        f"     where={where}",
        f"     -> {_hit_ids(result)}",
        "     same ranked IDs as the exact store (the service re-scores with the exact cosine)",
        "   stored documents: none (every row has document=None)",
        f"   close, reopen a new client on the same path, verify against the index: "
        f"{_hit_ids(after_reopen)}",
        f"   same query as teller-b: {_hit_ids(as_b)}",
        f"   15-case dense run on the reopened collection: {_brief(comparison.dense)}; "
        f"rows identical to the exact store: {'yes' if same_rows else 'no'}",
        f"   delete tenant-a/policy-01 ({len(removed.chunk_ids)} chunks) -> unavailable ({stale});"
        f" sync deleted={deleted.deleted}",
        f"   close, reopen, verify: tenant-a/policy-01 rows {len(rows)}; teller-a "
        f"{DISPUTE_QUERY!r} -> {after_delete.status}",
        f"   reopen with revision v2 spec -> refused ({mismatch}); nothing reset",
        f"   reopen against an index that still has the deleted document -> refused ({refused})",
    ]


# --- footer ----------------------------------------------------------------------------------


def _check_logs(logs: _Capture) -> None:
    corpus = load_policy_index(POLICY_DIR)
    texts = [chunk.text for record in corpus.records() for chunk in record.chunks]
    leaked = [m for m in logs.messages for t in texts if t[:40] in m]
    check(not leaked, "no log message contains document text")
    check(
        not any("tenant-a/policy-04" in m for m in logs.messages if "retrieve" in m),
        "retrieval logs never name a restricted chunk",
    )


def _footer(use_chroma: bool) -> list[str]:
    store = (
        "exact in-memory store and a local Chroma collection"
        if use_chroma
        else ("exact in-memory store only (add --store chroma for the optional local Chroma check)")
    )
    return [
        "",
        f"Store modes run: {store}.",
        "Limitations: fixed vectors from a hand-written lexicon, not a learned model; a cosine",
        "is a direction score, not a probability or a fact; tiny synthetic corpus; simulated",
        "principals, not real authentication; HNSW recall and speed are not measured; no",
        "generation. A real embedding model was NOT_RUN.",
        "",
        "Demo complete: every expected outcome matched.",
    ]


if __name__ == "__main__":
    raise SystemExit(main())
