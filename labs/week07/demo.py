"""Week 07 demo: hybrid retrieval, simulated reranking and grounded answers.

Run with: uv run --locked python -m labs.week07.demo
Deterministic output only (no timing section):
    uv run --locked python -m labs.week07.demo --no-timings

Everything uses the committed Week 05 synthetic policies, the Week 06 illustrative fixed
vectors, a standard-library BM25, the SIMULATED fixture reranker and the Week 04 scripted
mock provider. No network, no model, no API key and no randomness. Every expected outcome is
checked before anything is printed: an unexpected result prints one error line and exits 1,
never a success banner. Only the final timing section changes between runs: it holds
measured local wall time of Python code, not model latency.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import platform
import sys
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import date
from fractions import Fraction
from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient

from agentic_ai_lab.api.main import create_app
from agentic_ai_lab.api.settings import Settings
from agentic_ai_lab.models.mock_provider import MockProvider, MockScenario, scenario
from agentic_ai_lab.models.provider import Provider
from agentic_ai_lab.models.strict_json import FixtureError
from agentic_ai_lab.rag.access import AccessScope, visible_chunks
from agentic_ai_lab.rag.answer import (
    ANSWER_PROMPT_VERSION,
    ANSWER_SCHEMA_VERSION,
    DEFAULT_ANSWER_SCRIPTS_PATH,
    AnswerRun,
    AnswerScripts,
    GroundedAnswerService,
    PipelineConfig,
    StaleEvidenceError,
)
from agentic_ai_lab.rag.context import pack_context
from agentic_ai_lab.rag.documents import (
    ManifestEntry,
    PolicyManifest,
    make_source_uri,
    sha256_digest,
)
from agentic_ai_lab.rag.embeddings import DEFAULT_VECTORS_PATH, EmbeddingError, FixedVectorEmbedder
from agentic_ai_lab.rag.errors import IngestionError
from agentic_ai_lab.rag.hybrid import HybridConfig, HybridRetriever, reciprocal_rank_fusion
from agentic_ai_lab.rag.hybrid_experiment import (
    CONFIGS,
    DEFAULT_HYBRID_CASES_PATH,
    HybridReport,
    load_hybrid_cases,
    measure_stage_timings,
    run_hybrid_comparison,
)
from agentic_ai_lab.rag.identity import SIMULATED_PRINCIPALS, RequestContext
from agentic_ai_lab.rag.ingestion import DocumentIndex
from agentic_ai_lab.rag.lexical import TOKENIZER_VERSION, BM25Index, bm25_search, tokenize
from agentic_ai_lab.rag.query_rewriting import (
    DEFAULT_VARIANTS_PATH,
    FixtureRewriter,
    retrieve_variants,
)
from agentic_ai_lab.rag.reranking import (
    DEFAULT_RERANKER_SCORES_PATH,
    FixtureReranker,
    RerankError,
    RerankScore,
    document_vectors,
    mmr_select,
    rerank,
)
from agentic_ai_lab.rag.retrieval import (
    DEFAULT_POLICY_DIR,
    RetrievalService,
    SyncError,
    load_policy_index,
)
from agentic_ai_lab.rag.vector_store import InMemoryVectorStore

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_FILES = (
    DEFAULT_POLICY_DIR / "manifest.json",
    DEFAULT_VECTORS_PATH,
    DEFAULT_HYBRID_CASES_PATH,
    DEFAULT_RERANKER_SCORES_PATH,
    DEFAULT_VARIANTS_PATH,
    DEFAULT_ANSWER_SCRIPTS_PATH,
)
DISPUTE_QUERY = "card dispute window calendar days"
STAFF_QUERY = "Which tasks need two staff members?"
MORTGAGE_QUERY = "What is the mortgage interest rate for first-time buyers?"
CONFLICT_QUERY = "Within how many calendar days must a dispute be reported?"
WIRE_QUERY = "wire transfer daily limit dual approval"
TELLER_A = SIMULATED_PRINCIPALS["teller-a"]
PAYMENTS_A = SIMULATED_PRINCIPALS["payments-a"]
TIMING_REPETITIONS = 5
USAGE = "usage: python -m labs.week07.demo [--no-timings]"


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
    logger = logging.getLogger("agentic_ai_lab")
    saved = (logger.level, logger.propagate)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    try:
        yield handler
    finally:
        logger.removeHandler(handler)
        logger.setLevel(saved[0])
        logger.propagate = saved[1]


def short(chunk_id: str) -> str:
    """`tenant-a/policy-01/v1/structural-400/0002` -> `a/policy-01#2` for compact tables."""
    tenant, policy, _, _, ordinal = chunk_id.split("/")
    return f"{tenant[-1]}/{policy}#{int(ordinal)}"


def ids(chunk_ids: Sequence[str]) -> str:
    return "[" + ", ".join(short(i) for i in chunk_ids) + "]"


def context(scope: AccessScope) -> RequestContext:
    return RequestContext(principal_id=scope.principal_id, scope=scope)


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args not in ([], ["--no-timings"]):
        print(USAGE, file=sys.stderr)
        return 2
    timings = args == []
    try:
        with _captured_logs() as logs, tempfile.TemporaryDirectory() as tmp:
            lines, service, report = _build(Path(tmp))
            _check_logs(logs, service)
            lines += _footer(report)
            if timings:
                lines += _section_timings(service)
    except (IngestionError, FixtureError, EmbeddingError, SyncError) as err:
        print(f"error: {type(err).__name__}: {err}", file=sys.stderr)
        return 1
    except DemoCheckError as err:
        print(f"error: {err}; check the fixtures in fixtures/rag", file=sys.stderr)
        return 1
    print("\n".join(lines))
    return 0


def _service() -> GroundedAnswerService:
    embedder = FixedVectorEmbedder.from_fixture()
    dense = RetrievalService(load_policy_index(), InMemoryVectorStore(embedder.spec), embedder)
    dense.sync()
    return GroundedAnswerService(
        retriever=HybridRetriever(dense),
        scripts=AnswerScripts.from_fixture(),
        reranker=FixtureReranker.from_fixture(),
    )


def _build(tmp: Path) -> tuple[list[str], GroundedAnswerService, HybridReport]:
    out = [
        "Week 07: hybrid retrieval, reranking and grounded answers",
        "synthetic corpus | illustrative fixed vectors (not a learned model) | standard-library"
        " BM25 | SIMULATED reranker (fixture scores, not a model) | scripted mock generation |"
        " no network | no model | no key",
        "Fixtures:",
    ]
    for path in FIXTURE_FILES:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        out.append(f"  {path.relative_to(REPO_ROOT)} sha256 {digest}")
    service = _service()
    out += _section_bm25(service, tmp)
    out += _section_rrf(service)
    out += _section_rerank(service)
    out += _section_rewrite(service)
    out += _section_context(service)
    out += _section_answers(service)
    out += _section_api(tmp)
    lines, report = _section_comparison(service)
    out += lines
    return out, service, report


# --- 1. BM25 ---------------------------------------------------------------------------------


def _section_bm25(service: GroundedAnswerService, tmp: Path) -> list[str]:
    index = service.retriever.index
    tokens = tokenize("Invoice INV-2026-0042: 10,000.00 for CAFÉ Rewards, within 60 days.")
    check(
        tokens == ("invoice", "inv-2026-0042", "10,000.00", "café", "rewards", "60", "days"),
        "the tokenizer keeps identifiers and amounts whole",
    )
    # Hand check on three tiny chunks, without the corpus.
    hand = _hand_chunks(tmp)
    bm25 = BM25Index(hand)
    scores = {c.text: s for s, c in bm25.score_all("fee waiver")}
    norm = 0.25 + 0.75 * 3 / (8 / 3)
    by_hand = math.log(1.6) * 4.4 / (2 + 1.2 * norm) + math.log(8 / 3) * 2.2 / (1 + 1.2 * norm)
    check(abs(scores["fee fee waiver"] - by_hand) < 1e-12, "BM25 equals the hand calculation")
    exact = bm25_search(index, TELLER_A, "teller drawer 8,000.00")
    check(exact.hits[0].chunk_id.endswith("policy-05/v1/structural-400/0001"), "exact amount")
    mismatch = bm25_search(index, TELLER_A, "contest unrecognised purchase")
    check(mismatch.status == "no_evidence", "a paraphrase with no shared token scores zero")
    restricted_payments = bm25_search(index, PAYMENTS_A, "limit of 10,000.00")
    restricted_teller = bm25_search(index, TELLER_A, "limit of 10,000.00")
    check(restricted_payments.hits[0].chunk_id.startswith("tenant-a/policy-04/"), "payments")
    check(
        [short(h.chunk_id) for h in restricted_teller.hits] == ["a/policy-05#1"],
        "teller-a only sees a word overlap on 'limit'",
    )
    return [
        "",
        f"1. BM25 sparse retrieval (tokenizer {TOKENIZER_VERSION}, k1 1.2, b 0.75)",
        f"   tokens of 'Invoice INV-2026-0042: 10,000.00 for CAFÉ Rewards, within 60 days.':"
        f" {list(tokens)}",
        "   hand check: chunks 'Alpha Doc' (2 tokens), 'fee fee waiver' (3),"
        " 'fee schedule review' (3); N 3, avgdl 8/3",
        "     idf(fee) = ln 1.6, idf(waiver) = ln(8/3), length factor 1.09375",
        f"     score('fee waiver', 'fee fee waiver') by hand {by_hand:.7f} = BM25Index"
        f" {scores['fee fee waiver']:.7f}",
        f"   exact amount 'teller drawer 8,000.00' (teller-a): {short(exact.hits[0].chunk_id)}"
        f" bm25 {exact.hits[0].score:.4f}",
        "   lexical mismatch 'contest unrecognised purchase' (teller-a): no_evidence"
        " (BM25 matches words, not meaning)",
        f"   'limit of 10,000.00' payments-a: {_bm25_hits(restricted_payments.hits)}",
        f"   'limit of 10,000.00' teller-a:   {_bm25_hits(restricted_teller.hits)}"
        " (the restricted amount is never scored; 'limit' still matches the cash policy)",
        "   statistics (N, df, avgdl) come only from the chunks the scope may see",
    ]


def _bm25_hits(hits: Sequence[Any]) -> str:
    return ", ".join(f"{short(h.chunk_id)} bm25 {h.score:.4f}" for h in hits) or "no_evidence"


def _hand_chunks(tmp: Path) -> tuple[Any, ...]:
    folder = tmp / "hand"
    folder.mkdir()
    data = b"Alpha Doc\n\nfee fee waiver\n\nfee schedule review"
    (folder / "hand.txt").write_bytes(data)
    entry = ManifestEntry.model_validate(
        {
            "tenant_id": "tenant-t",
            "document_id": "policy-90",
            "version": 1,
            "title": "Hand check",
            "owner": "demo",
            "access_label": "internal",
            "revision_date": date(2026, 12, 1),
            "media_type": "text/plain",
            "path": "hand.txt",
            "source_uri": make_source_uri("tenant-t", "policy-90", 1),
            "content_hash": sha256_digest(data),
        }
    )
    index = DocumentIndex()
    index.reconcile(PolicyManifest(manifest_version="hand-v1", documents=(entry,)), folder)
    scope = AccessScope(
        principal_id="demo-t", tenant_ids=("tenant-t",), access_labels=("internal",)
    )
    return visible_chunks(index, scope)


# --- 2. RRF ----------------------------------------------------------------------------------


def _section_rrf(service: GroundedAnswerService) -> list[str]:
    fused = reciprocal_rank_fusion({"dense": ["A", "B", "C"], "sparse": ["B", "C", "D"]}, 60)
    check([i.chunk_id for i in fused] == ["B", "C", "A", "D"], "hand RRF order")
    check(fused[0].exact == Fraction(1, 62) + Fraction(1, 61), "hand RRF value")
    result = service.retriever.retrieve(STAFF_QUERY, PAYMENTS_A, HybridConfig(top_k=5))
    check(result.candidates[0].chunk_id == result.sparse[0].chunk_id, "BM25 rank 1 leads")
    lines = [
        "",
        "2. Reciprocal rank fusion (k 60; ranks only, native scores never added)",
        "   by hand: dense [A, B, C] + sparse [B, C, D]",
    ]
    for item in fused:
        parts = " + ".join(f"1/(60+{r})" for r in item.ranks.values())
        lines.append(f"     {item.chunk_id} = {parts} = {item.score:.6f}")
    lines += [
        f"   '{STAFF_QUERY}' (payments-a), branch depth 10, top 5:",
        f"     dense (cosine): {_branch(result.dense[:5])}",
        f"     bm25:           {_branch(result.sparse[:5])}",
        "     fused:",
    ]
    for c in result.candidates:
        lines.append(
            f"       {c.rank}. {short(c.chunk_id)} rrf {c.rrf_score:.6f} "
            f"(dense rank {c.dense_rank or '-'}, bm25 rank {c.sparse_rank or '-'})"
        )
    return lines


def _branch(hits: Sequence[Any]) -> str:
    return ", ".join(f"{short(h.chunk_id)} {h.score:.3f}" for h in hits) or "(empty)"


# --- 3. reranking and MMR --------------------------------------------------------------------


def _section_rerank(service: GroundedAnswerService) -> list[str]:
    retriever = service.retriever
    reranker = service.reranker
    assert isinstance(reranker, FixtureReranker)
    scoped = retriever.retrieve_scoped(DISPUTE_QUERY, TELLER_A, HybridConfig(top_k=5))
    ranked = rerank(scoped, DISPUTE_QUERY, reranker, pool_size=5, top_k=3)
    check(ranked.mode == "simulated" and not ranked.real_model, "the reranker is simulated")
    narrow = rerank(scoped, DISPUTE_QUERY, reranker, pool_size=1, top_k=1)
    check(len(narrow.candidates) == 1, "a pool of one keeps one candidate")

    class Duplicating:
        name = "demo-broken"
        mode = "simulated"
        score_range = (0.0, 1.0)

        def score(self, query: str, pool: Sequence[Any]) -> list[RerankScore]:
            first = RerankScore(pool[0].chunk_id, pool[0].content_hash, 0.9)
            return [first] * len(pool)

    try:
        rerank(scoped, DISPUTE_QUERY, Duplicating(), pool_size=5, top_k=3)
        rejected = "accepted"
    except RerankError as err:
        rejected = f"RerankError ({err.reason})"
    check(rejected == "RerankError (invalid_output)", "duplicate reranker output is rejected")
    pool_ids = [c.chunk_id for c in ranked.candidates]
    spec = retriever.dense.store.spec
    vectors = document_vectors(
        [scoped.chunks[c.chunk_id] for c in scoped.result.candidates],
        retriever.dense.embedder,
        spec,
    )
    order = [
        c.chunk_id for c in rerank(scoped, DISPUTE_QUERY, reranker, pool_size=5, top_k=5).candidates
    ]
    mmr = mmr_select(order, vectors, dimension=spec.dimension, lambda_=0.7, k=3)
    toy = mmr_select(
        ["A", "B", "C"],
        {"A": (1.0, 0.0), "B": (1.0, 0.0), "C": (0.0, 1.0)},
        dimension=2,
        lambda_=0.7,
    )
    check(toy.selected == ("A", "C", "B"), "MMR picks the diverse candidate")
    lines = [
        "",
        f"3. Reranking: mode {ranked.mode}, reranker {ranked.reranker}, real model: no",
        f"   {ranked.note}; its timing is Python overhead, not cross-encoder latency",
        f"   '{DISPUTE_QUERY}' (teller-a), pool 5 -> top 3:",
        f"     before (fused): {ids([c.chunk_id for c in scoped.result.candidates])}",
    ]
    for c in ranked.candidates:
        lines.append(
            f"     {c.rank}. {short(c.chunk_id)} simulated score {c.rerank_score:.2f}"
            f" (fused rank {c.input_rank})"
        )
    lines += [
        f"   pool 1: {ids([c.chunk_id for c in narrow.candidates])} (a/policy-01#3 has a fixture"
        " score of 0.6 but is outside the pool; reranking cannot recover it)",
        f"   duplicate IDs from a reranker: {rejected}, nothing partial is used",
        "   MMR toy: A and B identical, C orthogonal, lambda 0.7:",
    ]
    for step in toy.steps:
        lines.append(
            f"     pick {step.chunk_id}: relevance {step.relevance:.4f}, redundancy"
            f" {step.redundancy:.4f}, mmr {step.mmr_score:.4f}"
        )
    lines.append(
        f"   MMR on the reranked pool (lambda 0.7, Week 06 document vectors): {ids(mmr.selected)}"
        f" vs reranked top 3 {ids(pool_ids)}"
    )
    return lines


# --- 4. query rewriting ----------------------------------------------------------------------


def _section_rewrite(service: GroundedAnswerService) -> list[str]:
    rewriter = FixtureRewriter.from_fixture()
    lines = ["", "4. Query variants (deterministic fixture, not LLM rewriting; max 3 extra)"]
    for original in (
        "Café Rewards payout when an account closes in March",
        "wire transfer limit 10,000.00 per business day",
    ):
        plan = rewriter.plan(original)
        lines.append(f"   '{original}' required constraints {list(plan.constraints)}")
        for variant in plan.variants:
            outcome = "used" if variant.accepted else f"rejected ({variant.rejection})"
            missing = f" missing {list(variant.missing)}" if variant.missing else ""
            lines.append(
                f"     {variant.position}. {variant.kind}: '{variant.text}' -> {outcome}{missing}"
            )
    plan = rewriter.plan("wire transfer limit 10,000.00 per business day")
    check(len(plan.accepted) == 2, "the identifier-dropping rewrite is rejected")
    for scope in (TELLER_A, PAYMENTS_A):
        merged = retrieve_variants(service.retriever, plan, scope).result
        allowed = {c.chunk_id for c in visible_chunks(service.retriever.index, scope)}
        check({c.chunk_id for c in merged.candidates} <= allowed, "variants stay in scope")
        lines.append(
            f"   merged over {len(merged.runs)} variants, {scope.principal_id}:"
            f" {ids([c.chunk_id for c in merged.candidates])}"
        )
    lines.append("   every variant ran with the identical server-owned scope object")
    return lines


# --- 5. context packing ----------------------------------------------------------------------


def _section_context(service: GroundedAnswerService) -> list[str]:
    scoped, trace = service.select(DISPUTE_QUERY, TELLER_A, PipelineConfig())
    wide = pack_context(trace.selected_chunk_ids, scoped.chunks, principal_id="teller-a")
    tight = pack_context(
        trace.selected_chunk_ids, scoped.chunks, principal_id="teller-a", character_budget=120
    )
    check(wide.truncated_excerpts == 0 and tight.truncated_excerpts == 1, "tight budget clips")
    check(tight.excerpts[0].chunk_id == trace.selected_chunk_ids[0], "identity is kept")
    lines = ["", f"5. Context packing ({wide.budget_note})"]
    for label, packed in (("budget 900", wide), ("budget 120", tight)):
        detail = ", ".join(
            f"{short(e.chunk_id)} {e.char_count} chars{' truncated' if e.truncated else ''}"
            for e in packed.excerpts
        )
        lines.append(
            f"   {label}: {detail}; used {packed.characters_used}, omitted"
            f" {packed.omitted_for_budget}, duplicates removed {packed.duplicates_removed}"
        )
    return lines


# --- 6. grounded answers ---------------------------------------------------------------------


def _scripted(reply: dict[str, Any]) -> MockScenario:
    step = {
        "kind": "result",
        "content": [{"type": "text", "text": json.dumps(reply)}],
        "stop_reason": "complete",
        "usage": {"input_tokens": None, "output_tokens": None, "source": "mock"},
    }
    return scenario("demo-reply", [step])


def _with(service: GroundedAnswerService, reply: dict[str, Any]) -> GroundedAnswerService:
    fixed = _scripted(reply)

    def factory(_: MockScenario) -> Provider:
        return MockProvider(fixed)

    return GroundedAnswerService(
        retriever=service.retriever,
        scripts=service.scripts,
        reranker=service.reranker,
        provider_factory=factory,
    )


def _run(service: GroundedAnswerService, query: str, scope: AccessScope) -> AnswerRun:
    return asyncio.run(service.answer(query, context(scope)))


def _section_answers(service: GroundedAnswerService) -> list[str]:
    answered = _run(service, DISPUTE_QUERY, TELLER_A)
    check(not answered.outcome.abstained, "the dispute window is answered")
    no_evidence = _run(service, MORTGAGE_QUERY, TELLER_A)
    check(no_evidence.outcome.reason == "no_evidence", "no evidence abstains")
    conflict = _run(service, CONFLICT_QUERY, TELLER_A)
    check(conflict.outcome.reason == "model_abstained", "conflicting evidence abstains")
    window = "tenant-a/policy-01/v1/structural-400/0002"
    quote = "within 60 calendar days of the statement date on which it first appears"
    rejections: list[str] = []
    for label, reply in (
        ("invented ID", {"chunk_id": "tenant-a/policy-99/v1/structural-400/0000", "q": quote}),
        (
            "real but not retrieved",
            {"chunk_id": "tenant-a/policy-01/v1/structural-400/0005", "q": quote},
        ),
        (
            "restricted for teller-a",
            {"chunk_id": "tenant-a/policy-04/v1/structural-400/0001", "q": quote},
        ),
        ("quote not in the chunk", {"chunk_id": window, "q": "within 30 calendar days"}),
        ("wrong number, real quote", {"chunk_id": window, "q": quote, "answer": "90 days."}),
    ):
        document = {
            "abstained": False,
            "answer": reply.get("answer", "A cardholder has 60 calendar days."),
            "citations": [{"chunk_id": reply["chunk_id"], "quote": reply["q"]}],
        }
        outcome = _run(_with(service, document), DISPUTE_QUERY, TELLER_A).outcome
        check(outcome.abstained and not outcome.citations, f"{label} is rejected")
        rejections.append(f"     {label}: abstained, reason {outcome.reason}")
    valid = {
        "abstained": False,
        "answer": "A cardholder has 60 calendar days.",
        "citations": [{"chunk_id": window, "quote": quote}],
    }
    stale = _stale(valid)
    out = [
        "",
        f"6. Grounded answers (Week 04 scripted mock provider; prompt {ANSWER_PROMPT_VERSION},"
        f" schema {ANSWER_SCHEMA_VERSION}; mode hybrid_rerank, top 3, budget 900 characters)",
        f"   cited answer, '{DISPUTE_QUERY}' (teller-a), scenario {answered.outcome.scenario}:",
        f"     answer: {answered.outcome.answer}",
    ]
    for c in answered.outcome.citations:
        out.append(f"     citation {c.chunk_id} ({c.source_locator}) quote '{c.quote}'")
    out += [
        f"     evidence pack {ids(answered.context.chunk_ids)}; the citation resolves to a"
        " retrieved, authorized, current chunk",
        f"   abstention, '{MORTGAGE_QUERY}' (teller-a): abstained, reason"
        f" {no_evidence.outcome.reason}, provider calls {no_evidence.outcome.attempts}",
        f"   conflicting evidence, '{CONFLICT_QUERY}' (teller-a): evidence"
        f" {ids(conflict.context.chunk_ids)}, abstained, reason {conflict.outcome.reason}",
        "   rejected replies (each a scripted reply for the dispute query):",
        *rejections,
        f"   source deleted during generation: {stale}",
        "   provenance is checked (ID, retrieval, scope, freshness, exact quote, digits);"
        " semantic entailment is not proven",
    ]
    return out


def _stale(reply: dict[str, Any]) -> str:
    """A fresh service whose provider blocks the cited document while it answers."""
    fresh = _service()
    index = fresh.retriever.index
    fixed = _scripted(reply)

    class Blocking(MockProvider):
        async def generate(self, request: Any) -> Any:
            index.block("tenant-a", "policy-01")
            return await super().generate(request)

    blocking = GroundedAnswerService(
        retriever=fresh.retriever,
        scripts=fresh.scripts,
        reranker=fresh.reranker,
        provider_factory=lambda _: Blocking(fixed),
    )
    try:
        _run(blocking, DISPUTE_QUERY, TELLER_A)
        result = "returned"
    except StaleEvidenceError:
        result = "StaleEvidenceError (fail closed, nothing returned)"
    check(result.startswith("StaleEvidenceError"), "a stale source fails closed")
    return result


# --- 7. API ----------------------------------------------------------------------------------


def _section_api(tmp: Path) -> list[str]:
    def merchant(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"name": "Corner Grocer", "category": "groceries"})

    settings = Settings(
        db_path=tmp / "demo.sqlite3",
        api_key="week07-demo-key-not-secret",
        merchant_service_url="http://merchants.test",
        upstream_retry_delay_s=0.0,
    )
    lines = ["", "7. POST /answer (opt-in; server-side simulated principal teller-a)"]
    with TestClient(create_app(settings, merchant_transport=httpx.MockTransport(merchant))) as c:
        response = c.post("/answer", json={"query": DISPUTE_QUERY})
        check(response.status_code == 404, "the default app has no /answer")
        lines.append(f"   default create_app(settings): POST /answer -> {response.status_code}")
    with TestClient(
        create_app(settings, merchant_transport=httpx.MockTransport(merchant), enable_answer=True)
    ) as c:
        for body in (
            {"query": DISPUTE_QUERY},
            {"query": MORTGAGE_QUERY},
            {"query": DISPUTE_QUERY, "tenant_id": "tenant-b"},
            {"query": WIRE_QUERY},
        ):
            response = c.post("/answer", json=body)
            payload = response.json()
            if response.status_code == 200:
                data = payload["data"]
                cited = [short(x["chunk_id"]) for x in data["citations"]]
                lines.append(
                    f"   {json.dumps(body, ensure_ascii=False)} -> 200"
                    f" abstained={data['abstained']}"
                    f" reason={data['reason']} citations={cited}"
                    f" reranker={data['retrieval']['reranker_mode']}"
                    f" generation={data['generation']['mode']}"
                )
            else:
                lines.append(
                    f"   {json.dumps(body, ensure_ascii=False)} -> {response.status_code}"
                    f" {payload['error']['code']}"
                )
        check(c.post("/answer", json={"query": WIRE_QUERY}).json()["data"]["abstained"], "wire")
    with TestClient(
        create_app(
            settings,
            merchant_transport=httpx.MockTransport(merchant),
            enable_answer=True,
            retrieve_principal=None,
        )
    ) as c:
        response = c.post("/answer", json={"query": DISPUTE_QUERY})
        check(response.status_code == 403, "no principal is denied")
        lines.append(f"   no server principal -> 403 {response.json()['error']['code']}")
    return lines


# --- 8. comparison ---------------------------------------------------------------------------


def _section_comparison(service: GroundedAnswerService) -> tuple[list[str], HybridReport]:
    cases = load_hybrid_cases()
    report = run_hybrid_comparison(cases, service, SIMULATED_PRINCIPALS)
    again = run_hybrid_comparison(cases, service, SIMULATED_PRINCIPALS)
    check(report.digest() == again.digest(), "a repeated comparison has the same digest")
    for name in CONFIGS:
        check(report.summary(name).forbidden_results == 0, f"no forbidden result in {name}")
    lines = [
        "",
        f"8. Comparison on {len(cases)} fixed cases (top {report.top_k}; hybrid RRF k"
        f" {report.rrf_k}, branch depth {report.branch_depth}; rerank pool {report.pool_size},"
        " SIMULATED; answers scripted mock)",
        "   per case: returned chunk IDs | answer outcome (A = answered and correct, a = answered"
        " but wrong, - = abstained, with reason)",
    ]
    for row in report.rows:
        lines.append(
            f"   {row.case_id} {row.principal:10} expect {row.expected_outcome:7} {row.category}"
        )
        for name in CONFIGS:
            o = getattr(row, name)
            answer = ""
            if o.answer is not None:
                a = o.answer
                answer = (
                    (" | A" if a.correct else " | a") if not a.abstained else f" | - {a.reason}"
                )
            lines.append(f"     {name:13} {ids(o.chunk_ids)}{answer}")
    lines.append("   summaries (each count is over the denominator after the slash):")
    for name in CONFIGS:
        s = report.summary(name)
        answers = (
            f", grounded correct {s.grounded_correct}/{s.answer_cases}, correct abstentions"
            f" {s.correct_abstentions}/{s.abstain_cases}, false answers {s.false_answers}"
            if s.grounded_correct is not None
            else ", no answer step"
        )
        lines.append(
            f"     {name:13} hit@3 {s.hit_cases}/{s.nonempty_cases}, recall@3 sum"
            f" {s.recall_sum:.1f}/{s.nonempty_cases}, retrieval empty"
            f" {s.retrieval_abstained}/{s.empty_cases}{answers}, forbidden"
            f" {s.forbidden_results} in {s.checked_cases}"
        )
    lines.append(f"   result digest (no timings) {report.digest()[:16]}; repeat run identical: yes")
    return lines, report


def _footer(report: HybridReport) -> list[str]:
    return [
        "",
        "A real cross-encoder was NOT_RUN. A live provider was NOT_RUN. The reranker is"
        " simulated and the answers are scripted mock replies.",
        "Demo complete: every expected outcome matched.",
    ]


def _section_timings(service: GroundedAnswerService) -> list[str]:
    timings = measure_stage_timings(
        load_hybrid_cases(), service, SIMULATED_PRINCIPALS, repetitions=TIMING_REPETITIONS
    )
    lines = [
        "",
        f"9. Measured local wall time (time.perf_counter, {TIMING_REPETITIONS} repetitions x 20"
        f" cases after one warm-up pass; Python {platform.python_version()} on"
        f" {platform.system()} {platform.machine()})",
        "   These numbers vary between runs and machines. They measure this Python harness on a"
        " tiny synthetic corpus: the reranker is simulated and the provider is a scripted mock,"
        " so they are not model, cross-encoder or production latency.",
    ]
    for t in timings:
        lines.append(
            f"   {t.stage:30} median {t.median_ms:8.3f} ms  min {t.min_ms:8.3f}  max"
            f" {t.max_ms:8.3f}  ({t.calls} calls)"
        )
    return lines


def _check_logs(logs: _Capture, service: GroundedAnswerService) -> None:
    """No captured log line may name a restricted or other-tenant chunk for teller-a."""
    index = service.retriever.index
    restricted = {
        c.chunk_id
        for r in index.records()
        for c in r.chunks
        if c.metadata.access_label == "restricted"
    }
    for message in logs.messages:
        lowered = message.lower()
        if "principal=" in message:  # principal-scoped records carry no hidden statistics
            check("hidden" not in lowered and "denied" not in lowered, "no hidden counts in logs")
        check(not any(chunk_id in message for chunk_id in restricted), "no restricted IDs in logs")


if __name__ == "__main__":
    raise SystemExit(main())
