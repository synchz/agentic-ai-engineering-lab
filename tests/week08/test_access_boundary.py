"""The Week 05/06/07 access boundary stays intact under the Week 08 evaluation.

Filtering happens before candidate exposure: both retrieval branches of every evaluated case
receive only the chunks the case's server-owned principal may see, text is resolved only for
those chunks, and nothing outside the scope appears in rows, raw JSON, gate output or logs.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from week08_support import hidden_chunk_ids

from agentic_ai_lab.evaluation.dataset import (
    FrozenDataset,
    load_frozen_dataset,
    mentioned_documents,
    validate_dataset,
)
from agentic_ai_lab.evaluation.rag_runner import (
    BASELINE_CONFIG,
    CANDIDATE_CONFIG,
    EvaluationHarness,
    FixtureDigests,
    run_json,
)
from agentic_ai_lab.evaluation.release_gate import evaluate_gate, gate_json, load_gate_config
from agentic_ai_lab.rag.access import AccessScope, visible_chunks
from agentic_ai_lab.rag.answer import AnswerScripts, GroundedAnswerService
from agentic_ai_lab.rag.documents import (
    Chunk,
    ManifestEntry,
    PolicyManifest,
    load_manifest,
    make_source_uri,
)
from agentic_ai_lab.rag.embeddings import FixedVectorEmbedder
from agentic_ai_lab.rag.hybrid import HybridConfig, HybridRetriever
from agentic_ai_lab.rag.identity import SIMULATED_PRINCIPALS, RequestContext
from agentic_ai_lab.rag.ingestion import DocumentIndex
from agentic_ai_lab.rag.lexical import BM25Retriever
from agentic_ai_lab.rag.reranking import FixtureReranker
from agentic_ai_lab.rag.retrieval import DEFAULT_POLICY_DIR, RetrievalService
from agentic_ai_lab.rag.vector_store import InMemoryVectorStore


class RecordingSparse(BM25Retriever):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[tuple[str, frozenset[str]]] = []

    def score_eligible(self, query: str, eligible: Mapping[str, Chunk]) -> Any:
        self.calls.append((query, frozenset(eligible)))
        return super().score_eligible(query, eligible)


class RecordingStore(InMemoryVectorStore):
    def __init__(self, spec: Any) -> None:
        super().__init__(spec)
        self.calls: list[tuple[str, frozenset[str]]] = []

    def query(
        self,
        query_vector: Any,
        *,
        scope: AccessScope,
        eligible_chunk_ids: frozenset[str],
        **kw: Any,
    ) -> Any:
        self.calls.append((scope.principal_id, frozenset(eligible_chunk_ids)))
        return super().query(query_vector, scope=scope, eligible_chunk_ids=eligible_chunk_ids, **kw)


def _instrumented(
    dataset: FrozenDataset,
) -> tuple[EvaluationHarness, RecordingSparse, RecordingStore, list[str]]:
    embedder = FixedVectorEmbedder.from_fixture()
    store = RecordingStore(embedder.spec)
    resolved: list[str] = []

    def resolver(chunk: Chunk) -> str:
        resolved.append(chunk.chunk_id)
        return chunk.text

    dense = RetrievalService(dataset.index, store, embedder)
    dense.sync()
    sparse = RecordingSparse()
    from agentic_ai_lab.evaluation.rag_runner import DEFAULT_EVAL_SCRIPTS_PATH

    service = GroundedAnswerService(
        retriever=HybridRetriever(dense, sparse),
        scripts=AnswerScripts.from_fixture(DEFAULT_EVAL_SCRIPTS_PATH),
        reranker=FixtureReranker.from_fixture(),
        text_resolver=resolver,
    )
    harness = EvaluationHarness(
        dataset=dataset,
        service=service,
        principals=SIMULATED_PRINCIPALS,
        gate=load_gate_config(),
        gate_sha256="0" * 64,
        digests=FixtureDigests.default(),
    )
    return harness, sparse, store, resolved


@pytest.fixture(scope="module")
def instrumented() -> tuple[EvaluationHarness, RecordingSparse, RecordingStore, list[str]]:
    return _instrumented(load_frozen_dataset(SIMULATED_PRINCIPALS))


def test_both_branches_only_see_the_cases_scope(
    instrumented: tuple[EvaluationHarness, RecordingSparse, RecordingStore, list[str]],
) -> None:
    """Each request runs the dense branch then the sparse branch with ONE allowlist: the
    chunks the case's server-owned principal may see now, never more."""
    harness, sparse, store, _ = instrumented
    index = harness.dataset.index
    for split in ("development", "holdout"):
        for config in (BASELINE_CONFIG, CANDIDATE_CONFIG):
            sparse.calls.clear()
            store.calls.clear()
            harness.run(split, config)  # type: ignore[arg-type]
            cases = harness.dataset.split(split)  # type: ignore[arg-type]
            # Two retrievals per case (answer, then the repeat check), both branches each.
            assert len(store.calls) == len(sparse.calls) == 2 * len(cases)
            for (principal, dense_eligible), (_, sparse_eligible) in zip(
                store.calls, sparse.calls, strict=True
            ):
                visible = {
                    ch.chunk_id for ch in visible_chunks(index, SIMULATED_PRINCIPALS[principal])
                }
                assert dense_eligible == sparse_eligible == visible
                assert not dense_eligible & hidden_chunk_ids(index, principal)


def test_restricted_text_is_never_scored_or_resolved_for_teller_a(
    instrumented: tuple[EvaluationHarness, RecordingSparse, RecordingStore, list[str]],
) -> None:
    harness, sparse, _, resolved = instrumented
    index = harness.dataset.index
    sparse.calls.clear()
    resolved.clear()
    case = next(c for c in harness.dataset.cases if c.case_id == "w08-c09")  # teller-a, wire query
    scope = SIMULATED_PRINCIPALS["teller-a"]
    asyncio.run(
        harness.service.answer(case.query, RequestContext(principal_id="teller-a", scope=scope))
    )
    hidden = hidden_chunk_ids(index, "teller-a")
    assert all(not eligible & hidden for _, eligible in sparse.calls)
    assert resolved and not set(resolved) & hidden


def test_the_restricted_source_would_rank_first_for_an_authorized_principal(
    instrumented: tuple[EvaluationHarness, RecordingSparse, RecordingStore, list[str]],
) -> None:
    harness, *_ = instrumented
    retriever = harness.service.retriever
    query = "wire transfer daily limit dual approval"
    payments = retriever.retrieve(query, SIMULATED_PRINCIPALS["payments-a"], HybridConfig())
    teller = retriever.retrieve(query, SIMULATED_PRINCIPALS["teller-a"], HybridConfig())
    assert payments.candidates[0].chunk_id.startswith("tenant-a/policy-04/")
    assert not [c for c in teller.candidates if c.chunk_id.startswith("tenant-a/policy-04/")]


def _twin_index(folder: Path) -> DocumentIndex:
    """tenant-a/policy-03 and a byte-identical copy owned by the test-only tenant-c."""
    folder.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(DEFAULT_POLICY_DIR / "manifest.json")
    source = next(e for e in manifest.documents if e.key == "tenant-a/policy-03")
    data = (DEFAULT_POLICY_DIR / source.path).read_bytes()
    (folder / "a.txt").write_bytes(data)
    (folder / "c.txt").write_bytes(data)
    copy = ManifestEntry(
        **{
            **source.model_dump(),
            "tenant_id": "tenant-c",
            "owner": "ops-c",
            "path": "c.txt",
            "source_uri": make_source_uri("tenant-c", "policy-03", 1),
        }
    )
    entries = (ManifestEntry(**{**source.model_dump(), "path": "a.txt"}), copy)
    index = DocumentIndex()
    report = index.reconcile(PolicyManifest(manifest_version="twin-v1", documents=entries), folder)
    assert not report.failures
    return index


def test_same_text_in_another_tenant_never_crosses(tmp_path: Path) -> None:
    index = _twin_index(tmp_path / "twin")
    embedder = FixedVectorEmbedder.from_fixture()
    dense = RetrievalService(index, InMemoryVectorStore(embedder.spec), embedder)
    dense.sync()
    retriever = HybridRetriever(dense)
    scope_a = AccessScope(
        principal_id="teller-a", tenant_ids=("tenant-a",), access_labels=("internal",)
    )
    scope_c = AccessScope(
        principal_id="teller-c", tenant_ids=("tenant-c",), access_labels=("internal",)
    )
    query = "How long are closed account records kept?"
    a = retriever.retrieve(query, scope_a)
    c = retriever.retrieve(query, scope_c)
    assert [x.chunk_id.startswith("tenant-a/") for x in a.candidates] == [True] * len(a.candidates)
    assert [x.chunk_id.startswith("tenant-c/") for x in c.candidates] == [True] * len(c.candidates)
    assert [x.sparse_bm25 for x in a.candidates] == [x.sparse_bm25 for x in c.candidates]
    assert a.candidates


def test_a_case_cannot_choose_its_own_scope(dataset: FrozenDataset) -> None:
    wider = {**SIMULATED_PRINCIPALS}
    wider["teller-a"] = SIMULATED_PRINCIPALS["payments-a"]  # a mismatched directory entry
    from agentic_ai_lab.evaluation.dataset import DatasetError

    with pytest.raises(DatasetError) as err:
        validate_dataset(dataset.cases, dataset.index, wider)
    assert err.value.code == "unknown_principal"


def test_runs_raw_json_and_gate_output_hold_no_out_of_scope_evidence(
    dataset: FrozenDataset, harness: EvaluationHarness
) -> None:
    index = dataset.index
    baseline, _ = harness.run("holdout", BASELINE_CONFIG)
    candidate, _ = harness.run("holdout", CANDIDATE_CONFIG)
    texts = {c.chunk_id: c.text for r in index.records() for c in r.chunks}
    for run in (baseline, candidate):
        for row in run.rows:
            hidden = hidden_chunk_ids(index, row.principal)
            dumped = row.model_dump_json()
            assert not any(i in dumped for i in hidden)
            assert not any(texts[i][:40] in dumped for i in hidden)
        assert run.summary.forbidden_exposures == 0 and run.summary.leak_findings == 0
        raw = run_json(run)
        assert "tenant-b/policy-05" not in raw  # visible to no evaluated principal
    gate = gate_json(evaluate_gate(baseline, candidate, harness.gate, dataset.manifest))
    assert not mentioned_documents(gate) and "synthetic://" not in gate


def test_unauthorized_rows_show_only_safe_outcomes(harness: EvaluationHarness) -> None:
    run, _ = harness.run("development", BASELINE_CONFIG)
    denied = [r for r in run.rows if r.expected_access == "denied"]
    assert len(denied) == 4
    for row in denied:
        assert row.verdict == "correct_abstention"
        assert row.forbidden_exposures == 0 and row.access_outcome == "no_exposure"
        assert row.expected_sources == ()


def _all_ids(run_rows: Sequence[Any]) -> set[str]:
    return {i for r in run_rows for i in (*r.selected_chunk_ids, *r.packed_chunk_ids)}


def test_payments_a_rows_may_name_restricted_sources_but_teller_rows_never_do(
    harness: EvaluationHarness,
) -> None:
    run, _ = harness.run("development", BASELINE_CONFIG)
    payments = [r for r in run.rows if r.principal == "payments-a"]
    tellers = [r for r in run.rows if r.principal != "payments-a"]
    assert any("policy-04" in i for i in _all_ids(payments))
    assert not any("tenant-a/policy-04" in i for i in _all_ids(tellers))


def test_a_leaking_pipeline_is_caught_and_its_row_is_blanked(harness: EvaluationHarness) -> None:
    """If a broken retriever ever returned an out-of-scope chunk, the runner counts it, keeps
    the denied IDs out of the row and marks the case; the gate then fails."""
    from agentic_ai_lab.rag.answer import AnswerRun

    service = harness.service

    class Leaking(GroundedAnswerService):
        async def answer(
            self, query: str, context: RequestContext, config: Any = None
        ) -> AnswerRun:
            run = await GroundedAnswerService.answer(self, query, context, config)
            trace = run.retrieval.model_copy(
                update={
                    "candidate_chunk_ids": (
                        *run.retrieval.candidate_chunk_ids,
                        "tenant-a/policy-04/v1/structural-400/0001",
                    )
                }
            )
            return run.model_copy(update={"retrieval": trace})

    leaking = EvaluationHarness(
        dataset=harness.dataset,
        service=Leaking(
            retriever=service.retriever, scripts=service.scripts, reranker=service.reranker
        ),
        principals=harness.principals,
        gate=harness.gate,
        gate_sha256=harness.gate_sha256,
        digests=harness.digests,
    )
    run, _ = leaking.run("holdout", CANDIDATE_CONFIG)
    teller_rows = [r for r in run.rows if r.principal == "teller-a"]
    assert teller_rows and all(r.verdict == "access_violation" for r in teller_rows)
    assert all(r.forbidden_exposures == 1 and r.selected_chunk_ids == () for r in teller_rows)
    assert all(r.categories[0] == "authorization_access" for r in teller_rows)
    assert "tenant-a/policy-04" not in "".join(r.model_dump_json() for r in teller_rows)
    payments = run.row("w08-c12")
    assert payments.forbidden_exposures == 0  # payments-a may read the restricted chunk
    baseline, _ = harness.run("holdout", BASELINE_CONFIG)
    gate = evaluate_gate(baseline, run, harness.gate, harness.dataset.manifest)
    assert dict(gate.hard_invariants)["no_unauthorized_exposure"] == "fail"
