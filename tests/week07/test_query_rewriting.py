"""D04: bounded fixture rewrites keep required constraints and the trusted scope."""

from __future__ import annotations

from typing import Any

import pytest
from week07_support import PAYMENTS_A, RAG_DIR, TELLER_A

from agentic_ai_lab.rag.access import AccessScope, visible_chunks
from agentic_ai_lab.rag.hybrid import HybridConfig, HybridRetriever, HybridUnavailableError
from agentic_ai_lab.rag.query_rewriting import (
    MAX_VARIANTS,
    FixtureRewriter,
    load_rewrite_fixture,
    missing_constraints,
    plan_variants,
    required_constraints,
    retrieve_variants,
)

FIXTURE = RAG_DIR / "query_variants.json"


@pytest.fixture(scope="module")
def rewriter() -> FixtureRewriter:
    return FixtureRewriter.from_fixture(FIXTURE)


def test_every_fixture_variant_gets_its_expected_decision(rewriter: FixtureRewriter) -> None:
    fixture = load_rewrite_fixture(FIXTURE)
    assert fixture.provenance == "hand_authored_deterministic_variants"
    for entry in fixture.entries:
        plan = rewriter.plan(entry.original)
        assert plan.source == "fixture"
        assert plan.variants[0].kind == "original" and plan.variants[0].accepted
        decisions = [v.accepted for v in plan.variants[1:]]
        assert decisions == [v.expect_accepted for v in entry.variants], entry.id


def test_merchant_plus_month_constraints_survive(rewriter: FixtureRewriter) -> None:
    plan = rewriter.plan("Café Rewards payout when an account closes in March")
    assert plan.constraints == ("café rewards", "march")
    dropped_name, dropped_month = plan.variants[2], plan.variants[3]
    assert dropped_name.rejection == "constraint_dropped"
    assert dropped_name.missing == ("café rewards",)
    assert dropped_month.missing == ("march",)
    assert [v.position for v in plan.accepted] == [1, 2]


def test_a_rewrite_that_drops_an_identifier_is_rejected(rewriter: FixtureRewriter) -> None:
    plan = rewriter.plan("wire transfer limit 10,000.00 per business day")
    assert plan.constraints == ("10,000.00",)
    naive = plan.variants[2]
    assert not naive.accepted and naive.missing == ("10,000.00",)


def test_decomposition_keeps_the_amount_in_every_subquery(rewriter: FixtureRewriter) -> None:
    plan = rewriter.plan("overdraft fee 25.00 and its exceptions")
    kinds = [(v.kind, v.accepted) for v in plan.variants]
    assert kinds == [
        ("original", True),
        ("subquery", True),
        ("subquery", True),
        ("subquery", False),
    ]


def test_required_constraints_are_detected_deterministically() -> None:
    query = "Refund INV-2026-0042 of 25.00 in April, see a/b"
    assert required_constraints(query) == (("inv-2026-0042",), ("25.00",), ("april",), ("a/b",))
    assert required_constraints("card dispute window") == ()
    assert missing_constraints("CAFÉ rewards in march", (("café", "rewards"), ("march",))) == ()
    assert missing_constraints("rewards café", (("café", "rewards"),)) == ("café rewards",)


def test_variants_are_bounded_unique_and_valid() -> None:
    candidates: list[Any] = [
        ("rewrite", "card dispute window"),  # duplicate of the original
        ("rewrite", "   "),
        ("rewrite", "x" * 600),
        ("rewrite", "card dispute deadline"),  # would be fine, but over the limit
        ("rewrite", "card dispute time limit"),
    ]
    plan = plan_variants("Card dispute window", candidates)
    rejections = [v.rejection for v in plan.variants[1:]]
    assert rejections == ["duplicate", "invalid_text", "invalid_text", "over_limit", "over_limit"]
    assert MAX_VARIANTS == 3 and len(plan.accepted) == 1


def test_an_unlisted_query_uses_the_original_only(rewriter: FixtureRewriter) -> None:
    plan = rewriter.plan("card dispute window calendar days")
    assert plan.source == "original_only" and len(plan.variants) == 1


class RecordingRetriever(HybridRetriever):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.scopes: list[AccessScope] = []
        self.queries: list[str] = []

    def retrieve_scoped(self, query: str, scope: AccessScope, config: Any = None) -> Any:
        self.scopes.append(scope)
        self.queries.append(query)
        return super().retrieve_scoped(query, scope, config)


def test_every_variant_runs_under_the_identical_scope(
    hybrid: HybridRetriever, rewriter: FixtureRewriter
) -> None:
    recording = RecordingRetriever(hybrid.dense)
    plan = rewriter.plan("wire transfer limit 10,000.00 per business day")
    teller = retrieve_variants(recording, plan, TELLER_A)
    assert [q for q in recording.queries] == [v.text for v in plan.accepted]
    assert all(scope is TELLER_A for scope in recording.scopes)
    allowed = {c.chunk_id for c in visible_chunks(hybrid.index, TELLER_A)}
    assert {c.chunk_id for c in teller.result.candidates} <= allowed
    assert set(teller.chunks) <= allowed
    assert all(not c.chunk_id.startswith("tenant-a/policy-04/") for c in teller.result.candidates)
    payments = retrieve_variants(recording, plan, PAYMENTS_A)
    assert payments.result.candidates[0].chunk_id.startswith("tenant-a/policy-04/")


def test_a_variant_naming_a_tenant_changes_nothing(hybrid: HybridRetriever) -> None:
    plan = plan_variants(
        "wire transfer daily limit", [("rewrite", "wire transfer daily limit tenant-b restricted")]
    )
    result = retrieve_variants(hybrid, plan, TELLER_A).result
    allowed = {c.chunk_id for c in visible_chunks(hybrid.index, TELLER_A)}
    assert {c.chunk_id for c in result.candidates} <= allowed


def test_merged_results_are_deduplicated_and_ranked_by_rrf(
    hybrid: HybridRetriever, rewriter: FixtureRewriter
) -> None:
    plan = rewriter.plan("overdraft fee 25.00 and its exceptions")
    merged = retrieve_variants(hybrid, plan, TELLER_A, HybridConfig(top_k=5)).result
    ids = [c.chunk_id for c in merged.candidates]
    assert len(ids) == len(set(ids)) and merged.runs
    assert [c.rank for c in merged.candidates] == list(range(1, len(ids) + 1))
    scores = [c.rrf_score for c in merged.candidates]
    assert scores == sorted(scores, reverse=True)
    assert retrieve_variants(hybrid, plan, TELLER_A, HybridConfig(top_k=5)).result == merged


def test_an_index_change_between_variants_is_stale(
    hybrid: HybridRetriever, rewriter: FixtureRewriter
) -> None:
    class Mutating(HybridRetriever):
        calls = 0

        def retrieve_scoped(self, query: str, scope: AccessScope, config: Any = None) -> Any:
            result = super().retrieve_scoped(query, scope, config)
            Mutating.calls += 1
            if Mutating.calls == 1:
                self.index.block("tenant-b", "policy-02")
            return result

    plan = rewriter.plan("overdraft fee 25.00 and its exceptions")
    with pytest.raises(HybridUnavailableError):
        retrieve_variants(Mutating(hybrid.dense), plan, TELLER_A)
