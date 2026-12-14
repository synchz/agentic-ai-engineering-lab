"""Shared helpers for the Week 03 tests."""

from __future__ import annotations

from pathlib import Path

from agentic_ai_lab.models.ml_baseline import MerchantPair

FIXTURE_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "synthetic" / "week03"


def make_pair(
    pair_id: str,
    group_id: str,
    query_id: str,
    query_text: str,
    candidate_id: str,
    candidate_text: str,
    is_match: bool,
) -> MerchantPair:
    return MerchantPair(
        pair_id=pair_id,
        group_id=group_id,
        query_id=query_id,
        query_text=query_text,
        candidate_id=candidate_id,
        candidate_text=candidate_text,
        is_match=is_match,
    )


def small_pairs(groups: int = 3) -> tuple[MerchantPair, ...]:
    """One match and one non-match per group, with names unique to each group."""
    pairs = []
    for g in range(groups):
        q = f"q{g}"
        pairs.append(make_pair(f"p{g}a", f"g{g}", q, f"Shop {g}", f"c{g}a", f"shop {g}", True))
        pairs.append(make_pair(f"p{g}b", f"g{g}", q, f"Shop {g}", f"c{g}b", f"Stall {g}", False))
    return tuple(pairs)
