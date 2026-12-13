from __future__ import annotations

import asyncio
import dataclasses
from typing import Any

import pytest

from labs.week01.async_fetch import (
    FakeMerchantDirectory,
    FetchOutcome,
    FetchResult,
    MerchantLookup,
    MerchantMetadata,
    fetch_all,
    fetch_merchant,
)

GROCER = MerchantMetadata("Corner Grocer", "groceries", "GB")
BOOKS = MerchantMetadata("Sample Books", "books", "GB")
CAFE = MerchantMetadata("Cafe Demo", "food", "FR")

SLOW_S = 5.0
FAST_S = 0.01
TIMEOUT_S = 0.05


def make_directory(**delays: float) -> FakeMerchantDirectory:
    entries = {m.name: m for m in (GROCER, BOOKS, CAFE)}
    named = {name.replace("_", " "): delay for name, delay in delays.items()}
    return FakeMerchantDirectory(entries, named)


def other_tasks() -> set[asyncio.Task[Any]]:
    return asyncio.all_tasks() - {asyncio.current_task()}  # type: ignore[operator]


# fetch_merchant


def test_found() -> None:
    directory = make_directory()
    result = asyncio.run(fetch_merchant(directory, "Corner Grocer", TIMEOUT_S))
    assert result == FetchResult("Corner Grocer", FetchOutcome.FOUND, GROCER)


def test_not_found() -> None:
    directory = make_directory()
    result = asyncio.run(fetch_merchant(directory, "Unknown Shop", TIMEOUT_S))
    assert result == FetchResult("Unknown Shop", FetchOutcome.NOT_FOUND, None)


def test_timeout_reported_and_cleaned_up() -> None:
    directory = make_directory(Sample_Books=SLOW_S)

    async def scenario() -> FetchResult:
        result = await fetch_merchant(directory, "Sample Books", TIMEOUT_S)
        assert other_tasks() == set()
        return result

    result = asyncio.run(scenario())
    assert result == FetchResult("Sample Books", FetchOutcome.TIMED_OUT, None)
    assert directory.active_requests == 0


def test_lookup_own_timeout_error_propagates() -> None:
    class Broken:
        async def lookup(self, name: str) -> MerchantMetadata | None:
            raise TimeoutError("upstream gave up")

    lookup: MerchantLookup = Broken()
    with pytest.raises(TimeoutError, match="upstream"):
        asyncio.run(fetch_merchant(lookup, "Corner Grocer", 1.0))


def test_cancel_single_fetch_propagates() -> None:
    directory = make_directory(Sample_Books=SLOW_S)

    async def scenario() -> None:
        task = asyncio.create_task(fetch_merchant(directory, "Sample Books", SLOW_S * 2))
        await asyncio.sleep(FAST_S)
        assert directory.active_requests == 1
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert task.cancelled()

    asyncio.run(scenario())
    assert directory.active_requests == 0


@pytest.mark.parametrize("timeout_s", [0, -1, float("nan"), float("inf")])
def test_invalid_timeout_value(timeout_s: float) -> None:
    with pytest.raises(ValueError):
        asyncio.run(fetch_merchant(make_directory(), "Corner Grocer", timeout_s))


@pytest.mark.parametrize("timeout_s", ["1", None, True])
def test_invalid_timeout_type(timeout_s: Any) -> None:
    with pytest.raises(TypeError):
        asyncio.run(fetch_merchant(make_directory(), "Corner Grocer", timeout_s))


# fetch_all


def test_fetch_all_mixed_outcomes_in_order() -> None:
    directory = make_directory(Corner_Grocer=FAST_S, Sample_Books=SLOW_S, Cafe_Demo=FAST_S)
    names = ["Sample Books", "Corner Grocer", "Unknown Shop", "Cafe Demo"]

    async def scenario() -> tuple[FetchResult, ...]:
        results = await fetch_all(directory, names, TIMEOUT_S)
        assert other_tasks() == set()
        return results

    results = asyncio.run(scenario())
    assert [(r.name, r.outcome) for r in results] == [
        ("Sample Books", FetchOutcome.TIMED_OUT),
        ("Corner Grocer", FetchOutcome.FOUND),
        ("Unknown Shop", FetchOutcome.NOT_FOUND),
        ("Cafe Demo", FetchOutcome.FOUND),
    ]
    assert results[1].metadata == GROCER
    assert directory.active_requests == 0


def test_fetch_all_runs_concurrently() -> None:
    directory = make_directory(Corner_Grocer=FAST_S, Sample_Books=FAST_S, Cafe_Demo=FAST_S)
    names = ["Corner Grocer", "Sample Books", "Cafe Demo"]
    results = asyncio.run(fetch_all(directory, names, 1.0))
    assert all(r.outcome is FetchOutcome.FOUND for r in results)
    assert directory.peak_active_requests == 3


def test_fetch_all_empty() -> None:
    assert asyncio.run(fetch_all(make_directory(), [], TIMEOUT_S)) == ()


def test_fetch_all_rejects_single_string() -> None:
    with pytest.raises(TypeError):
        asyncio.run(fetch_all(make_directory(), "Corner Grocer", TIMEOUT_S))


def test_caller_cancellation_propagates_and_cleans_up() -> None:
    directory = make_directory(Corner_Grocer=SLOW_S, Sample_Books=SLOW_S)
    names = ["Corner Grocer", "Sample Books"]

    async def scenario() -> None:
        task = asyncio.create_task(fetch_all(directory, names, SLOW_S * 2))
        await asyncio.sleep(FAST_S)
        assert directory.active_requests == 2
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert task.cancelled()
        assert directory.active_requests == 0
        assert other_tasks() == set()

    asyncio.run(scenario())
    assert directory.active_requests == 0


def test_caller_timeout_around_fetch_all_cleans_up() -> None:
    directory = make_directory(Corner_Grocer=SLOW_S)

    async def scenario() -> None:
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(TIMEOUT_S):
                await fetch_all(directory, ["Corner Grocer"], SLOW_S * 2)
        assert directory.active_requests == 0
        assert other_tasks() == set()

    asyncio.run(scenario())


def test_unexpected_error_cancels_siblings() -> None:
    directory = make_directory(Corner_Grocer=SLOW_S)

    class PartlyBroken:
        async def lookup(self, name: str) -> MerchantMetadata | None:
            if name == "Broken":
                raise RuntimeError("lookup failed")
            return await directory.lookup(name)

    async def scenario() -> None:
        with pytest.raises(ExceptionGroup) as info:
            await fetch_all(PartlyBroken(), ["Corner Grocer", "Broken"], SLOW_S * 2)
        assert info.group_contains(RuntimeError)
        assert directory.active_requests == 0
        assert other_tasks() == set()

    asyncio.run(scenario())


# directory and data types


def test_directory_copies_inputs() -> None:
    entries = {"Corner Grocer": GROCER}
    directory = FakeMerchantDirectory(entries)
    entries.clear()
    result = asyncio.run(fetch_merchant(directory, "Corner Grocer", TIMEOUT_S))
    assert result.outcome is FetchOutcome.FOUND


@pytest.mark.parametrize("delay", [-1.0, float("nan"), float("inf")])
def test_directory_rejects_bad_delay(delay: float) -> None:
    with pytest.raises(ValueError):
        FakeMerchantDirectory({}, {"Corner Grocer": delay})
    with pytest.raises(ValueError):
        FakeMerchantDirectory({}, default_delay_s=delay)


def test_results_are_frozen() -> None:
    result = FetchResult("Corner Grocer", FetchOutcome.FOUND, GROCER)
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.outcome = FetchOutcome.TIMED_OUT  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        GROCER.name = "Other"  # type: ignore[misc]


def test_outcome_values() -> None:
    assert [o.value for o in FetchOutcome] == ["found", "not_found", "timed_out"]
