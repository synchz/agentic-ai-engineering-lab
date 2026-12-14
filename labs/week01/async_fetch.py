"""Simulated async merchant metadata lookup with timeouts and structured concurrency.

There is no network access here. FakeMerchantDirectory answers from memory after a
configurable delay, which is enough to exercise timeouts and cancellation.
"""

import asyncio
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol


@dataclass(frozen=True, slots=True)
class MerchantMetadata:
    """Descriptive data about a merchant. Synthetic only."""

    name: str
    category: str
    country: str


class MerchantLookup(Protocol):
    async def lookup(self, name: str) -> MerchantMetadata | None:
        """Return metadata for the merchant, or None if it is unknown."""
        ...


class FetchOutcome(StrEnum):
    FOUND = "found"
    NOT_FOUND = "not_found"
    TIMED_OUT = "timed_out"


@dataclass(frozen=True, slots=True)
class FetchResult:
    """Outcome of one lookup. metadata is set only when outcome is FOUND."""

    name: str
    outcome: FetchOutcome
    metadata: MerchantMetadata | None = None


def _check_seconds(field: str, value: float, *, allow_zero: bool) -> None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{field} must be a number of seconds")
    if not math.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        limit = "zero or more" if allow_zero else "greater than zero"
        raise ValueError(f"{field} must be finite and {limit}")


class FakeMerchantDirectory:
    """In-memory MerchantLookup with a per-merchant delay in seconds.

    active_requests counts lookups currently in progress. It is decremented in a
    finally block, so it returns to zero after success, timeout or cancellation.
    peak_active_requests records the highest concurrency seen.
    """

    def __init__(
        self,
        entries: Mapping[str, MerchantMetadata],
        delays: Mapping[str, float] | None = None,
        default_delay_s: float = 0.0,
    ) -> None:
        _check_seconds("default_delay_s", default_delay_s, allow_zero=True)
        delay_map = dict(delays) if delays is not None else {}
        for delay in delay_map.values():
            _check_seconds("delay", delay, allow_zero=True)
        self._entries = dict(entries)
        self._delays = delay_map
        self._default_delay_s = default_delay_s
        self._active = 0
        self._peak = 0

    @property
    def active_requests(self) -> int:
        return self._active

    @property
    def peak_active_requests(self) -> int:
        return self._peak

    async def lookup(self, name: str) -> MerchantMetadata | None:
        self._active += 1
        self._peak = max(self._peak, self._active)
        try:
            await asyncio.sleep(self._delays.get(name, self._default_delay_s))
            return self._entries.get(name)
        finally:
            self._active -= 1


async def fetch_merchant(lookup: MerchantLookup, name: str, timeout_s: float) -> FetchResult:
    """Look up one merchant, giving up after timeout_s seconds.

    A timeout is reported as TIMED_OUT. Cancellation of the caller is not swallowed:
    asyncio.CancelledError propagates. Any other error from the lookup also propagates,
    including a TimeoutError that the lookup raises itself.
    """
    _check_seconds("timeout_s", timeout_s, allow_zero=False)
    try:
        async with asyncio.timeout(timeout_s) as scope:
            metadata = await lookup.lookup(name)
    except TimeoutError:
        if not scope.expired():
            raise
        return FetchResult(name, FetchOutcome.TIMED_OUT)
    if metadata is None:
        return FetchResult(name, FetchOutcome.NOT_FOUND)
    return FetchResult(name, FetchOutcome.FOUND, metadata)


async def fetch_all(
    lookup: MerchantLookup, names: Iterable[str], timeout_s: float
) -> tuple[FetchResult, ...]:
    """Look up all merchants concurrently, each with its own timeout.

    Results are returned in input order. The TaskGroup waits for every task before
    returning, so no task is left pending. If the caller is cancelled, all child tasks
    are cancelled and awaited before CancelledError propagates. If a lookup fails with
    an unexpected error, the other lookups are cancelled and an ExceptionGroup is raised.
    """
    if isinstance(names, str):
        raise TypeError("names must be an iterable of names, not a single string")
    _check_seconds("timeout_s", timeout_s, allow_zero=False)
    async with asyncio.TaskGroup() as group:
        tasks = [group.create_task(fetch_merchant(lookup, name, timeout_s)) for name in names]
    return tuple(task.result() for task in tasks)
