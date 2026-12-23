"""D04: one finite retry policy and a call budget shared by a whole explanation.

A *retry* repeats the same transport call after a transient failure (rate limit, overload,
unavailable). It is different from a *repair* (a new call that asks for a corrected answer)
and from a tool follow-up, but all three spend the same `CallBudget`, so one explanation can
never make more than `max_provider_calls` provider calls or run past `deadline_s`.

Retries are only safe before any output was received and before a tool ran. A timeout is
not retried: the provider may already have processed, and billed, the request. Time comes
from injected `clock` and `sleep` functions, so tests never wait for real.
"""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Annotated, Final

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agentic_ai_lab.models.provider import ProviderError

_STRICT = ConfigDict(strict=True, extra="forbid", frozen=True)

Clock = Callable[[], float]
Sleep = Callable[[float], Awaitable[None]]

DEFAULT_ATTEMPT_TIMEOUT_S: Final = 10.0
PositiveSeconds = Annotated[float, Field(gt=0, allow_inf_nan=False)]


class RetryPolicy(BaseModel):
    """Bounded lab defaults. The first attempt counts towards `max_attempts`.

    The wait after failed attempt n is `min(max_delay_s, initial_delay_s * 2 ** (n - 1))`:
    0.1 s, then 0.2 s with the defaults. A valid provider `retry_after_s` hint can only make
    the wait longer, never shorter, and if it does not fit the bounds the call stops.
    """

    model_config = _STRICT

    max_attempts: Annotated[int, Field(ge=1, le=5)] = 3
    initial_delay_s: PositiveSeconds = 0.1
    max_delay_s: PositiveSeconds = 0.5
    deadline_s: PositiveSeconds = 30.0
    attempt_timeout_s: PositiveSeconds = DEFAULT_ATTEMPT_TIMEOUT_S
    max_provider_calls: Annotated[int, Field(ge=1, le=10)] = 5

    @model_validator(mode="after")
    def _consistent(self) -> RetryPolicy:
        if self.initial_delay_s > self.max_delay_s:
            raise ValueError("initial_delay_s must not exceed max_delay_s")
        if self.attempt_timeout_s > self.deadline_s:
            raise ValueError("attempt_timeout_s must not exceed deadline_s")
        return self

    def backoff_s(self, failed_attempts: int) -> float:
        """The wait after `failed_attempts` failures (1 or more), before the hint."""
        if failed_attempts < 1:
            raise ValueError("failed_attempts must be at least 1")
        return min(self.max_delay_s, self.initial_delay_s * 2 ** (failed_attempts - 1))


class BudgetExhaustedError(Exception):
    """No provider call is left in the shared budget. Raised before dispatch."""

    def __init__(self) -> None:
        super().__init__("the provider call budget is exhausted")


@dataclass(slots=True)
class CallBudget:
    """Counts every provider invocation of one operation and holds its deadline.

    `reserve()` is called before each dispatch, so a call is counted even if it fails.
    `delays_s` records each backoff wait, for tracing; it never holds error text.
    """

    max_calls: int
    deadline_at: float
    calls: int = 0
    delays_s: list[float] = field(default_factory=list)

    @classmethod
    def start(cls, policy: RetryPolicy, clock: Clock) -> CallBudget:
        return cls(max_calls=policy.max_provider_calls, deadline_at=clock() + policy.deadline_s)

    @property
    def remaining(self) -> int:
        return self.max_calls - self.calls

    def reserve(self) -> None:
        if self.calls >= self.max_calls:
            raise BudgetExhaustedError()
        self.calls += 1

    def time_left(self, clock: Clock) -> float:
        return self.deadline_at - clock()


async def call_with_retry[T](
    operation: Callable[[], Awaitable[T]],
    *,
    policy: RetryPolicy,
    budget: CallBudget,
    retry_safe: bool,
    sleep: Sleep = asyncio.sleep,
    clock: Clock = time.monotonic,
) -> T:
    """Run `operation` with bounded retries of transient, retryable `ProviderError`s.

    - Every attempt reserves one call from the shared `budget` before it starts.
    - `retry_safe=False` (for example after a tool ran) means one attempt only.
    - Non-retryable errors, timeouts and cancellation are never retried.
    - No sleep happens after the final failure or when the budget or deadline is spent.
    - Each attempt runs under `min(attempt_timeout_s, time left)`. Running out of time
      raises `ProviderError("timeout")`, which is not retryable.

    Raises the last `ProviderError`, `BudgetExhaustedError`, or `asyncio.CancelledError`.
    """
    failures = 0
    while True:
        time_left = budget.time_left(clock)
        if time_left <= 0:
            raise ProviderError("timeout")
        budget.reserve()
        try:
            async with asyncio.timeout(min(policy.attempt_timeout_s, time_left)):
                return await operation()
        except TimeoutError:
            raise ProviderError("timeout") from None
        except ProviderError as error:
            failures += 1
            delay = _next_delay(error, failures, policy=policy, retry_safe=retry_safe)
            if delay is None or budget.remaining < 1 or delay >= budget.time_left(clock):
                raise
            budget.delays_s.append(delay)
            await sleep(delay)


def _next_delay(
    error: ProviderError, failures: int, *, policy: RetryPolicy, retry_safe: bool
) -> float | None:
    """The wait before the next attempt, or None if the error must not be retried."""
    if not retry_safe or not error.retryable or failures >= policy.max_attempts:
        return None
    delay = policy.backoff_s(failures)
    hint = error.retry_after_s
    if hint is not None:
        if not math.isfinite(hint) or hint > policy.max_delay_s:
            return None  # do not retry earlier than the provider asked
        delay = max(delay, hint)
    return delay
