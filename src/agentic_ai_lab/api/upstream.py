"""HTTPX client for a merchant metadata service.

Only idempotent GET requests are made. A request is retried only after a connect error or a
502 or 503 response, up to max_attempts in total. Timeouts are not retried: a read timeout
may mean the service is overloaded, and repeating the call would add more load.

Other transport errors, such as a dropped connection or a protocol error, are reported as
unavailable without a retry. A body that cannot be decoded is reported as a bad response.
"""

import asyncio
import logging
from urllib.parse import quote

import httpx
from pydantic import ValidationError

from agentic_ai_lab.api.schemas import MerchantData

logger = logging.getLogger(__name__)

RETRYABLE_STATUS_CODES = frozenset({502, 503})


class UpstreamError(Exception):
    """Base class for merchant service failures."""


class UpstreamTimeoutError(UpstreamError):
    """The service did not connect or answer within the configured timeout."""


class UpstreamUnavailableError(UpstreamError):
    """The service could not be reached or reported itself unavailable on every attempt."""

    def __init__(self, attempts: int) -> None:
        super().__init__(f"merchant service unavailable after {attempts} attempts")
        self.attempts = attempts


class UpstreamBadResponseError(UpstreamError):
    """The service answered with an unexpected status or body."""


class MerchantNotFoundError(UpstreamError):
    """The service has no record of the merchant."""


class MerchantClient:
    """Async wrapper around httpx.AsyncClient. Close it with aclose or async with."""

    def __init__(
        self,
        base_url: str,
        *,
        connect_timeout_s: float,
        read_timeout_s: float,
        max_attempts: int,
        retry_delay_s: float = 0.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        timeout = httpx.Timeout(
            connect=connect_timeout_s,
            read=read_timeout_s,
            write=read_timeout_s,
            pool=connect_timeout_s,
        )
        self._client = httpx.AsyncClient(base_url=base_url, timeout=timeout, transport=transport)
        self._max_attempts = max_attempts
        self._retry_delay_s = retry_delay_s

    async def __aenter__(self) -> "MerchantClient":
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._client.aclose()

    async def get_merchant(self, name: str) -> MerchantData:
        path = f"/merchants/{quote(name, safe='')}"
        for attempt in range(1, self._max_attempts + 1):
            try:
                response = await self._client.get(path)
            except httpx.TimeoutException:
                logger.warning("merchant lookup timed out on attempt %d", attempt)
                raise UpstreamTimeoutError("merchant service timed out") from None
            except httpx.ConnectError:
                logger.warning("merchant service connect error on attempt %d", attempt)
            except httpx.TransportError as error:
                # The request may have reached the service, so it is not repeated.
                logger.warning("merchant service %s on attempt %d", type(error).__name__, attempt)
                raise UpstreamUnavailableError(attempt) from None
            except httpx.RequestError as error:
                logger.warning("merchant service %s on attempt %d", type(error).__name__, attempt)
                raise UpstreamBadResponseError("response could not be read") from None
            else:
                if response.status_code not in RETRYABLE_STATUS_CODES:
                    return _parse(response)
                logger.warning(
                    "merchant service returned %d on attempt %d", response.status_code, attempt
                )
            if attempt < self._max_attempts and self._retry_delay_s > 0:
                await asyncio.sleep(self._retry_delay_s * attempt)
        raise UpstreamUnavailableError(self._max_attempts)


def _parse(response: httpx.Response) -> MerchantData:
    if response.status_code == 404:
        raise MerchantNotFoundError("merchant not found")
    if response.status_code != 200:
        raise UpstreamBadResponseError(f"unexpected status {response.status_code}")
    try:
        return MerchantData.model_validate_json(response.content)
    except ValidationError:
        raise UpstreamBadResponseError("response body does not match the schema") from None
