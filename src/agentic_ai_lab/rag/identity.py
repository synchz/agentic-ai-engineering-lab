"""Week 06: `RequestContext`, a trusted server-side principal and its permitted scope.

This is a LOCAL SIMULATION of identity, not enterprise authentication. There is no login,
no token and no identity provider. The server is constructed with one principal ID, and the
server-owned `SIMULATED_PRINCIPALS` directory maps that ID to the tenants and access labels
it may read. A request body, a query string, a header, a document or a model reply can never
choose the principal or add a tenant or label. An unknown or missing principal is denied; it
never falls back to a wider scope.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict

from agentic_ai_lab.rag.access import AccessScope

_STRICT = ConfigDict(strict=True, extra="forbid", frozen=True)

IDENTITY_MODE: Final = "local_simulation"


class ScopeDeniedError(Exception):
    """No trusted scope exists for the configured principal. The message names no tenant."""

    code = "retrieval_scope_denied"


class RequestContext(BaseModel):
    """Who is asking, decided by server code only. `scope` is the Week 05 `AccessScope`."""

    model_config = _STRICT

    principal_id: str
    scope: AccessScope
    identity_mode: Literal["local_simulation"] = IDENTITY_MODE


SIMULATED_PRINCIPALS: Final[Mapping[str, AccessScope]] = MappingProxyType(
    {
        "teller-a": AccessScope(
            principal_id="teller-a", tenant_ids=("tenant-a",), access_labels=("internal",)
        ),
        "payments-a": AccessScope(
            principal_id="payments-a",
            tenant_ids=("tenant-a",),
            access_labels=("internal", "restricted"),
        ),
        "teller-b": AccessScope(
            principal_id="teller-b", tenant_ids=("tenant-b",), access_labels=("internal",)
        ),
    }
)
"""Server-owned fixture principals. The same three scopes as the Week 05 demo."""

DEFAULT_PRINCIPAL: Final = "teller-a"


def resolve_request_context(
    principal_id: str | None, directory: Mapping[str, AccessScope] = SIMULATED_PRINCIPALS
) -> RequestContext:
    """The context for a server-configured principal, or `ScopeDeniedError`."""
    if not isinstance(principal_id, str) or not principal_id:
        raise ScopeDeniedError("no trusted principal is configured")
    scope = directory.get(principal_id)
    if scope is None or scope.principal_id != principal_id:
        raise ScopeDeniedError("the configured principal has no trusted scope")
    return RequestContext(principal_id=principal_id, scope=scope)
