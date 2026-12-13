"""Map every error to the documented error envelope."""

import logging
from collections.abc import Sequence

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from agentic_ai_lab.api.repository import RepositoryError
from agentic_ai_lab.api.schemas import ErrorBody, ErrorDetail, ErrorEnvelope
from agentic_ai_lab.api.service import (
    EmptyImportError,
    ImportIdConflictError,
    ImportRejectedError,
    InvalidCsvError,
    InvalidRowsError,
    PayloadTooLargeError,
    TransactionConflictError,
)
from agentic_ai_lab.api.upstream import (
    MerchantNotFoundError,
    UpstreamBadResponseError,
    UpstreamError,
    UpstreamTimeoutError,
    UpstreamUnavailableError,
)

logger = logging.getLogger(__name__)


class ApiError(Exception):
    """An error raised by a route or dependency, rendered as the error envelope."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        details: Sequence[ErrorDetail] = (),
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = tuple(details)
        self.headers = headers


def error_response(
    status_code: int,
    code: str,
    message: str,
    details: Sequence[ErrorDetail] = (),
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    body = ErrorEnvelope(error=ErrorBody(code=code, message=message, details=list(details)))
    return JSONResponse(status_code=status_code, content=body.model_dump(), headers=headers)


def _import_error(error: ImportRejectedError) -> ApiError:
    match error:
        case PayloadTooLargeError():
            return ApiError(413, "payload_too_large", str(error))
        case InvalidCsvError():
            return ApiError(422, "invalid_csv", str(error))
        case InvalidRowsError(errors=row_errors):
            details = [ErrorDetail(row=e.row, field=e.field, reason=e.reason) for e in row_errors]
            return ApiError(422, "invalid_rows", str(error), details)
        case EmptyImportError():
            return ApiError(422, "empty_import", str(error))
        case ImportIdConflictError():
            return ApiError(409, "import_id_conflict", str(error))
        case TransactionConflictError(rows=rows):
            reason = "already stored by another import"
            details = [ErrorDetail(row=row, field="transaction_id", reason=reason) for row in rows]
            return ApiError(409, "transaction_id_conflict", str(error), details)
    return ApiError(422, "import_rejected", str(error))


def _upstream_error(error: UpstreamError) -> ApiError:
    match error:
        case UpstreamTimeoutError():
            return ApiError(504, "upstream_timeout", "merchant service timed out")
        case UpstreamUnavailableError():
            return ApiError(503, "upstream_unavailable", "merchant service is unavailable")
        case MerchantNotFoundError():
            return ApiError(404, "merchant_not_found", "merchant not found")
        case UpstreamBadResponseError():
            return ApiError(502, "upstream_bad_response", "merchant service answered badly")
    return ApiError(502, "upstream_error", "merchant service failed")


def _render(error: ApiError) -> JSONResponse:
    return error_response(
        error.status_code, error.code, error.message, error.details, error.headers
    )


async def _handle_api_error(request: Request, error: Exception) -> JSONResponse:
    assert isinstance(error, ApiError)
    return _render(error)


async def _handle_import_rejected(request: Request, error: Exception) -> JSONResponse:
    assert isinstance(error, ImportRejectedError)
    return _render(_import_error(error))


async def _handle_upstream(request: Request, error: Exception) -> JSONResponse:
    assert isinstance(error, UpstreamError)
    return _render(_upstream_error(error))


async def _handle_repository(request: Request, error: Exception) -> JSONResponse:
    logger.error("storage error: %s", type(error.__cause__).__name__)
    return error_response(500, "storage_error", "the request could not be stored or read")


async def _handle_validation(request: Request, error: Exception) -> JSONResponse:
    assert isinstance(error, RequestValidationError)
    # The rejected input is never echoed back, only where it was and why.
    details = [
        ErrorDetail(
            field=".".join(str(part) for part in item.get("loc", ())) or None,
            reason=str(item.get("msg", "invalid value")),
        )
        for item in error.errors()
    ]
    return error_response(422, "validation_error", "request validation failed", details)


async def _handle_http(request: Request, error: Exception) -> JSONResponse:
    assert isinstance(error, StarletteHTTPException)
    codes = {404: "not_found", 405: "method_not_allowed"}
    code = codes.get(error.status_code, "http_error")
    return error_response(error.status_code, code, str(error.detail), headers=error.headers)


async def _handle_unexpected(request: Request, error: Exception) -> JSONResponse:
    # Only the type name is logged. The message could hold request data.
    logger.error("unexpected error: %s", type(error).__name__)
    return error_response(500, "internal_error", "the request could not be completed")


def install_error_handlers(app: FastAPI) -> None:
    # Starlette runs the Exception handler outermost, after every specific handler.
    app.add_exception_handler(Exception, _handle_unexpected)
    app.add_exception_handler(ApiError, _handle_api_error)
    app.add_exception_handler(ImportRejectedError, _handle_import_rejected)
    app.add_exception_handler(UpstreamError, _handle_upstream)
    app.add_exception_handler(RepositoryError, _handle_repository)
    app.add_exception_handler(RequestValidationError, _handle_validation)
    app.add_exception_handler(StarletteHTTPException, _handle_http)
