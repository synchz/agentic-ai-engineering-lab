"""HTTP routes and their explicit dependencies."""

import hmac
import logging
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Header, Path, Request, Response, status

from agentic_ai_lab.api.errors import ApiError
from agentic_ai_lab.api.repository import TransactionRepository
from agentic_ai_lab.api.schemas import (
    MERCHANT_NAME_PATTERN,
    TRANSACTION_ID_MAX_LENGTH,
    ErrorEnvelope,
    HealthData,
    ImportData,
    ImportRequest,
    MerchantData,
    SuccessEnvelope,
    TransactionData,
)
from agentic_ai_lab.api.service import ImportService
from agentic_ai_lab.api.settings import Settings
from agentic_ai_lab.api.upstream import MerchantClient

logger = logging.getLogger(__name__)

REPLAY_HEADER = "Idempotent-Replayed"


def _errors(*codes: int) -> dict[int | str, dict[str, Any]]:
    return {code: {"model": ErrorEnvelope} for code in codes}


def get_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def get_repository(request: Request) -> TransactionRepository:
    repository: TransactionRepository = request.app.state.repository
    return repository


def get_merchant_client(request: Request) -> MerchantClient:
    client: MerchantClient = request.app.state.merchant_client
    return client


def get_import_service(
    repository: Annotated[TransactionRepository, Depends(get_repository)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> ImportService:
    return ImportService(repository, max_csv_bytes=settings.max_csv_bytes)


def require_api_key(
    settings: Annotated[Settings, Depends(get_settings)],
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
) -> None:
    """Demo-only shared key check. The key value is never logged."""
    if settings.api_key is None:
        raise ApiError(
            503,
            "api_key_not_configured",
            "this endpoint is disabled until LAB_API_KEY is configured",
        )
    if x_api_key is None or not hmac.compare_digest(
        x_api_key.encode("utf-8"), settings.api_key.encode("utf-8")
    ):
        logger.info("request rejected: missing or invalid API key")
        raise ApiError(
            401,
            "unauthorized",
            "a valid X-API-Key header is required",
            headers={"WWW-Authenticate": "X-API-Key"},
        )


router = APIRouter()


@router.get("/health", response_model=SuccessEnvelope[HealthData])
def health() -> SuccessEnvelope[HealthData]:
    return SuccessEnvelope(data=HealthData(status="ok"))


@router.post(
    "/transactions/import",
    status_code=status.HTTP_201_CREATED,
    response_model=SuccessEnvelope[ImportData],
    dependencies=[Depends(require_api_key)],
    responses={
        200: {"model": SuccessEnvelope[ImportData], "description": "Identical retry"},
        **_errors(401, 409, 413, 422, 500, 503),
    },
)
def import_transactions(
    body: ImportRequest,
    response: Response,
    service: Annotated[ImportService, Depends(get_import_service)],
) -> SuccessEnvelope[ImportData]:
    outcome = service.import_csv(body.import_id, body.csv_text)
    if not outcome.created:
        response.status_code = status.HTTP_200_OK
        response.headers[REPLAY_HEADER] = "true"
    stored = outcome.stored
    return SuccessEnvelope(
        data=ImportData(
            import_id=stored.import_id,
            fingerprint=stored.fingerprint,
            transaction_count=len(stored.transaction_ids),
            transaction_ids=list(stored.transaction_ids),
        )
    )


@router.get(
    "/transactions/{transaction_id}",
    response_model=SuccessEnvelope[TransactionData],
    responses=_errors(404, 422, 500),
)
def get_transaction(
    transaction_id: Annotated[str, Path(min_length=1, max_length=TRANSACTION_ID_MAX_LENGTH)],
    repository: Annotated[TransactionRepository, Depends(get_repository)],
) -> SuccessEnvelope[TransactionData]:
    stored = repository.get_transaction(transaction_id)
    if stored is None:
        raise ApiError(404, "transaction_not_found", "transaction not found")
    record = stored.transaction
    return SuccessEnvelope(
        data=TransactionData(
            transaction_id=record.transaction_id,
            import_id=stored.import_id,
            account_id=record.account_id,
            posted_date=record.posted_date,
            amount=str(record.amount),
            currency=record.currency,
            merchant=record.merchant,
            reference=record.reference,
            source_row=record.source_row,
        )
    )


@router.get(
    "/merchants/{name}",
    response_model=SuccessEnvelope[MerchantData],
    dependencies=[Depends(require_api_key)],
    responses=_errors(401, 404, 422, 502, 503, 504),
)
async def get_merchant(
    name: Annotated[str, Path(pattern=MERCHANT_NAME_PATTERN)],
    client: Annotated[MerchantClient, Depends(get_merchant_client)],
) -> SuccessEnvelope[MerchantData]:
    return SuccessEnvelope(data=await client.get_merchant(name))
