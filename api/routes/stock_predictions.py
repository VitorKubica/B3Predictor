import asyncio

from fastapi import APIRouter, Depends, HTTPException

from api.dependencies import get_bulk_prediction_service
from api.schemas import BatchStatusResponse, StockPredictionsResponse
from services.bulk_prediction_service import BulkPredictionService

router = APIRouter(prefix="/stocks", tags=["stock-predictions"])


@router.get("/predictions/status", response_model=BatchStatusResponse)
def get_predictions_status(
    service: BulkPredictionService = Depends(get_bulk_prediction_service),
) -> dict:
    """
    Return the current state of the daily batch job.

    - **status**: `idle` (not running), `running` (in progress), `failed` (last run errored)
    - **is_fresh**: whether predictions from today already exist in the DB
    - **last_run_at**: when the last batch started (UTC ISO-8601)
    - **last_run_duration_seconds**: how long the last batch took
    - **last_success_at**: when the last batch completed successfully
    - **predictions_count**: number of tickers successfully predicted in the last run
    - **tickers_skipped**: number of tickers skipped in the last run
    - **last_error**: error message if the last run failed, otherwise null
    """
    return service.get_status()


@router.get("/predictions", response_model=StockPredictionsResponse)
async def get_stock_predictions(
    service: BulkPredictionService = Depends(get_bulk_prediction_service),
) -> dict:
    """
    Return the latest Ibovespa predictions from the database.

    If no predictions exist yet, the batch runs synchronously on first call.
    If predictions are from a previous day, stale data is returned immediately
    while a background refresh is triggered automatically.
    """
    try:
        return await service.get_predictions()
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@router.post("/predictions/refresh", status_code=202)
async def refresh_predictions(
    service: BulkPredictionService = Depends(get_bulk_prediction_service),
) -> dict:
    """
    Manually trigger the daily batch that recomputes and persists all predictions.
    Returns immediately (202 Accepted); the job runs in the background.
    """
    asyncio.create_task(service.run_batch())
    return {"detail": "Batch job started in background"}
