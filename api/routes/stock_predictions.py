from fastapi import APIRouter, Depends, HTTPException
from api.schemas import StockPredictionsResponse
from api.dependencies import get_bulk_prediction_service
from services.bulk_prediction_service import BulkPredictionService

router = APIRouter(prefix="/stocks", tags=["stock-predictions"])


@router.get("/predictions", response_model=StockPredictionsResponse)
async def get_stock_predictions(
    service: BulkPredictionService = Depends(get_bulk_prediction_service),
) -> dict:
    try:
        return await service.get_predictions()
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
