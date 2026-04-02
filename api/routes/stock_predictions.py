from fastapi import APIRouter, HTTPException
from api.schemas import StockPredictionsResponse
from api.dependencies import get_bulk_prediction_service

router = APIRouter(prefix="/stocks", tags=["stock-predictions"])


@router.get("/predictions", response_model=StockPredictionsResponse)
async def get_stock_predictions() -> dict:
    service = get_bulk_prediction_service()
    try:
        return await service.get_predictions()
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
