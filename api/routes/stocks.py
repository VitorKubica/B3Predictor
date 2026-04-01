from fastapi import APIRouter, Depends, Path
from api.schemas import StockDataResponse
from api.dependencies import get_stock_service
from services.stock_service import StockService

router = APIRouter(prefix="/stocks", tags=["stocks"])


@router.get("/{ticker}", response_model=StockDataResponse)
def get_stock(
    ticker: str = Path(..., max_length=20, pattern=r"^[A-Z0-9.\-\^=]+$"),
    period: str = "3mo",
    service: StockService = Depends(get_stock_service),
) -> dict:
    return service.get_stock_data(ticker, period)
