from fastapi import APIRouter, Depends, Path

from api.dependencies import get_repository, get_stock_service
from api.schemas import StockDataResponse, StockItem, StocksListResponse
from database.repository import Repository
from services.stock_service import StockService

router = APIRouter(prefix="/stocks", tags=["stocks"])


@router.get("", response_model=StocksListResponse)
def list_stocks(repo: Repository = Depends(get_repository)) -> dict:
    """Return all stocks that have been seen by the prediction pipeline."""
    stocks = repo.get_stocks()
    return {"total": len(stocks), "stocks": stocks}


@router.get("/{ticker}", response_model=StockDataResponse)
def get_stock(
    ticker: str = Path(..., max_length=20, pattern=r"^[A-Z0-9.\-\^=]+$"),
    period: str = "3mo",
    service: StockService = Depends(get_stock_service),
) -> dict:
    return service.get_stock_data(ticker, period)
