from fastapi import APIRouter, Depends, Query, Path
from api.schemas import NewsResponse
from api.dependencies import get_news_service
from services.news_service import NewsService

router = APIRouter(prefix="/news", tags=["news"])


@router.get("/{ticker}", response_model=NewsResponse)
def get_news(
    ticker: str = Path(..., max_length=20, pattern=r"^[A-Z0-9.\-\^=]+$"),
    days_back: int = Query(default=7, ge=1, le=30),
    service: NewsService = Depends(get_news_service),
) -> dict:
    articles = service.get_news_with_sentiment(ticker, days_back)
    return {"ticker": ticker, "days_back": days_back, "articles": articles}
