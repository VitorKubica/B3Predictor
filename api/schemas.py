from pydantic import BaseModel, Field
from typing import Literal

_TICKER_FIELD = Field(..., max_length=20, pattern=r"^[A-Z0-9.\-\^=]+$")


class PredictRequest(BaseModel):
    ticker: str = _TICKER_FIELD
    days_back: int = Field(default=30, ge=1, le=365)


class PredictionResponse(BaseModel):
    ticker: str
    trend: Literal["bullish", "bearish", "neutral"]
    confidence: float
    sentiment_score: float


class StockPoint(BaseModel):
    date: str
    open: float
    high: float
    low: float
    close: float
    volume: int


class StockDataResponse(BaseModel):
    ticker: str
    period: str
    data: list[StockPoint]


class ArticleSentiment(BaseModel):
    title: str
    description: str
    published_at: str
    sentiment_score: float


class NewsResponse(BaseModel):
    ticker: str
    days_back: int
    articles: list[ArticleSentiment]


class StockPredictionItem(BaseModel):
    ticker: str
    price: float
    prediction: float
    confidence: float


class StockPredictionsResponse(BaseModel):
    computed_at: str
    is_stale: bool
    predictions: list[StockPredictionItem]
