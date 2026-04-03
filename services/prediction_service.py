from __future__ import annotations

import logging

import pandas as pd

from database.repository import Repository
from models.predictor import StockPredictor
from services.news_service import NewsService
from services.stock_service import StockService

logger = logging.getLogger(__name__)


class PredictionService:
    def __init__(
        self,
        stock_service: StockService,
        news_service: NewsService,
        predictor: StockPredictor,
        repository: Repository | None = None,
    ):
        self._stock_service = stock_service
        self._news_service = news_service
        self._predictor = predictor
        self._repo = repository

    def predict(self, ticker: str, days_back: int = 30) -> dict:
        logger.info("predict(%s) – fetching 3mo OHLCV data", ticker)
        stock_data = self._stock_service.get_stock_data(ticker, period="3mo")
        if not stock_data["data"]:
            raise ValueError(f"No stock data available for ticker '{ticker}'")
        logger.info("predict(%s) – %d rows fetched", ticker, len(stock_data["data"]))

        logger.info("predict(%s) – fetching news sentiment (days_back=%d)", ticker, days_back)
        sentiment = self._news_service.get_aggregate_sentiment(ticker, days_back=days_back)
        logger.info("predict(%s) – sentiment score: %.4f", ticker, sentiment)

        df = pd.DataFrame(stock_data["data"])
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date")
        df = df.rename(
            columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"}
        )

        logger.info("predict(%s) – training RandomForest on %d rows", ticker, len(df))
        self._predictor.train(df, sentiment)

        result = self._predictor.predict(df, sentiment)
        logger.info(
            "predict(%s) – result: trend=%s | confidence=%.4f | sentiment=%.4f",
            ticker, result["trend"], result["confidence"], sentiment,
        )

        self._persist(ticker, stock_data["data"], sentiment, result)

        return {"ticker": ticker, "sentiment_score": sentiment, **result}

    # ------------------------------------------------------------------
    # Persistence (best-effort – never raises)
    # ------------------------------------------------------------------

    def _persist(
        self,
        ticker: str,
        ohlcv_rows: list[dict],
        sentiment: float,
        result: dict,
    ) -> None:
        if self._repo is None:
            return
        logger.info("predict(%s) – persisting to DB (%d OHLCV rows)", ticker, len(ohlcv_rows))
        self._repo.upsert_stock(ticker)
        self._repo.save_historical_prices(ticker, ohlcv_rows)
        self._repo.save_prediction(
            ticker=ticker,
            model_version="randomforest_v1",
            trend=result.get("trend"),
            confidence_level=round(result.get("confidence", 0) * 100, 2),
            sentiment_score=sentiment,
        )
        logger.info("predict(%s) – DB persist complete", ticker)
