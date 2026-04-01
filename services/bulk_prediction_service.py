import asyncio
import logging
from datetime import datetime, timedelta, timezone

from integrations.stock_client import StockClient
from models.regression_predictor import RegressionPredictor

logger = logging.getLogger(__name__)


class BulkPredictionService:
    def __init__(
        self,
        stock_client: StockClient,
        tickers: list[str],
        cache_ttl_minutes: int = 60,
    ):
        self._client = stock_client
        self._tickers = tickers
        self._ttl = timedelta(minutes=cache_ttl_minutes)
        self._cache: list[dict] | None = None
        self._cache_computed_at: datetime | None = None
        self._refreshing = False

    async def get_predictions(self) -> dict:
        now = datetime.now(timezone.utc)
        cache_valid = (
            self._cache is not None
            and self._cache_computed_at is not None
            and (now - self._cache_computed_at) < self._ttl
        )
        if cache_valid:
            return self._build_response(is_stale=False)
        if self._cache is not None and not self._refreshing:
            asyncio.create_task(self._refresh_cache())
            return self._build_response(is_stale=True)
        await self._refresh_cache()
        return self._build_response(is_stale=False)

    async def _refresh_cache(self) -> None:
        if self._refreshing:
            return
        self._refreshing = True
        try:
            results = await asyncio.to_thread(self._compute_all)
            self._cache = results
            self._cache_computed_at = datetime.now(timezone.utc)
        finally:
            self._refreshing = False

    def _compute_all(self) -> list[dict]:
        results = []
        for ticker in self._tickers:
            item = self._predict_ticker(ticker)
            if item is not None:
                results.append(item)
        if not results:
            raise ValueError("No predictions could be computed for any ticker")
        results.sort(key=lambda x: x["confidence"], reverse=True)
        return results

    def _predict_ticker(self, ticker: str) -> dict | None:
        try:
            df = self._client.get_historical(ticker, period="5y")
            predictor = RegressionPredictor()
            predictor.train(df)
            result = predictor.predict(df)
            price = round(float(df["Close"].iloc[-1]), 2)
            return {
                "ticker": ticker.replace(".SA", ""),
                "price": price,
                "prediction": result["prediction"],
                "confidence": result["confidence"],
            }
        except Exception as exc:
            logger.warning("Skipping ticker %s: %s", ticker, exc)
            return None

    def _build_response(self, *, is_stale: bool) -> dict:
        return {
            "computed_at": self._cache_computed_at.isoformat() + "Z",
            "is_stale": is_stale,
            "predictions": list(self._cache),
        }
