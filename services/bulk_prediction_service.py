"""BulkPredictionService

Read path  → hot path serve do cache em memória (_cache).
             cache frio (None): batch roda sincronamente antes de responder.
             cache stale (dia anterior): serve imediatamente + refresh em background.
Write path → batch job computa todas as previsões Ibovespa e persiste via bulk ops.

O batch pode ser disparado manualmente via POST /stocks/predictions/refresh.
"""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import date, datetime, timezone

from database.repository import Repository
from integrations.stock_client import StockClient
from models.regression_predictor import RegressionPredictor

logger = logging.getLogger(__name__)


class BulkPredictionService:
    def __init__(
        self,
        stock_client: StockClient,
        tickers: list[str],
        repository: Repository,
        max_workers: int = 4,
    ):
        self._client = stock_client
        self._tickers = tickers
        self._repo = repository
        self._refreshing = False
        self._max_workers = max_workers

        # --- in-memory cache ---
        self._cache: list[dict] | None = None
        self._cache_built_at: datetime | None = None

        # --- batch status state ---
        self._status: str = "idle"
        self._last_run_at: datetime | None = None
        self._last_run_duration: float | None = None
        self._last_success_at: datetime | None = None
        self._predictions_count: int | None = None
        self._tickers_skipped: int | None = None
        self._last_error: str | None = None

    # ------------------------------------------------------------------
    # Cache helpers
    # ------------------------------------------------------------------

    def _is_cache_fresh(self) -> bool:
        return (
            self._cache is not None
            and self._cache_built_at is not None
            and self._cache_built_at.date() == date.today()
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_status(self) -> dict:
        return {
            "status": self._status,
            "is_fresh": self._is_cache_fresh(),
            "last_run_at": self._last_run_at.isoformat() if self._last_run_at else None,
            "last_run_duration_seconds": round(self._last_run_duration, 2) if self._last_run_duration is not None else None,
            "last_success_at": self._last_success_at.isoformat() if self._last_success_at else None,
            "predictions_count": self._predictions_count,
            "tickers_skipped": self._tickers_skipped,
            "last_error": self._last_error,
        }

    async def get_predictions(self) -> dict:
        # cache frio — não tem nada em memória
        if self._cache is None:
            logger.info("GET /stocks/predictions – cache frio, executando batch sincronamente")
            await self._run_batch()
            return self._build_response(is_stale=False)

        # cache quente e fresco (hoje)
        if self._is_cache_fresh():
            logger.info("GET /stocks/predictions – servindo %d previsões do cache", len(self._cache))
            return self._build_response(is_stale=False)

        # cache presente mas stale: serve imediatamente, refresh em background
        if not self._refreshing:
            logger.info("GET /stocks/predictions – cache stale, disparando refresh em background")
            asyncio.create_task(self._run_batch())
        return self._build_response(is_stale=True)

    async def run_batch(self) -> None:
        """Trigger batch computation explicitly (e.g. from POST /refresh)."""
        logger.info("Manual batch trigger received")
        await self._run_batch()

    # ------------------------------------------------------------------
    # Batch computation
    # ------------------------------------------------------------------

    async def _run_batch(self) -> None:
        if self._refreshing:
            logger.info("Batch already running – skipping duplicate trigger")
            return
        self._refreshing = True
        self._status = "running"
        self._last_run_at = datetime.now(timezone.utc)
        self._last_error = None
        start = time.monotonic()
        try:
            await asyncio.to_thread(self._compute_all)
            self._cache = self._repo.get_latest_predictions_per_ticker()
            self._cache_built_at = datetime.now(timezone.utc)
            self._status = "idle"
            self._last_success_at = datetime.now(timezone.utc)
        except Exception as exc:
            self._status = "failed"
            self._last_error = str(exc)
            logger.error("Batch failed: %s", exc)
            raise
        finally:
            self._last_run_duration = time.monotonic() - start
            self._refreshing = False

    def _compute_all(self) -> None:
        from concurrent.futures import ThreadPoolExecutor, as_completed

        total = len(self._tickers)
        logger.info("=" * 60)
        logger.info(
            "Batch started – %d tickers queued (max_workers=%d)",
            total, self._max_workers,
        )
        logger.info("=" * 60)

        results: list[dict] = []
        skipped = 0

        with ThreadPoolExecutor(max_workers=self._max_workers) as executor:
            futures = {
                executor.submit(self._predict_ticker, ticker, i + 1, total): ticker
                for i, ticker in enumerate(self._tickers)
            }
            for future in as_completed(futures):
                item = future.result()  # _predict_ticker never raises — always returns dict | None
                if item is not None:
                    results.append(item)
                else:
                    skipped += 1

        logger.info("-" * 60)
        logger.info(
            "Batch computation done – %d succeeded / %d skipped / %d total",
            len(results), skipped, total,
        )

        if not results:
            raise ValueError("No predictions could be computed for any ticker")

        results.sort(key=lambda x: x["confidence"], reverse=True)
        self._persist_all(results)

        self._predictions_count = len(results)
        self._tickers_skipped = skipped

        logger.info("=" * 60)
        logger.info("Batch complete – %d predictions persisted to DB", len(results))
        logger.info("=" * 60)

    def _predict_ticker(self, ticker: str, pos: int, total: int) -> dict | None:
        try:
            df = self._client.get_historical(ticker, period="max")
            rows = len(df)
            logger.info("[%d/%d] %s – fetched %d rows of historical data", pos, total, ticker, rows)

            predictor = RegressionPredictor()
            predictor.train(df)
            logger.info("[%d/%d] %s – model trained (val_mae=%.4f)", pos, total, ticker, predictor._val_mae)

            result = predictor.predict(df)
            price = round(float(df["Close"].iloc[-1]), 2)

            logger.info(
                "[%d/%d] %s – prediction=%+.4f%% | confidence=%.2f | price=R$%.2f",
                pos, total, ticker, result["prediction"], result["confidence"], price,
            )
            return {
                "ticker": ticker.replace(".SA", ""),
                "_raw_ticker": ticker,
                "price": price,
                "prediction": result["prediction"],
                "confidence": result["confidence"],
                "_val_mae": predictor._val_mae,
            }
        except Exception as exc:
            logger.warning("[%d/%d] %s – SKIPPED: %s", pos, total, ticker, exc)
            return None

    # ------------------------------------------------------------------
    # Persistence — bulk (3 calls total, regardless of N tickers)
    # ------------------------------------------------------------------

    def _persist_all(self, results: list[dict]) -> None:
        logger.info("Persistindo %d previsões em bulk...", len(results))

        raw_tickers = [item.get("_raw_ticker", item["ticker"] + ".SA") for item in results]

        # 1 call — upsert all stocks
        self._repo.bulk_upsert_stocks(raw_tickers)

        # 1 call — insert all training runs, get back {ticker: id}
        training_run_records = [
            {
                "ticker": item.get("_raw_ticker", item["ticker"] + ".SA"),
                "model_version": "regression_v1",
                "dataset_period": "max",
                "val_mae": item.get("_val_mae"),
            }
            for item in results
        ]
        ticker_to_run_id = self._repo.bulk_save_training_runs(training_run_records)

        # 1 call — insert all predictions
        prediction_records = [
            {
                "ticker": item.get("_raw_ticker", item["ticker"] + ".SA"),
                "model_version": "regression_v1",
                "predicted_change_percentage": item["prediction"],
                "confidence_level": item["confidence"],
                "price": item["price"],
                "training_run_id": ticker_to_run_id.get(
                    item.get("_raw_ticker", item["ticker"] + ".SA")
                ),
            }
            for item in results
        ]
        self._repo.bulk_save_predictions(prediction_records)

    # ------------------------------------------------------------------
    # Response builder
    # ------------------------------------------------------------------

    def _build_response(self, *, is_stale: bool) -> dict:
        predictions = self._cache or []
        computed_at = (
            max(p["prediction_date"] for p in predictions)
            if predictions
            else datetime.now(timezone.utc).isoformat()
        )
        return {
            "computed_at": computed_at,
            "is_stale": is_stale,
            "predictions": [
                {
                    "ticker": p["ticker"].replace(".SA", ""),
                    "price": float(p.get("price") or 0),
                    "prediction": float(p.get("predicted_change_percentage") or 0),
                    "confidence": float(p.get("confidence_level") or 0),
                }
                for p in predictions
            ],
        }
