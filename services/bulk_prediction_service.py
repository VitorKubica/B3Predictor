"""BulkPredictionService — global multi-asset predictor.

Read path  → hot path serves from in-memory cache (_cache).
             Cold cache (None): batch runs synchronously before responding.
             Stale cache (previous day): serves immediately + background refresh.
Write path → batch trains GlobalPredictor once on all tickers, then persists predictions.

The batch job is triggered on first request, on stale cache, or via POST /refresh.
"""
from __future__ import annotations

import asyncio
import logging
import time
from datetime import date, datetime, timezone

from database.repository import Repository
from integrations.stock_client import StockClient
from models.global_predictor import GlobalPredictor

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
            "last_run_duration_seconds": (
                round(self._last_run_duration, 2)
                if self._last_run_duration is not None
                else None
            ),
            "last_success_at": (
                self._last_success_at.isoformat() if self._last_success_at else None
            ),
            "predictions_count": self._predictions_count,
            "tickers_skipped": self._tickers_skipped,
            "last_error": self._last_error,
        }

    async def get_predictions(self) -> dict:
        # cache frio — nothing in memory
        if self._cache is None:
            logger.info("GET /stocks/predictions – cold cache, running batch synchronously")
            await self._run_batch()
            return self._build_response(is_stale=False)

        # warm and fresh (today)
        if self._is_cache_fresh():
            logger.info(
                "GET /stocks/predictions – serving %d predictions from cache",
                len(self._cache),
            )
            return self._build_response(is_stale=False)

        # stale cache: serve immediately, refresh in background
        if not self._refreshing:
            logger.info("GET /stocks/predictions – stale cache, triggering background refresh")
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
        """Train GlobalPredictor on all tickers and persist predictions."""
        total = len(self._tickers)
        logger.info("=" * 60)
        logger.info("Batch started – %d tickers (global model)", total)
        logger.info("=" * 60)

        # --- Step 1: fetch OHLCV for all tickers in parallel ---
        from concurrent.futures import ThreadPoolExecutor, as_completed

        ticker_dfs: dict[str, object] = {}

        with ThreadPoolExecutor(max_workers=self._max_workers) as executor:
            futures = {
                executor.submit(self._fetch_ticker, ticker): ticker
                for ticker in self._tickers
            }
            for future in as_completed(futures):
                ticker = futures[future]
                df = future.result()
                if df is not None:
                    ticker_dfs[ticker] = df

        logger.info("Fetched data for %d / %d tickers", len(ticker_dfs), total)

        if not ticker_dfs:
            raise ValueError("No tickers had available data")

        # --- Step 2: fetch exogenous data once ---
        import pandas as _pd
        exog_df = None
        try:
            _raw_exog = self._client.get_exogenous_data(period="max")
            if isinstance(_raw_exog, _pd.DataFrame) and not _raw_exog.empty:
                exog_df = _raw_exog
                logger.info("Exogenous data fetched: %d rows", len(exog_df))
            else:
                logger.info("Exogenous data unavailable or empty — continuing without")
        except Exception as exc:
            logger.warning("Exogenous data fetch failed: %s — continuing without", exc)

        # --- Step 3: train global model ---
        logger.info("Training GlobalPredictor on %d tickers…", len(ticker_dfs))
        predictor = GlobalPredictor()
        predictor.train(ticker_dfs, exog_df)
        logger.info(
            "GlobalPredictor trained – val_mae=%.4f | dir_acc=%.2f%%",
            predictor._val_mae, predictor._val_directional_accuracy * 100,
        )

        # --- Step 4: generate per-ticker predictions ---
        results: list[dict] = []
        skipped = 0
        ticker_list = list(ticker_dfs.keys())

        for i, ticker in enumerate(ticker_list, 1):
            item = self._predict_ticker_global(
                predictor, ticker, ticker_dfs[ticker], exog_df, i, len(ticker_list)
            )
            if item is not None:
                results.append(item)
            else:
                skipped += 1

        logger.info("-" * 60)
        logger.info(
            "Batch done – %d succeeded / %d skipped / %d total",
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

    def _fetch_ticker(self, ticker: str) -> object | None:
        """Fetch OHLCV for a single ticker; returns None on failure."""
        try:
            return self._client.get_historical(ticker, period="max")
        except Exception as exc:
            logger.warning("Fetch failed for %s: %s", ticker, exc)
            return None

    def _predict_ticker_global(
        self,
        predictor: GlobalPredictor,
        ticker: str,
        df: object,
        exog_df: object,
        pos: int,
        total: int,
    ) -> dict | None:
        """Run inference for one ticker using the shared global model."""
        try:
            result = predictor.predict(ticker, df, exog_df)
            price = round(float(df["Close"].iloc[-1]), 2)
            logger.info(
                "[%d/%d] %s – expected_return=%+.4f | confidence=%.4f | price=R$%.2f",
                pos, total, ticker,
                result["expected_return"], result["confidence"], price,
            )
            return {
                "ticker": ticker.replace(".SA", ""),
                "_raw_ticker": ticker,
                "price": price,
                "expected_return": result["expected_return"],
                "predicted_price": result["predicted_price"],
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
        logger.info("Persisting %d predictions in bulk…", len(results))

        raw_tickers = [item.get("_raw_ticker", item["ticker"] + ".SA") for item in results]

        # 1 call — upsert all stocks
        self._repo.bulk_upsert_stocks(raw_tickers)

        # 1 call — insert all training runs
        training_run_records = [
            {
                "ticker": item.get("_raw_ticker", item["ticker"] + ".SA"),
                "model_version": "global_xgb_v1",
                "dataset_period": "max",
                "val_mae": item.get("_val_mae"),
            }
            for item in results
        ]
        ticker_to_run_id = self._repo.bulk_save_training_runs(training_run_records)

        # 1 call — insert all predictions
        # Store expected_return * 100 as predicted_change_percentage for DB compat
        prediction_records = [
            {
                "ticker": item.get("_raw_ticker", item["ticker"] + ".SA"),
                "model_version": "global_xgb_v1",
                "predicted_change_percentage": round(item["expected_return"] * 100, 4),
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
                    "expected_return": float(
                        (p.get("predicted_change_percentage") or 0) / 100
                    ),
                    "confidence": float(p.get("confidence_level") or 0),
                }
                for p in predictions
            ],
        }
