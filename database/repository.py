"""Repository – thin data-access layer on top of Supabase / PostgREST.

All public methods are safe to call even when *client* is None (no-op) or
when a network error occurs (logged as warning, never re-raised).
"""

from __future__ import annotations

import logging
from typing import Any

from supabase import Client

logger = logging.getLogger(__name__)


class Repository:
    def __init__(self, client: Client | None) -> None:
        self._db = client

    # ------------------------------------------------------------------
    # Stocks
    # ------------------------------------------------------------------

    def upsert_stock(
        self,
        ticker: str,
        company_name: str | None = None,
        sector: str | None = None,
    ) -> None:
        if self._db is None:
            return
        try:
            data: dict[str, Any] = {"ticker": ticker}
            if company_name is not None:
                data["company_name"] = company_name
            if sector is not None:
                data["sector"] = sector
            self._db.table("stocks").upsert(data, on_conflict="ticker").execute()
            logger.info("DB upsert_stock OK – %s", ticker)
        except Exception as exc:
            logger.warning("upsert_stock(%s) failed: %s", ticker, exc)

    def get_stocks(self) -> list[dict]:
        if self._db is None:
            return []
        try:
            result = (
                self._db.table("stocks")
                .select("ticker, company_name, sector, updated_at")
                .order("ticker")
                .execute()
            )
            rows = result.data or []
            logger.info("DB get_stocks OK – %d stocks returned", len(rows))
            return rows
        except Exception as exc:
            logger.warning("get_stocks failed: %s", exc)
            return []

    def bulk_upsert_stocks(self, tickers: list[str]) -> None:
        """Upsert múltiplos tickers em 1 call."""
        if self._db is None or not tickers:
            return
        try:
            records = [{"ticker": t} for t in tickers]
            self._db.table("stocks").upsert(records, on_conflict="ticker").execute()
            logger.info("DB bulk_upsert_stocks OK – %d tickers", len(tickers))
        except Exception as exc:
            logger.warning("bulk_upsert_stocks failed: %s", exc)

    # ------------------------------------------------------------------
    # Historical prices
    # ------------------------------------------------------------------

    def save_historical_prices(self, ticker: str, rows: list[dict]) -> None:
        """Persist OHLCV rows (upsert by ticker + date)."""
        if self._db is None or not rows:
            return
        try:
            records = [
                {
                    "ticker": ticker,
                    "price_date": r["date"],
                    "open": r["open"],
                    "high": r["high"],
                    "low": r["low"],
                    "close": r["close"],
                    "volume": r["volume"],
                }
                for r in rows
            ]
            self._db.table("historical_prices").upsert(
                records, on_conflict="ticker,price_date"
            ).execute()
            logger.info("DB save_historical_prices OK – %s (%d rows)", ticker, len(records))
        except Exception as exc:
            logger.warning("save_historical_prices(%s) failed: %s", ticker, exc)

    # ------------------------------------------------------------------
    # Model training runs
    # ------------------------------------------------------------------

    def save_training_run(
        self,
        ticker: str,
        model_version: str,
        dataset_period: str,
        val_mae: float | None = None,
        val_accuracy: float | None = None,
        extra_metrics: dict | None = None,
    ) -> int | None:
        """Insert a training-run record and return its id."""
        if self._db is None:
            return None
        try:
            data: dict[str, Any] = {
                "ticker": ticker,
                "model_version": model_version,
                "dataset_period": dataset_period,
            }
            if val_mae is not None:
                data["val_mae"] = val_mae
            if val_accuracy is not None:
                data["val_accuracy"] = val_accuracy
            if extra_metrics is not None:
                data["extra_metrics"] = extra_metrics
            result = self._db.table("model_training_runs").insert(data).execute()
            run_id = result.data[0]["id"] if result.data else None
            logger.info(
                "DB save_training_run OK – %s | model=%s | val_mae=%s | id=%s",
                ticker, model_version, f"{val_mae:.4f}" if val_mae is not None else "n/a", run_id,
            )
            return run_id
        except Exception as exc:
            logger.warning("save_training_run(%s) failed: %s", ticker, exc)
            return None

    def bulk_save_training_runs(self, runs: list[dict]) -> dict[str, int]:
        """Insere N training runs em 1 call. Retorna {ticker: id}."""
        if self._db is None or not runs:
            return {}
        try:
            result = self._db.table("model_training_runs").insert(runs).execute()
            ticker_to_id = {row["ticker"]: row["id"] for row in (result.data or [])}
            logger.info("DB bulk_save_training_runs OK – %d runs", len(ticker_to_id))
            return ticker_to_id
        except Exception as exc:
            logger.warning("bulk_save_training_runs failed: %s", exc)
            return {}

    # ------------------------------------------------------------------
    # Predictions
    # ------------------------------------------------------------------

    def save_prediction(
        self,
        ticker: str,
        model_version: str,
        predicted_change_percentage: float | None = None,
        trend: str | None = None,
        confidence_level: float | None = None,
        sentiment_score: float | None = None,
        price: float | None = None,
        training_run_id: int | None = None,
    ) -> None:
        if self._db is None:
            return
        try:
            data: dict[str, Any] = {
                "ticker": ticker,
                "model_version": model_version,
            }
            if predicted_change_percentage is not None:
                data["predicted_change_percentage"] = predicted_change_percentage
            if trend is not None:
                data["trend"] = trend
            if confidence_level is not None:
                data["confidence_level"] = confidence_level
            if sentiment_score is not None:
                data["sentiment_score"] = sentiment_score
            if price is not None:
                data["price"] = price
            if training_run_id is not None:
                data["training_run_id"] = training_run_id
            self._db.table("predictions").insert(data).execute()
            logger.info(
                "DB save_prediction OK – %s | trend=%s | change=%s%% | confidence=%s",
                ticker,
                trend or "n/a",
                f"{predicted_change_percentage:+.4f}" if predicted_change_percentage is not None else "n/a",
                f"{confidence_level:.2f}" if confidence_level is not None else "n/a",
            )
        except Exception as exc:
            logger.warning("save_prediction(%s) failed: %s", ticker, exc)

    def bulk_save_predictions(self, predictions: list[dict]) -> None:
        """Insere N predictions em 1 call."""
        if self._db is None or not predictions:
            return
        try:
            self._db.table("predictions").insert(predictions).execute()
            logger.info("DB bulk_save_predictions OK – %d predictions", len(predictions))
        except Exception as exc:
            logger.warning("bulk_save_predictions failed: %s", exc)

    def get_latest_predictions_per_ticker(self) -> list[dict]:
        """Return the most recent prediction per ticker via Postgres RPC, sorted by confidence DESC."""
        if self._db is None:
            return []
        try:
            result = self._db.rpc("get_latest_predictions").execute()
            rows = result.data or []
            rows.sort(key=lambda x: x.get("confidence_level") or 0, reverse=True)
            logger.info("DB get_latest_predictions OK – %d tickers", len(rows))
            return rows
        except Exception as exc:
            logger.warning("get_latest_predictions_per_ticker failed: %s", exc)
            return []
