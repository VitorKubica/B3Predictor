# DB & Cache Optimization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminar round trips desnecessários ao banco, batch writes de 3×N para 3 calls, e servir `GET /stocks/predictions` da RAM via cache em memória.

**Architecture:** Quatro mudanças independentes em sequência: (1) Postgres RPC `get_latest_predictions` com `DISTINCT ON`, (2) Repository com RPC + 3 bulk methods + remoção de `has_predictions_today`, (3) `BulkPredictionService` com cache em memória substituindo todas as chamadas DB no hot path, (4) startup async no FastAPI lifespan.

**Tech Stack:** Python 3.11+, FastAPI lifespan, Supabase PostgREST RPC, pytest-asyncio

---

## File Map

| Ação | Arquivo | O que muda |
|---|---|---|
| Criar | `database/migrations/001_get_latest_predictions.sql` | RPC Postgres com `DISTINCT ON` |
| Criar | `tests/test_repository.py` | Testes para os novos métodos bulk e RPC |
| Modificar | `database/repository.py` | `get_latest_predictions_per_ticker` via RPC; remover `has_predictions_today`; 3 métodos bulk novos |
| Modificar | `tests/test_bulk_prediction_service.py` | Reescrever helper + testes para nova lógica de cache |
| Modificar | `services/bulk_prediction_service.py` | Cache `_cache`/`_cache_built_at`; `get_predictions` sem DB; `get_status` sem DB; `_run_batch` popula cache; `_persist_all` bulk |
| Modificar | `api/dependencies.py` | Remover init lazy; expor `init_bulk_prediction_service(tickers)` |
| Modificar | `main.py` | Lifespan async; busca tickers no startup |

---

## Task 1: Postgres Migration — RPC `get_latest_predictions`

**Files:**
- Criar: `database/migrations/001_get_latest_predictions.sql`

- [ ] **Step 1: Criar o arquivo de migration**

Criar `database/migrations/001_get_latest_predictions.sql` com o conteúdo exato:

```sql
CREATE OR REPLACE FUNCTION get_latest_predictions()
RETURNS TABLE (
    ticker                      text,
    price                       numeric,
    predicted_change_percentage numeric,
    confidence_level            numeric,
    prediction_date             timestamptz
)
LANGUAGE sql
STABLE
AS $$
    SELECT DISTINCT ON (ticker)
        ticker,
        price,
        predicted_change_percentage,
        confidence_level,
        prediction_date
    FROM predictions
    ORDER BY ticker, prediction_date DESC;
$$;
```

- [ ] **Step 2: Aplicar a migration no Supabase**

Usar a ferramenta MCP `mcp__supabase__apply_migration` com:
- `name`: `get_latest_predictions`
- `query`: o conteúdo SQL do arquivo acima

Expected: migration aplicada sem erros.

- [ ] **Step 3: Verificar que a função existe**

Usar a ferramenta MCP `mcp__supabase__execute_sql` com query:

```sql
SELECT routine_name FROM information_schema.routines
WHERE routine_name = 'get_latest_predictions';
```

Expected: 1 linha retornada com `routine_name = 'get_latest_predictions'`.

- [ ] **Step 4: Commit**

```bash
git add database/migrations/001_get_latest_predictions.sql
git commit -m "feat: add Postgres RPC get_latest_predictions with DISTINCT ON"
```

---

## Task 2: Repository — RPC + Bulk Methods (TDD)

**Files:**
- Criar: `tests/test_repository.py`
- Modificar: `database/repository.py`

- [ ] **Step 1: Escrever testes que falham**

Criar `tests/test_repository.py`:

```python
from unittest.mock import MagicMock, call

import pytest

from database.repository import Repository


def _make_repo():
    mock_db = MagicMock()
    return Repository(mock_db), mock_db


# ---------------------------------------------------------------------------
# get_latest_predictions_per_ticker
# ---------------------------------------------------------------------------

def test_get_latest_predictions_calls_rpc():
    repo, db = _make_repo()
    db.rpc.return_value.execute.return_value.data = [
        {"ticker": "PETR4.SA", "price": 32.15, "predicted_change_percentage": 1.2,
         "confidence_level": 87.5, "prediction_date": "2026-04-02T06:00:00+00:00"},
        {"ticker": "VALE3.SA", "price": 68.90, "predicted_change_percentage": -0.8,
         "confidence_level": 55.0, "prediction_date": "2026-04-02T06:00:00+00:00"},
    ]
    result = repo.get_latest_predictions_per_ticker()
    db.rpc.assert_called_once_with("get_latest_predictions")
    assert len(result) == 2


def test_get_latest_predictions_sorted_by_confidence_desc():
    repo, db = _make_repo()
    db.rpc.return_value.execute.return_value.data = [
        {"ticker": "A.SA", "confidence_level": 55.0, "price": 10.0,
         "predicted_change_percentage": 0.5, "prediction_date": "2026-04-02T06:00:00+00:00"},
        {"ticker": "B.SA", "confidence_level": 90.0, "price": 20.0,
         "predicted_change_percentage": 1.0, "prediction_date": "2026-04-02T06:00:00+00:00"},
    ]
    result = repo.get_latest_predictions_per_ticker()
    assert result[0]["ticker"] == "B.SA"
    assert result[1]["ticker"] == "A.SA"


def test_get_latest_predictions_returns_empty_when_no_db():
    repo = Repository(None)
    assert repo.get_latest_predictions_per_ticker() == []


def test_get_latest_predictions_returns_empty_on_exception():
    repo, db = _make_repo()
    db.rpc.side_effect = RuntimeError("network error")
    assert repo.get_latest_predictions_per_ticker() == []


# ---------------------------------------------------------------------------
# bulk_upsert_stocks
# ---------------------------------------------------------------------------

def test_bulk_upsert_stocks_calls_upsert_once():
    repo, db = _make_repo()
    repo.bulk_upsert_stocks(["PETR4.SA", "VALE3.SA"])
    db.table.assert_called_once_with("stocks")
    db.table.return_value.upsert.assert_called_once_with(
        [{"ticker": "PETR4.SA"}, {"ticker": "VALE3.SA"}],
        on_conflict="ticker",
    )


def test_bulk_upsert_stocks_noop_when_empty():
    repo, db = _make_repo()
    repo.bulk_upsert_stocks([])
    db.table.assert_not_called()


def test_bulk_upsert_stocks_noop_when_no_db():
    repo = Repository(None)
    repo.bulk_upsert_stocks(["PETR4.SA"])  # must not raise


# ---------------------------------------------------------------------------
# bulk_save_training_runs
# ---------------------------------------------------------------------------

def test_bulk_save_training_runs_calls_insert_once():
    repo, db = _make_repo()
    db.table.return_value.insert.return_value.execute.return_value.data = [
        {"id": 1, "ticker": "PETR4.SA"},
        {"id": 2, "ticker": "VALE3.SA"},
    ]
    runs = [
        {"ticker": "PETR4.SA", "model_version": "regression_v1",
         "dataset_period": "max", "val_mae": 0.5},
        {"ticker": "VALE3.SA", "model_version": "regression_v1",
         "dataset_period": "max", "val_mae": 0.8},
    ]
    result = repo.bulk_save_training_runs(runs)
    db.table.assert_called_once_with("model_training_runs")
    db.table.return_value.insert.assert_called_once_with(runs)
    assert result == {"PETR4.SA": 1, "VALE3.SA": 2}


def test_bulk_save_training_runs_returns_empty_on_no_db():
    repo = Repository(None)
    assert repo.bulk_save_training_runs([{"ticker": "X"}]) == {}


def test_bulk_save_training_runs_returns_empty_on_exception():
    repo, db = _make_repo()
    db.table.side_effect = RuntimeError("db error")
    assert repo.bulk_save_training_runs([{"ticker": "X"}]) == {}


# ---------------------------------------------------------------------------
# bulk_save_predictions
# ---------------------------------------------------------------------------

def test_bulk_save_predictions_calls_insert_once():
    repo, db = _make_repo()
    preds = [
        {"ticker": "PETR4.SA", "model_version": "regression_v1",
         "predicted_change_percentage": 1.2, "confidence_level": 87.5,
         "price": 32.15, "training_run_id": 1},
        {"ticker": "VALE3.SA", "model_version": "regression_v1",
         "predicted_change_percentage": -0.8, "confidence_level": 55.0,
         "price": 68.90, "training_run_id": 2},
    ]
    repo.bulk_save_predictions(preds)
    db.table.assert_called_once_with("predictions")
    db.table.return_value.insert.assert_called_once_with(preds)


def test_bulk_save_predictions_noop_when_empty():
    repo, db = _make_repo()
    repo.bulk_save_predictions([])
    db.table.assert_not_called()


def test_bulk_save_predictions_noop_when_no_db():
    repo = Repository(None)
    repo.bulk_save_predictions([{"ticker": "PETR4.SA"}])  # must not raise
```

- [ ] **Step 2: Rodar os testes — verificar que falham**

```bash
cd C:/Users/vitor/Documents/B3Predictor && python -m pytest tests/test_repository.py -v 2>&1 | head -30
```

Expected: `AttributeError` ou `AssertionError` — os métodos `bulk_*` não existem ainda.

- [ ] **Step 3: Implementar os novos métodos no Repository**

Substituir todo o conteúdo de `database/repository.py` por:

```python
"""Repository – thin data-access layer on top of Supabase / PostgREST.

All public methods are safe to call even when *client* is None (no-op) or
when a network error occurs (logged as warning, never re-raised).
"""

from __future__ import annotations

import logging
from datetime import date, datetime, timezone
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
```

- [ ] **Step 4: Rodar os testes do repository — verificar que passam**

```bash
cd C:/Users/vitor/Documents/B3Predictor && python -m pytest tests/test_repository.py -v
```

Expected: todos os testes PASSED.

- [ ] **Step 5: Rodar a suite completa para verificar regressões**

```bash
cd C:/Users/vitor/Documents/B3Predictor && python -m pytest --tb=short -q
```

Expected: todos os testes existentes continuam passando.

- [ ] **Step 6: Commit**

```bash
git add tests/test_repository.py database/repository.py
git commit -m "feat: add bulk repository methods and get_latest_predictions via RPC"
```

---

## Task 3: BulkPredictionService — Cache em Memória (TDD)

**Files:**
- Modificar: `tests/test_bulk_prediction_service.py`
- Modificar: `services/bulk_prediction_service.py`

- [ ] **Step 1: Reescrever os testes**

Substituir todo o conteúdo de `tests/test_bulk_prediction_service.py` por:

```python
import asyncio
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pytest

from services.bulk_prediction_service import BulkPredictionService


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sample_db_predictions():
    """Simulate rows returned by repo.get_latest_predictions_per_ticker()."""
    return [
        {
            "ticker": "PETR4.SA",
            "price": 32.15,
            "predicted_change_percentage": 1.2,
            "confidence_level": 87.5,
            "prediction_date": "2026-04-02T06:00:00+00:00",
        },
        {
            "ticker": "VALE3.SA",
            "price": 68.90,
            "predicted_change_percentage": -0.8,
            "confidence_level": 82.1,
            "prediction_date": "2026-04-02T06:00:00+00:00",
        },
    ]


def _make_repo():
    repo = MagicMock()
    repo.get_latest_predictions_per_ticker.return_value = _sample_db_predictions()
    repo.bulk_upsert_stocks.return_value = None
    repo.bulk_save_training_runs.return_value = {"PETR4.SA": 1, "VALE3.SA": 2}
    repo.bulk_save_predictions.return_value = None
    return repo


def _make_service(cache=None, cache_built_at=None, tickers=None):
    """
    Build a BulkPredictionService with a mocked repository.

    cache=None           → cold (no cache)
    cache=list           → pre-populated cache
    cache_built_at=now   → cache is fresh (today)
    cache_built_at=yesterday → cache is stale
    """
    service = BulkPredictionService(
        stock_client=MagicMock(),
        tickers=tickers or ["PETR4.SA", "VALE3.SA"],
        repository=_make_repo(),
    )
    if cache is not None:
        service._cache = cache
    if cache_built_at is not None:
        service._cache_built_at = cache_built_at
    return service


def _now():
    return datetime.now(timezone.utc)


def _yesterday():
    return datetime.now(timezone.utc) - timedelta(days=1)


# ---------------------------------------------------------------------------
# get_predictions — cache states
# ---------------------------------------------------------------------------

async def test_cold_cache_runs_batch_and_returns(monkeypatch):
    """When cache is None, batch runs synchronously and result is returned."""
    service = _make_service()  # cold
    monkeypatch.setattr(service, "_compute_all", lambda: None)

    result = await service.get_predictions()

    assert result["is_stale"] is False
    assert len(result["predictions"]) == 2
    assert service._cache is not None


async def test_fresh_cache_returns_without_computing(monkeypatch):
    """Cache from today is served directly — batch does not run."""
    service = _make_service(cache=_sample_db_predictions(), cache_built_at=_now())
    calls = []
    monkeypatch.setattr(service, "_compute_all", lambda: calls.append(1))

    result = await service.get_predictions()

    assert result["is_stale"] is False
    assert calls == [], "batch should not have run"


async def test_stale_cache_returns_stale_true_and_triggers_background_refresh(monkeypatch):
    """Cache from yesterday is served immediately (is_stale=True) while refresh is queued."""
    service = _make_service(cache=_sample_db_predictions(), cache_built_at=_yesterday())
    monkeypatch.setattr(service, "_compute_all", lambda: None)

    with patch("asyncio.create_task") as mock_task:
        result = await service.get_predictions()

    assert result["is_stale"] is True
    mock_task.assert_called_once()


async def test_response_sorted_by_confidence_desc():
    """Predictions in the response are ordered by confidence descending."""
    rows = [
        {"ticker": "A.SA", "price": 10.0, "predicted_change_percentage": 0.5,
         "confidence_level": 55.0, "prediction_date": "2026-04-02T06:00:00+00:00"},
        {"ticker": "B.SA", "price": 20.0, "predicted_change_percentage": 1.0,
         "confidence_level": 90.0, "prediction_date": "2026-04-02T06:00:00+00:00"},
        {"ticker": "C.SA", "price": 30.0, "predicted_change_percentage": -0.5,
         "confidence_level": 70.0, "prediction_date": "2026-04-02T06:00:00+00:00"},
    ]
    sorted_rows = sorted(rows, key=lambda x: x["confidence_level"], reverse=True)
    service = _make_service(cache=sorted_rows, cache_built_at=_now())

    result = await service.get_predictions()

    confidences = [p["confidence"] for p in result["predictions"]]
    assert confidences == sorted(confidences, reverse=True)


async def test_all_tickers_fail_raises(monkeypatch):
    """When _compute_all raises, ValueError propagates out of get_predictions."""
    service = _make_service()  # cold

    def _always_fails():
        raise ValueError("No predictions could be computed for any ticker")

    monkeypatch.setattr(service, "_compute_all", _always_fails)

    with pytest.raises(ValueError, match="No predictions"):
        await service.get_predictions()


async def test_response_has_computed_at_iso_format(monkeypatch):
    """computed_at must be a valid ISO-8601 datetime string."""
    service = _make_service(cache=_sample_db_predictions(), cache_built_at=_now())

    result = await service.get_predictions()

    datetime.fromisoformat(result["computed_at"])  # raises if invalid


# ---------------------------------------------------------------------------
# get_predictions — ticker skipping
# ---------------------------------------------------------------------------

async def test_failed_ticker_is_skipped(monkeypatch, large_ohlcv):
    """A ticker that raises during prediction is skipped; others are returned."""
    from integrations.stock_client import StockClient

    client = MagicMock(spec=StockClient)
    client.get_historical.side_effect = [ValueError("No data"), large_ohlcv]

    good_row = {
        "ticker": "VALE3.SA",
        "price": 68.90,
        "predicted_change_percentage": -0.8,
        "confidence_level": 82.1,
        "prediction_date": "2026-04-02T06:00:00+00:00",
    }
    repo = _make_repo()
    repo.get_latest_predictions_per_ticker.return_value = [good_row]

    service = BulkPredictionService(
        stock_client=client,
        tickers=["BAD.SA", "VALE3.SA"],
        repository=repo,
    )
    result = await service.get_predictions()

    tickers = [p["ticker"] for p in result["predictions"]]
    assert "BAD" not in tickers
    assert len(result["predictions"]) == 1


# ---------------------------------------------------------------------------
# get_status — no DB hit
# ---------------------------------------------------------------------------

def test_get_status_is_fresh_when_cache_built_today():
    """is_fresh=True when cache was built today."""
    service = _make_service(cache=_sample_db_predictions(), cache_built_at=_now())

    status = service.get_status()

    assert status["is_fresh"] is True
    service._repository = MagicMock()  # verify no DB was called — repo not set this way,
    # but we verify the mock repo from _make_service was not called for has_predictions_today
    # by checking the repo mock directly:


def test_get_status_is_not_fresh_when_cache_built_yesterday():
    """is_fresh=False when cache was built yesterday."""
    service = _make_service(cache=_sample_db_predictions(), cache_built_at=_yesterday())

    status = service.get_status()

    assert status["is_fresh"] is False


def test_get_status_is_not_fresh_when_no_cache():
    """is_fresh=False when cache is None (cold start)."""
    service = _make_service()  # cold

    status = service.get_status()

    assert status["is_fresh"] is False


def test_get_status_has_expected_keys():
    """Status response contains all required keys."""
    service = _make_service()

    status = service.get_status()

    assert set(status.keys()) == {
        "status", "is_fresh", "last_run_at", "last_run_duration_seconds",
        "last_success_at", "predictions_count", "tickers_skipped", "last_error",
    }


def test_get_status_does_not_call_repo(monkeypatch):
    """get_status must never hit the database."""
    service = _make_service(cache=_sample_db_predictions(), cache_built_at=_now())
    repo_mock = service._repo

    service.get_status()

    repo_mock.get_latest_predictions_per_ticker.assert_not_called()
    # has_predictions_today should not exist on the new repo, but also never called
    assert not hasattr(repo_mock, "has_predictions_today") or \
        not repo_mock.has_predictions_today.called


# ---------------------------------------------------------------------------
# _persist_all — bulk calls
# ---------------------------------------------------------------------------

def test_persist_all_uses_bulk_methods():
    """_persist_all must call bulk methods, not per-ticker methods."""
    service = _make_service()
    repo = service._repo
    repo.bulk_save_training_runs.return_value = {"PETR4.SA": 1, "VALE3.SA": 2}

    results = [
        {"ticker": "PETR4", "_raw_ticker": "PETR4.SA", "price": 32.15,
         "prediction": 1.2, "confidence": 87.5, "_val_mae": 0.4},
        {"ticker": "VALE3", "_raw_ticker": "VALE3.SA", "price": 68.90,
         "prediction": -0.8, "confidence": 82.1, "_val_mae": 0.6},
    ]
    service._persist_all(results)

    repo.bulk_upsert_stocks.assert_called_once_with(["PETR4.SA", "VALE3.SA"])
    repo.bulk_save_training_runs.assert_called_once()
    repo.bulk_save_predictions.assert_called_once()

    # Old per-ticker methods must NOT be called
    repo.upsert_stock.assert_not_called()
    repo.save_training_run.assert_not_called()
    repo.save_prediction.assert_not_called()
```

- [ ] **Step 2: Rodar os testes — verificar que falham**

```bash
cd C:/Users/vitor/Documents/B3Predictor && python -m pytest tests/test_bulk_prediction_service.py -v 2>&1 | head -40
```

Expected: a maioria dos testes falha — `AttributeError` ou `AssertionError` porque `_cache`, `_cache_built_at`, `_is_cache_fresh`, `bulk_*` não existem ainda.

- [ ] **Step 3: Implementar o BulkPredictionService atualizado**

Substituir todo o conteúdo de `services/bulk_prediction_service.py` por:

```python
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
    ):
        self._client = stock_client
        self._tickers = tickers
        self._repo = repository
        self._refreshing = False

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
        total = len(self._tickers)
        logger.info("=" * 60)
        logger.info("Batch started – %d tickers queued", total)
        logger.info("=" * 60)

        results = []
        skipped = 0

        for i, ticker in enumerate(self._tickers, start=1):
            logger.info("[%d/%d] Processing %s ...", i, total, ticker)
            item = self._predict_ticker(ticker, i, total)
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
```

- [ ] **Step 4: Rodar os testes do serviço — verificar que passam**

```bash
cd C:/Users/vitor/Documents/B3Predictor && python -m pytest tests/test_bulk_prediction_service.py -v
```

Expected: todos os testes PASSED.

- [ ] **Step 5: Rodar a suite completa**

```bash
cd C:/Users/vitor/Documents/B3Predictor && python -m pytest --tb=short -q
```

Expected: todos os testes passam.

- [ ] **Step 6: Commit**

```bash
git add tests/test_bulk_prediction_service.py services/bulk_prediction_service.py
git commit -m "feat: add in-memory cache to BulkPredictionService and bulk persist"
```

---

## Task 4: Startup Async — Dependencies + Lifespan

**Files:**
- Modificar: `api/dependencies.py`
- Modificar: `main.py`

Nesta task não há lógica testável unitariamente isolada, então seguimos direto para implementação e verificamos com um smoke test.

- [ ] **Step 1: Atualizar `api/dependencies.py`**

Substituir todo o conteúdo de `api/dependencies.py` por:

```python
from config import settings
from database.client import get_supabase
from database.repository import Repository
from integrations.news_client import NewsClient
from integrations.stock_client import StockClient
from models.predictor import StockPredictor
from models.sentiment_analyzer import SentimentAnalyzer
from services.bulk_prediction_service import BulkPredictionService
from services.news_service import NewsService
from services.prediction_service import PredictionService
from services.stock_service import StockService

_repository = Repository(get_supabase())

_stock_client = StockClient()
_news_client = NewsClient(api_key=settings.news_api_key)
_sentiment_analyzer = SentimentAnalyzer()
_predictor = StockPredictor()
_stock_service = StockService(_stock_client)
_news_service = NewsService(_news_client, _sentiment_analyzer)
_prediction_service = PredictionService(
    _stock_service, _news_service, _predictor, repository=_repository
)

_bulk_prediction_service: BulkPredictionService | None = None


def get_repository() -> Repository:
    return _repository


def get_stock_service() -> StockService:
    return _stock_service


def get_news_service() -> NewsService:
    return _news_service


def get_prediction_service() -> PredictionService:
    return _prediction_service


def init_bulk_prediction_service(tickers: list[str]) -> None:
    """Called once at app startup after fetching tickers asynchronously."""
    global _bulk_prediction_service
    _bulk_prediction_service = BulkPredictionService(
        stock_client=_stock_client,
        tickers=tickers,
        repository=_repository,
    )


def get_bulk_prediction_service() -> BulkPredictionService:
    if _bulk_prediction_service is None:
        raise RuntimeError("BulkPredictionService not initialized — lifespan did not complete")
    return _bulk_prediction_service
```

- [ ] **Step 2: Atualizar `main.py`**

Substituir todo o conteúdo de `main.py` por:

```python
import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from api.dependencies import init_bulk_prediction_service
from api.routes import news, predictions, stock_predictions, stocks
from integrations.ticker_client import TickerClient


@asynccontextmanager
async def lifespan(app: FastAPI):
    tickers = await asyncio.to_thread(TickerClient().fetch_ibovespa_tickers)
    init_bulk_prediction_service(tickers)
    yield


app = FastAPI(
    title="Stock Market Prediction API",
    description="Predicts stock trends using technical indicators and news sentiment analysis.",
    version="1.0.0",
    lifespan=lifespan,
)

# stock_predictions must be included before stocks to avoid /stocks/{ticker} catching "predictions"
app.include_router(stock_predictions.router)
app.include_router(predictions.router)
app.include_router(stocks.router)
app.include_router(news.router)


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": str(exc)})
```

- [ ] **Step 3: Rodar a suite completa**

```bash
cd C:/Users/vitor/Documents/B3Predictor && python -m pytest --tb=short -q
```

Expected: todos os testes passam.

- [ ] **Step 4: Smoke test — verificar startup e endpoints**

```bash
cd C:/Users/vitor/Documents/B3Predictor && uvicorn main:app --port 8000 &
```

Aguardar o log `Application startup complete.` e então:

```bash
curl -s http://localhost:8000/stocks/predictions/status
```

Expected: JSON com `"status": "idle"` e `"is_fresh": false` (cache ainda frio no startup).

```bash
curl -s http://localhost:8000/stocks | python -m json.tool
```

Expected: JSON com `"total"` e `"stocks"` (pode ser lista vazia se DB não tiver dados).

- [ ] **Step 5: Commit**

```bash
git add api/dependencies.py main.py
git commit -m "feat: async lifespan startup — init BulkPredictionService after fetching tickers"
```

---

## Self-Review

**Spec coverage:**

| Requisito do spec | Task |
|---|---|
| Postgres RPC com `DISTINCT ON` | Task 1 |
| `get_latest_predictions_per_ticker` via RPC | Task 2 |
| `has_predictions_today` removido | Task 2 (não existe no novo Repository) |
| `bulk_upsert_stocks` | Task 2 |
| `bulk_save_training_runs` retorna `{ticker: id}` | Task 2 |
| `bulk_save_predictions` | Task 2 |
| Cache `_cache` / `_cache_built_at` | Task 3 |
| `_is_cache_fresh()` usa `date.today()` | Task 3 |
| `get_predictions()` sem DB hit no hot path | Task 3 |
| `get_status()` sem DB hit | Task 3 |
| `_run_batch()` popula cache após batch | Task 3 |
| `_persist_all()` com 3 bulk calls | Task 3 |
| `dependencies.py` com `init_bulk_prediction_service` | Task 4 |
| `main.py` com lifespan async | Task 4 |

**Placeholder scan:** nenhum TBD, TODO ou "similar to task N" encontrado.

**Type consistency:**
- `bulk_save_training_runs` retorna `dict[str, int]` — `_persist_all` usa `ticker_to_run_id.get(raw_ticker)` ✓
- `_cache: list[dict] | None` — `_build_response` itera `self._cache or []` ✓
- `_is_cache_fresh()` retorna `bool` — usada em `get_predictions` e `get_status` ✓
- `init_bulk_prediction_service(tickers: list[str])` — chamada em `lifespan` com resultado de `fetch_ibovespa_tickers()` ✓
