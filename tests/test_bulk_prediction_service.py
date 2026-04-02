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


def _make_service(cache=None, cache_built_at=None, tickers=None, max_workers=2):
    """
    Build a BulkPredictionService with a mocked repository.

    cache=None           → cold (no cache)
    cache=list           → pre-populated cache
    cache_built_at=now   → cache is fresh (today)
    cache_built_at=yesterday → cache is stale
    max_workers          → parallelism for _compute_all (2 in tests for speed)
    """
    service = BulkPredictionService(
        stock_client=MagicMock(),
        tickers=tickers or ["PETR4.SA", "VALE3.SA"],
        repository=_make_repo(),
        max_workers=max_workers,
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


async def test_response_has_computed_at_iso_format():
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


def test_get_status_does_not_call_repo():
    """get_status must never hit the database."""
    service = _make_service(cache=_sample_db_predictions(), cache_built_at=_now())
    repo_mock = service._repo

    service.get_status()

    repo_mock.get_latest_predictions_per_ticker.assert_not_called()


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


# ---------------------------------------------------------------------------
# parallel processing
# ---------------------------------------------------------------------------

def test_service_accepts_max_workers_param():
    """BulkPredictionService deve aceitar max_workers no construtor."""
    service = BulkPredictionService(
        stock_client=MagicMock(),
        tickers=["PETR4.SA"],
        repository=_make_repo(),
        max_workers=2,
    )
    assert service._max_workers == 2


def test_service_default_max_workers_is_4():
    """max_workers padrão deve ser 4."""
    service = BulkPredictionService(
        stock_client=MagicMock(),
        tickers=["PETR4.SA"],
        repository=_make_repo(),
    )
    assert service._max_workers == 4


def test_compute_all_processes_all_tickers(monkeypatch):
    """_compute_all deve processar todos os tickers (com ou sem paralelismo)."""
    import threading

    call_log: list[str] = []
    lock = threading.Lock()

    def fake_predict(ticker, pos, total):
        with lock:
            call_log.append(ticker)
        return {
            "ticker": ticker.replace(".SA", ""),
            "_raw_ticker": ticker,
            "price": 10.0,
            "prediction": 0.5,
            "confidence": 75.0,
            "_val_mae": 0.3,
        }

    service = _make_service(max_workers=2)
    monkeypatch.setattr(service, "_predict_ticker", fake_predict)
    monkeypatch.setattr(service, "_persist_all", lambda results: None)

    service._compute_all()

    assert set(call_log) == {"PETR4.SA", "VALE3.SA"}
    assert len(call_log) == 2
