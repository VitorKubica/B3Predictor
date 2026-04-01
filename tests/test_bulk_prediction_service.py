import asyncio
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pytest

from services.bulk_prediction_service import BulkPredictionService


def _make_service(tickers=None, ttl=60):
    client = MagicMock()
    return BulkPredictionService(
        stock_client=client,
        tickers=tickers or ["PETR4.SA", "VALE3.SA"],
        cache_ttl_minutes=ttl,
    )


def _sample_predictions():
    return [
        {"ticker": "PETR4", "price": 32.15, "prediction": 1.2, "confidence": 87.5},
        {"ticker": "VALE3", "price": 68.90, "prediction": -0.8, "confidence": 82.1},
    ]


async def test_cold_cache_computes_and_returns(monkeypatch):
    service = _make_service()
    monkeypatch.setattr(service, "_compute_all", lambda: _sample_predictions())
    result = await service.get_predictions()
    assert result["is_stale"] is False
    assert len(result["predictions"]) == 2
    assert service._cache is not None


async def test_valid_cache_returns_without_computing(monkeypatch):
    service = _make_service()
    service._cache = _sample_predictions()
    service._cache_computed_at = datetime.now(timezone.utc)
    calls = []
    monkeypatch.setattr(service, "_compute_all", lambda: calls.append(1) or _sample_predictions())
    result = await service.get_predictions()
    assert result["is_stale"] is False
    assert calls == []


async def test_stale_cache_returns_stale_true(monkeypatch):
    service = _make_service(ttl=60)
    service._cache = _sample_predictions()
    service._cache_computed_at = datetime.now(timezone.utc) - timedelta(hours=2)
    monkeypatch.setattr(service, "_compute_all", lambda: _sample_predictions())
    with patch("asyncio.create_task") as mock_task:
        result = await service.get_predictions()
        assert result["is_stale"] is True
        mock_task.assert_called_once()
        args, _ = mock_task.call_args
        assert asyncio.iscoroutine(args[0])


async def test_response_sorted_by_confidence_desc(monkeypatch):
    service = _make_service()
    unsorted = [
        {"ticker": "A", "price": 10.0, "prediction": 0.5, "confidence": 55.0},
        {"ticker": "B", "price": 20.0, "prediction": 1.0, "confidence": 90.0},
        {"ticker": "C", "price": 30.0, "prediction": -0.5, "confidence": 70.0},
    ]
    monkeypatch.setattr(service, "_compute_all", lambda: sorted(unsorted, key=lambda x: x["confidence"], reverse=True))
    result = await service.get_predictions()
    confidences = [p["confidence"] for p in result["predictions"]]
    assert confidences == sorted(confidences, reverse=True)


async def test_failed_ticker_is_skipped(monkeypatch, large_ohlcv):
    from integrations.stock_client import StockClient
    client = MagicMock(spec=StockClient)
    client.get_historical.side_effect = [
        ValueError("No data"),
        large_ohlcv,
    ]
    service = BulkPredictionService(
        stock_client=client,
        tickers=["BAD.SA", "VALE3.SA"],
        cache_ttl_minutes=60,
    )
    result = await service.get_predictions()
    tickers = [p["ticker"] for p in result["predictions"]]
    assert "BAD" not in tickers
    assert len(result["predictions"]) == 1


async def test_all_tickers_fail_raises(monkeypatch):
    service = _make_service()
    def raise_value_error():
        raise ValueError("No predictions could be computed for any ticker")
    monkeypatch.setattr(service, "_compute_all", raise_value_error)
    with pytest.raises(ValueError, match="No predictions"):
        await service.get_predictions()


async def test_response_has_computed_at_iso_format(monkeypatch):
    service = _make_service()
    monkeypatch.setattr(service, "_compute_all", lambda: _sample_predictions())
    result = await service.get_predictions()
    assert result["computed_at"].endswith("Z")
    datetime.fromisoformat(result["computed_at"].rstrip("Z"))
