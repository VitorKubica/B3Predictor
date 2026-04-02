# Dynamic Ticker Fetching Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the static `config/tickers.json` with a `TickerClient` that fetches Ibovespa constituents from brapi.dev at app startup, falling back to in-memory cache on failure.

**Architecture:** A new `integrations/ticker_client.py` follows the existing client pattern (`StockClient`, `NewsClient`). `api/dependencies.py` calls `TickerClient().fetch_ibovespa_tickers()` instead of `load_tickers()` — since dependencies are initialized at module import (which happens at startup), no lifespan changes are needed. The `_last_known` class variable persists the last successful result as a fallback.

**Tech Stack:** Python, httpx (already in requirements.txt), unittest.mock for tests.

---

## File Map

| Action | File | Responsibility |
|--------|------|----------------|
| Create | `integrations/ticker_client.py` | Fetch Ibovespa tickers from brapi.dev, cache fallback |
| Create | `tests/test_ticker_client.py` | Unit tests for TickerClient |
| Modify | `api/dependencies.py` | Replace `load_tickers()` with `TickerClient().fetch_ibovespa_tickers()` |
| Modify | `config.py` | Remove `load_tickers()` and `import json` |
| Delete | `config/tickers.json` | No longer needed |

---

## Task 1: Create `TickerClient` with tests

**Files:**
- Create: `integrations/ticker_client.py`
- Create: `tests/test_ticker_client.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_ticker_client.py
import pytest
from unittest.mock import patch, MagicMock
from integrations.ticker_client import TickerClient


@pytest.fixture(autouse=True)
def reset_cache():
    """Reset class-level cache between tests."""
    TickerClient._last_known = []
    yield
    TickerClient._last_known = []


def _mock_response(tickers: list[str]):
    response = MagicMock()
    response.json.return_value = {
        "stocks": [{"stock": t} for t in tickers]
    }
    response.raise_for_status.return_value = None
    return response


def test_fetch_returns_tickers_with_sa_suffix():
    mock_resp = _mock_response(["PETR4", "VALE3", "ITUB4"])
    with patch("integrations.ticker_client.httpx.get", return_value=mock_resp):
        result = TickerClient().fetch_ibovespa_tickers()
    assert result == ["PETR4.SA", "VALE3.SA", "ITUB4.SA"]


def test_fetch_does_not_duplicate_sa_suffix():
    mock_resp = _mock_response(["PETR4.SA", "VALE3"])
    with patch("integrations.ticker_client.httpx.get", return_value=mock_resp):
        result = TickerClient().fetch_ibovespa_tickers()
    assert result == ["PETR4.SA", "VALE3.SA"]


def test_fetch_updates_last_known_cache():
    mock_resp = _mock_response(["PETR4", "VALE3"])
    with patch("integrations.ticker_client.httpx.get", return_value=mock_resp):
        TickerClient().fetch_ibovespa_tickers()
    assert TickerClient._last_known == ["PETR4.SA", "VALE3.SA"]


def test_fetch_uses_cache_on_http_failure():
    TickerClient._last_known = ["PETR4.SA", "VALE3.SA"]
    with patch("integrations.ticker_client.httpx.get", side_effect=Exception("timeout")):
        result = TickerClient().fetch_ibovespa_tickers()
    assert result == ["PETR4.SA", "VALE3.SA"]


def test_fetch_raises_runtime_error_when_no_cache():
    with patch("integrations.ticker_client.httpx.get", side_effect=Exception("timeout")):
        with pytest.raises(RuntimeError, match="no cache available"):
            TickerClient().fetch_ibovespa_tickers()
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd /c/Users/vitor/Documents/B3Predictor && python -m pytest tests/test_ticker_client.py -v
```

Expected: `ModuleNotFoundError: No module named 'integrations.ticker_client'`

- [ ] **Step 3: Create `integrations/ticker_client.py`**

```python
import logging
import httpx

logger = logging.getLogger(__name__)


class TickerClient:
    _last_known: list[str] = []

    def fetch_ibovespa_tickers(self) -> list[str]:
        try:
            response = httpx.get(
                "https://brapi.dev/api/quote/list",
                params={"type": "stock", "index": "IBOVESPA"},
                timeout=10.0,
            )
            response.raise_for_status()
            data = response.json()
            tickers = [
                s["stock"] if s["stock"].endswith(".SA") else s["stock"] + ".SA"
                for s in data["stocks"]
            ]
            TickerClient._last_known = tickers
            return tickers
        except Exception:
            if TickerClient._last_known:
                logger.warning("brapi.dev unreachable — using cached ticker list (%d tickers)", len(TickerClient._last_known))
                return TickerClient._last_known
            raise RuntimeError(
                "Failed to fetch Ibovespa tickers from brapi.dev and no cache available"
            )
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
cd /c/Users/vitor/Documents/B3Predictor && python -m pytest tests/test_ticker_client.py -v
```

Expected: 5 tests PASSED

- [ ] **Step 5: Commit**

```bash
cd /c/Users/vitor/Documents/B3Predictor && git add integrations/ticker_client.py tests/test_ticker_client.py && git commit -m "feat: add TickerClient to fetch Ibovespa tickers from brapi.dev"
```

---

## Task 2: Wire `TickerClient` into `dependencies.py` (lazy initialization)

**Files:**
- Modify: `api/dependencies.py`

> **Why lazy init?** `api/dependencies.py` is imported at module level by test files. If `fetch_ibovespa_tickers()` ran at import time, every test run would make a real HTTP call to brapi.dev. With lazy init, the call only happens on the first real request to `get_bulk_prediction_service()` — tests that use `app.dependency_overrides` never trigger it.

- [ ] **Step 1: Update `api/dependencies.py`**

Replace the entire file with:

```python
from config import settings
from integrations.stock_client import StockClient
from integrations.news_client import NewsClient
from integrations.ticker_client import TickerClient
from models.sentiment_analyzer import SentimentAnalyzer
from models.predictor import StockPredictor
from services.stock_service import StockService
from services.news_service import NewsService
from services.prediction_service import PredictionService
from services.bulk_prediction_service import BulkPredictionService

_stock_client = StockClient()
_news_client = NewsClient(api_key=settings.news_api_key)
_sentiment_analyzer = SentimentAnalyzer()
_predictor = StockPredictor()
_stock_service = StockService(_stock_client)
_news_service = NewsService(_news_client, _sentiment_analyzer)
_prediction_service = PredictionService(_stock_service, _news_service, _predictor)

_bulk_prediction_service: BulkPredictionService | None = None


def get_stock_service() -> StockService:
    return _stock_service


def get_news_service() -> NewsService:
    return _news_service


def get_prediction_service() -> PredictionService:
    return _prediction_service


def get_bulk_prediction_service() -> BulkPredictionService:
    global _bulk_prediction_service
    if _bulk_prediction_service is None:
        _bulk_prediction_service = BulkPredictionService(
            stock_client=_stock_client,
            tickers=TickerClient().fetch_ibovespa_tickers(),
            cache_ttl_minutes=settings.cache_ttl_minutes,
        )
    return _bulk_prediction_service
```

- [ ] **Step 2: Run existing tests to verify nothing broke**

```bash
cd /c/Users/vitor/Documents/B3Predictor && python -m pytest tests/test_api_stock_predictions.py tests/test_bulk_prediction_service.py -v
```

Expected: all tests PASSED. No real HTTP call to brapi.dev is made because tests override `get_bulk_prediction_service` before the route runs.

- [ ] **Step 3: Commit**

```bash
cd /c/Users/vitor/Documents/B3Predictor && git add api/dependencies.py && git commit -m "feat: wire TickerClient into dependencies with lazy init, replacing load_tickers()"
```

---

## Task 3: Remove `load_tickers()` and `tickers.json`

**Files:**
- Modify: `config.py`
- Delete: `config/tickers.json`

- [ ] **Step 1: Remove `load_tickers()` from `config.py`**

Replace the entire `config.py` with:

```python
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    news_api_key: str = ""
    cache_ttl_minutes: int = 60

    model_config = {"env_file": ".env"}


settings = Settings()
```

- [ ] **Step 2: Delete `config/tickers.json`**

```bash
rm /c/Users/vitor/Documents/B3Predictor/config/tickers.json
```

- [ ] **Step 3: Run the full test suite**

```bash
cd /c/Users/vitor/Documents/B3Predictor && python -m pytest -v
```

Expected: all tests PASSED. No test should reference `load_tickers` or `tickers.json`.

- [ ] **Step 4: Commit**

```bash
cd /c/Users/vitor/Documents/B3Predictor && git add config.py && git rm config/tickers.json && git commit -m "chore: remove load_tickers() and static tickers.json"
```
