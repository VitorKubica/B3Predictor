# Design: GET /stocks/predictions

**Date:** 2026-04-01
**Status:** Approved
**Project:** B3Predictor

---

## Overview

Add a new endpoint `GET /stocks/predictions` that returns bulk daily predictions for all configured B3 stocks, ordered by confidence (highest first). Each item includes the ticker, current price, expected next-day percentage change (regression), and a composite confidence score.

This feature is implemented as a parallel pipeline to the existing `/predict` endpoint. No existing code is modified.

---

## Requirements

- Return predictions for all tickers defined in `config/tickers.json`
- Prediction is a **numeric regression** value representing expected next-day % change (e.g., `+1.2`, `-0.8`)
- Confidence is a **composite score** (0–100) based on: model validation MAE, recent prediction consistency, asset volatility, and technical signal strength
- Historical data window: **5 years** of daily OHLCV data via yfinance (`period="5y"`)
- No data leakage: temporal train/test split (walk-forward validation)
- Results sorted descending by confidence
- Cache results in memory with a configurable TTL (default: 60 minutes)
- On cache miss with stale data: return stale data immediately + trigger background refresh
- On first access (cold cache): compute synchronously, block until done

---

## New Files

```
config/tickers.json                    # operator-managed list of B3 tickers
models/regression_predictor.py         # XGBoost regressor + volatility ensemble
services/bulk_prediction_service.py    # orchestration, in-memory cache, TTL, background refresh
api/routes/stock_predictions.py        # GET /stocks/predictions route
```

### Modified Files

```
api/schemas.py          # add StockPredictionItem, StockPredictionsResponse
api/dependencies.py     # add get_bulk_prediction_service singleton
main.py                 # include stock_predictions router
```

---

## Ticker Configuration

`config/tickers.json` is a simple JSON array managed by the operator:

```json
["PETR4.SA", "VALE3.SA", "ITUB4.SA", "BBDC4.SA", "ABEV3.SA"]
```

The `.SA` suffix is required for yfinance to resolve B3 tickers. The service reads this file at startup and caches the list in memory.

---

## ML Model: RegressionPredictor

### Target variable

`next_day_return = (Close[t+1] - Close[t]) / Close[t] * 100`

Computed without lookahead: labels are shifted by -1 and the last row is dropped from training.

### Feature engineering

| Feature | Description |
|---|---|
| `sma5`, `sma20` | Simple moving averages |
| `ema12`, `ema26` | Exponential moving averages |
| `macd` | EMA12 - EMA26 |
| `rsi14` | Wilder RSI (14 periods) |
| `daily_return` | Close pct_change |
| `volatility_20` | Rolling 20-day std of daily_return |
| `volume_ratio` | Volume / 20-day rolling mean volume |
| `bb_width` | Bollinger Band width (20-day, 2 std) |
| `atr14` | Average True Range (14 periods) |

### Training strategy

Walk-forward temporal validation:
- Train on oldest 80% of data
- Validate on remaining 20% (never shuffled)
- No future data leaks into features (all indicators use only past values via `.rolling()` and `.ewm()`)

### Model architecture

**Base model:** `XGBRegressor` with hyperparameters tuned to avoid overfitting:
```python
XGBRegressor(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=1.0,
    random_state=42,
)
```

**Volatility adjustment (ensemble):** The raw XGBoost prediction is scaled by a volatility multiplier:
```
adjusted_prediction = xgb_prediction * clamp(1 / (1 + volatility_20_recent), 0.5, 1.0)
```

This dampens large predictions during high-volatility regimes, which reduces overconfident signals.

### Confidence score (0–100)

Composite of four signals, each normalized to [0, 1] and weighted:

| Signal | Weight | Description |
|---|---|---|
| `mae_score` | 35% | `1 / (1 + MAE_validation)` — lower MAE = higher confidence |
| `consistency_score` | 25% | Fraction of last 20 validation predictions with correct sign |
| `volatility_score` | 25% | `1 / (1 + volatility_20_recent)` — lower volatility = higher confidence |
| `signal_score` | 15% | Normalized distance of RSI from neutral zone (30–70) |

```
confidence = (mae_score * 0.35 + consistency_score * 0.25 + volatility_score * 0.25 + signal_score * 0.15) * 100
```

---

## Cache Strategy

`BulkPredictionService` holds an in-memory cache:

```python
_cache: list[dict] | None = None
_cache_computed_at: datetime | None = None
_cache_ttl: timedelta = timedelta(minutes=60)
_refresh_lock: asyncio.Lock  # prevents concurrent refreshes
```

**Request flow:**

1. Cache valid (age < TTL) → return immediately
2. Cache stale (age ≥ TTL) + stale data exists → return stale data + fire background task to refresh
3. No cache (first request) → compute synchronously, store, return

Background refresh uses `asyncio.create_task()` within the FastAPI async context. The lock ensures only one refresh runs at a time.

---

## API

### Endpoint

```
GET /stocks/predictions
```

### Response schema

```python
class StockPredictionItem(BaseModel):
    ticker: str
    price: float
    prediction: float        # expected next-day % change, e.g. +1.2 or -0.8
    confidence: float        # 0.0 to 100.0

class StockPredictionsResponse(BaseModel):
    computed_at: str         # ISO 8601 timestamp of when predictions were calculated
    is_stale: bool           # true if serving from stale cache while refresh is in progress
    predictions: list[StockPredictionItem]  # sorted by confidence descending
```

### Example response

```json
{
  "computed_at": "2026-04-01T18:30:00Z",
  "is_stale": false,
  "predictions": [
    { "ticker": "PETR4", "price": 32.15, "prediction": 1.2, "confidence": 87.5 },
    { "ticker": "VALE3", "price": 68.90, "prediction": -0.8, "confidence": 82.1 }
  ]
}
```

### Error handling

- If yfinance returns no data for a ticker, that ticker is skipped (logged as warning); the endpoint never fails for a single bad ticker
- If all tickers fail, returns HTTP 503 with `{"detail": "No predictions available"}`
- TTL and ticker list are configurable via `config.py` / `.env`

---

## Data Flow Diagram

```
GET /stocks/predictions
         │
         ▼
BulkPredictionService.get_predictions()
         │
    ┌────┴────────────────────────────────┐
    │ cache valid?                        │
    │  YES → return immediately           │
    │  NO + stale exists → return stale  │
    │         + asyncio.create_task(      │
    │             _refresh_cache())       │
    │  NO + no cache → await _refresh()  │
    └────────────────────────────────────┘
                     │
              _refresh_cache()
                     │
         for ticker in tickers.json:
                     │
         StockClient.get_historical(ticker, "5y")
                     │
         RegressionPredictor.train(df)
              └─ walk-forward split (80/20)
              └─ compute features (no leakage)
              └─ fit XGBRegressor
              └─ compute confidence score
                     │
         RegressionPredictor.predict(df)
              └─ predict last row
              └─ apply volatility adjustment
                     │
         StockService.get_stock_data(ticker)
              └─ extract latest close price
                     │
         accumulate results
                     │
         sort by confidence desc
                     │
         store in _cache + update _cache_computed_at
```

---

## Testing Strategy

- `test_regression_predictor.py` — unit tests: feature computation, no-lookahead check, train/predict contract, confidence score bounds (0–100)
- `test_bulk_prediction_service.py` — unit tests: cache hit/miss/stale logic, background refresh trigger, single-ticker failure isolation
- `test_api_stock_predictions.py` — integration test with mocked `BulkPredictionService`: response schema, sort order, `is_stale` flag, 503 on all-fail

All tests follow the existing project pattern (pytest + unittest.mock).

---

## Dependencies Added

- `xgboost` — gradient boosting regressor (no other new dependencies)

---

## Out of Scope (future work)

- Model persistence to disk (survive restarts without retraining)
- Per-ticker TTL based on market hours
- Macroeconomic indicators
- Sentiment integration into regression model
- Admin endpoint to force cache invalidation
