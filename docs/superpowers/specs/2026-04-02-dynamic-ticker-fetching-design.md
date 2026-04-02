# Dynamic Ticker Fetching — Design Spec

**Date:** 2026-04-02
**Status:** Approved

## Problem

Tickers are currently hardcoded in `config/tickers.json` (8 stocks). The goal is to replace this with dynamic fetching from brapi.dev, returning all Ibovespa constituents at app startup.

---

## Decisions

| Question | Decision |
|----------|----------|
| Data source | brapi.dev (public, no auth required) |
| Ticker universe | Ibovespa index constituents only |
| Fallback strategy | In-memory cache from last successful fetch |
| Refresh frequency | Once at app startup |
| Old tickers.json | Remove |

---

## Architecture

### New file: `integrations/ticker_client.py`

Class `TickerClient` with a single public method:

```python
def fetch_ibovespa_tickers(self) -> list[str]
```

- Makes GET request to `https://brapi.dev/api/quote/list?type=stock&index=IBOVESPA`
- Extracts ticker symbols from response, ensuring `.SA` suffix
- Stores result in class-level `_last_known: list[str]`
- Timeout: 10 seconds
- Returns `list[str]`

### Error handling

| Scenario | Behavior |
|----------|----------|
| Request fails, `_last_known` has data | Log warning, return `_last_known` |
| Request fails, `_last_known` is empty | Raise `RuntimeError` with clear message — app fails to start |
| Success | Update `_last_known`, return tickers |

---

## Data Flow

**Happy path (startup):**
```
FastAPI lifespan start
  → TickerClient.fetch_ibovespa_tickers()
    → GET brapi.dev/api/quote/list?type=stock&index=IBOVESPA
    → Parse tickers, ensure ".SA" suffix
    → Store in _last_known
    → Return list[str]
  → BulkPredictionService initialized with ticker list
  → App starts normally
```

**Error path (brapi.dev unavailable):**
```
TickerClient.fetch_ibovespa_tickers() raises HTTP exception
  → _last_known not empty → log warning, return cached list
  → _last_known empty    → raise RuntimeError, app fails with clear log
```

---

## File Changes

### Created
- `integrations/ticker_client.py` — `TickerClient` class

### Modified
- `main.py` — expand `lifespan` to call `TickerClient` on startup
- `api/dependencies.py` — receive ticker list from lifespan instead of `load_tickers()`
- `config.py` — remove `load_tickers()` function

### Removed
- `config/tickers.json`

### Unchanged
- `services/bulk_prediction_service.py` — interface unchanged, still receives `list[str]`
- All routes, other services, and models

---

## Testing

### New
- `tests/integrations/test_ticker_client.py`
  - Successful fetch returns list with `.SA` suffixes
  - HTTP failure with populated `_last_known` → returns cached list + logs warning
  - HTTP failure with empty `_last_known` → raises `RuntimeError`
  - Mock `httpx` or `requests` (whichever is used for the HTTP call)

### Removed/Updated
- Any test referencing `load_tickers()` or `tickers.json`

---

## Out of Scope

- Periodic refresh while app is running (only at startup)
- Persisting cache to disk between process restarts
- Supporting other indices or asset types (FIIs, ETFs, BDRs)
