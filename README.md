# B3Predictor

**Production-grade REST API for Brazilian stock market prediction.**  
Combines technical analysis, news sentiment, and machine learning to forecast next-day price movements for all Ibovespa tickers.

[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688)](https://fastapi.tiangolo.com/)
[![XGBoost](https://img.shields.io/badge/XGBoost-regression-orange)](https://xgboost.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

---

## Overview

B3Predictor provides two complementary prediction modes:

| Mode | Endpoint | Model | Signal sources |
|---|---|---|---|
| **Single-ticker** | `POST /predict/` | RandomForestClassifier | OHLCV + news sentiment |
| **Ibovespa bulk** | `GET /stocks/predictions` | XGBRegressor | 5 years OHLCV |

Predictions are persisted to **Supabase (PostgreSQL)**. The bulk pipeline runs in the background and serves cached results on the hot path — no ML inference on request.

---

## Quickstart

### Prerequisites

- Python 3.11+
- [Supabase](https://supabase.com) project (free tier is sufficient)
- [NewsAPI](https://newsapi.org) key (free tier, optional — sentiment falls back to 0.0 without it)

### 1. Install

```bash
git clone https://github.com/your-username/B3Predictor.git
cd B3Predictor

python -m venv .venv
source .venv/bin/activate        # Linux / macOS
.venv\Scripts\activate           # Windows

pip install -r requirements.txt
```

### 2. Configure

Create `.env` in the project root:

```env
NEWS_API_KEY=your_newsapi_key_here
SUPABASE_URL=https://your-project-id.supabase.co
SUPABASE_KEY=your_supabase_anon_key_here
```

| Variable | Required | Description |
|---|---|---|
| `NEWS_API_KEY` | Optional | NewsAPI key — sentiment is 0.0 when absent |
| `SUPABASE_URL` | Optional | Supabase project URL |
| `SUPABASE_KEY` | Optional | Supabase anon/public key |

> Without Supabase credentials the API runs in **stateless mode** — predictions are computed on every request but nothing is persisted.

### 3. Apply the schema

If this is a new Supabase project, run the DDL in the Supabase SQL editor:

<details>
<summary>Expand full schema SQL</summary>

```sql
CREATE TABLE IF NOT EXISTS stocks (
    ticker       TEXT PRIMARY KEY,
    company_name TEXT,
    sector       TEXT,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS historical_prices (
    id         BIGSERIAL PRIMARY KEY,
    ticker     TEXT NOT NULL REFERENCES stocks(ticker) ON DELETE CASCADE,
    price_date DATE NOT NULL,
    open       NUMERIC(18,6) NOT NULL,
    high       NUMERIC(18,6) NOT NULL,
    low        NUMERIC(18,6) NOT NULL,
    close      NUMERIC(18,6) NOT NULL,
    volume     BIGINT NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (ticker, price_date)
);

CREATE TABLE IF NOT EXISTS model_training_runs (
    id             BIGSERIAL PRIMARY KEY,
    ticker         TEXT NOT NULL REFERENCES stocks(ticker) ON DELETE CASCADE,
    model_version  TEXT NOT NULL,
    training_date  TIMESTAMPTZ NOT NULL DEFAULT now(),
    dataset_period TEXT,
    val_mae        NUMERIC(18,6),
    val_accuracy   NUMERIC(5,4),
    extra_metrics  JSONB,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS predictions (
    id                          BIGSERIAL PRIMARY KEY,
    ticker                      TEXT NOT NULL REFERENCES stocks(ticker) ON DELETE CASCADE,
    prediction_date             TIMESTAMPTZ NOT NULL DEFAULT now(),
    price                       NUMERIC(18,6),
    predicted_change_percentage NUMERIC(10,4),
    trend                       TEXT,
    confidence_level            NUMERIC(5,2),
    sentiment_score             NUMERIC(6,4),
    model_version               TEXT NOT NULL,
    training_run_id             BIGINT REFERENCES model_training_runs(id),
    created_at                  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Indexes
CREATE INDEX ON historical_prices (ticker, price_date DESC);
CREATE INDEX ON predictions (ticker, prediction_date DESC);
CREATE INDEX ON predictions (confidence_level DESC);
```

</details>

### 4. Run

```bash
uvicorn main:app --reload --port 8000
```

Interactive docs available at `http://localhost:8000/docs`.

---

## Architecture

```
B3Predictor/
├── integrations/              # External data sources
│   ├── stock_client.py        #   yfinance → OHLCV DataFrame
│   ├── news_client.py         #   NewsAPI → article list
│   └── ticker_client.py       #   brapi.dev → Ibovespa tickers
│
├── models/                    # ML & NLP — pure, no I/O
│   ├── sentiment_analyzer.py  #   VADER compound scoring
│   ├── predictor.py           #   RandomForestClassifier (trend)
│   └── regression_predictor.py#   XGBRegressor (% change)
│
├── services/                  # Business logic
│   ├── prediction_service.py       # Single-ticker pipeline
│   └── bulk_prediction_service.py  # Batch + DB-read for Ibovespa
│
├── database/                  # Persistence layer
│   ├── client.py              #   Supabase singleton (lazy init)
│   └── repository.py          #   All DB I/O
│
├── api/                       # HTTP layer
│   ├── schemas.py             #   Pydantic v2 request/response models
│   ├── dependencies.py        #   Singleton DI for all services
│   └── routes/
│       ├── predictions.py     #   POST /predict/
│       ├── stocks.py          #   GET /stocks | GET /stocks/{ticker}
│       ├── stock_predictions.py#  GET /stocks/predictions (+ status, refresh)
│       └── news.py            #   GET /news/{ticker}
│
├── config.py                  # pydantic-settings (.env loader)
├── main.py                    # Application entry point
└── tests/                     # Test suite (pytest)
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| API framework | FastAPI + Uvicorn |
| Validation | Pydantic v2 + pydantic-settings |
| Database | Supabase (PostgreSQL) via supabase-py 2.10 |
| Stock data | yfinance |
| Ticker list | brapi.dev |
| News data | newsapi-python |
| Sentiment | vaderSentiment (VADER) |
| ML — trend classification | scikit-learn (RandomForestClassifier) |
| ML — price regression | XGBoost (XGBRegressor) |
| Data processing | pandas, numpy, joblib |
| Testing | pytest + httpx + pytest-asyncio |
| Runtime | Python 3.11+ |

---

## API Reference

### Bulk Predictions

#### `GET /stocks/predictions`

Returns the latest Ibovespa predictions sorted by confidence. Reads exclusively from the database — no ML inference on the request path.

**Caching behavior:**

| Database state | Response | Side effect |
|---|---|---|
| Empty (first run) | Waits for batch, returns fresh data | Batch runs synchronously |
| Fresh data from today | Returns immediately | None |
| Data from a previous day | Returns stale data immediately | Background batch triggered |

**Response:**

```json
{
  "computed_at": "2026-04-03T06:00:00+00:00",
  "is_stale": false,
  "predictions": [
    {
      "ticker": "PETR4",
      "price": 38.52,
      "prediction": 1.24,
      "expected_return": 1.24,
      "confidence": 72.5
    }
  ]
}
```

| Field | Description |
|---|---|
| `computed_at` | UTC timestamp of the last batch run |
| `is_stale` | `true` when serving previous-day data while a background refresh is running |
| `prediction` | Expected next-day price change (%) — XGBoost regression output |
| `expected_return` | Alias for `prediction` |
| `confidence` | Composite model confidence score (0–100) |

---

#### `GET /stocks/predictions/status`

Returns the current state of the daily batch pipeline. Useful for monitoring dashboards and ops tooling.

**Response:**

```json
{
  "status": "idle",
  "is_fresh": true,
  "last_run_at": "2026-04-03T06:00:12+00:00",
  "last_run_duration_seconds": 187.43,
  "last_success_at": "2026-04-03T06:03:19+00:00",
  "predictions_count": 79,
  "tickers_skipped": 4,
  "last_error": null
}
```

| Field | Description |
|---|---|
| `status` | `idle` — stopped · `running` — batch in progress · `failed` — last run errored |
| `is_fresh` | `true` when predictions from today exist in the database (always queries DB) |
| `last_run_at` | When the last batch started (UTC) |
| `last_run_duration_seconds` | Duration of the last batch in seconds |
| `last_success_at` | When the last batch completed successfully (UTC) |
| `predictions_count` | Tickers successfully predicted in the last run |
| `tickers_skipped` | Tickers skipped due to insufficient data |
| `last_error` | Error message from the last failure, or `null` |

> `last_run_at`, `last_success_at`, `predictions_count`, and `tickers_skipped` are held in memory and reset on server restart. `is_fresh` always reads from the database.

---

#### `POST /stocks/predictions/refresh`

Manually triggers the daily batch. Returns `202 Accepted` immediately; the job runs in the background.

Recommended usage: invoke from a cron job each trading day at 06:00 UTC, after market close.

```bash
# Example cron — every weekday at 06:00 UTC
0 6 * * 1-5 curl -X POST https://your-api-domain/stocks/predictions/refresh
```

**Response:**

```json
{ "detail": "Batch job started in background" }
```

If a batch is already running, the duplicate request is silently ignored and `202` is returned.

---

### Single-ticker Prediction

#### `POST /predict/`

Trains a RandomForestClassifier on historical data and scores today's outlook using technical indicators and news sentiment. Persists the result to the database.

**Request:**

```json
{
  "ticker": "PETR4.SA",
  "days_back": 30
}
```

| Field | Type | Default | Description |
|---|---|---|---|
| `ticker` | string | required | Uppercase ticker symbol, e.g. `PETR4.SA`, `VALE3.SA` |
| `days_back` | int | `30` | Days of news history for sentiment scoring (1–365) |

**Response:**

```json
{
  "ticker": "PETR4.SA",
  "trend": "bullish",
  "confidence": 0.72,
  "sentiment_score": 0.18
}
```

| Field | Description |
|---|---|
| `trend` | `bullish`, `bearish`, or `neutral` |
| `confidence` | RandomForest win-class probability (0.0–1.0) |
| `sentiment_score` | Mean VADER compound score across news articles (-1.0 to 1.0) |

**Side effects (best-effort, database errors do not affect response):**
- `stocks` row upserted for the ticker
- 3 months of OHLCV rows saved to `historical_prices`
- Prediction row saved to `predictions`

---

### Stock Data

#### `GET /stocks`

Returns all tickers seen by the prediction pipeline. Populated automatically as predictions run.

**Response:**

```json
{
  "total": 2,
  "stocks": [
    { "ticker": "PETR4.SA", "company_name": null, "sector": null },
    { "ticker": "VALE3.SA", "company_name": null, "sector": null }
  ]
}
```

---

#### `GET /stocks/{ticker}`

Returns live OHLCV history for any ticker, fetched directly from yfinance.

**Query parameters:**

| Parameter | Default | Options |
|---|---|---|
| `period` | `3mo` | `1mo`, `3mo`, `6mo`, `1y`, `2y`, `5y` |

**Response:**

```json
{
  "ticker": "PETR4.SA",
  "period": "3mo",
  "data": [
    {
      "date": "2026-04-03",
      "open": 37.10,
      "high": 38.40,
      "low": 36.90,
      "close": 38.10,
      "volume": 24500000
    }
  ]
}
```

---

### News & Sentiment

#### `GET /news/{ticker}`

Returns recent news articles with per-article VADER sentiment scores.

**Query parameters:**

| Parameter | Default | Range |
|---|---|---|
| `days_back` | `7` | 1–30 |

**Response:**

```json
{
  "ticker": "VALE3.SA",
  "days_back": 7,
  "articles": [
    {
      "title": "Vale posts strong quarterly results",
      "description": "Vale exceeded analyst expectations...",
      "published_at": "2026-04-01T10:00:00Z",
      "sentiment_score": 0.62
    }
  ]
}
```

---

## Data Flow

### Single-ticker (`POST /predict/`)

```
Request
  └─ PredictionService.predict(ticker)
       ├─ StockService     → yfinance     → 3 months OHLCV
       ├─ NewsService      → NewsAPI      → articles → VADER score
       ├─ StockPredictor.train(df, sentiment)   [RandomForest]
       ├─ StockPredictor.predict(df, sentiment) → { trend, confidence }
       └─ Repository (best-effort)
            ├─ upsert_stock(ticker)
            ├─ save_historical_prices(ticker, rows)
            └─ save_prediction(ticker, trend, confidence, sentiment)
```

### Bulk Ibovespa (`GET /stocks/predictions` + batch)

```
GET /stocks/predictions
  └─ BulkPredictionService.get_predictions()
       ├─ repo.get_latest_predictions_per_ticker()   ← DB read only
       ├─ [if empty]  → run_batch() synchronously
       ├─ [if stale]  → asyncio.create_task(run_batch())   ← background
       └─ _build_response(predictions)

Batch (_compute_all):
  status → "running"
  for each Ibovespa ticker:
    ├─ StockClient  → yfinance → OHLCV (with period fallback chain)
    ├─ RegressionPredictor.train(df)    [XGBoost, 5y history]
    ├─ RegressionPredictor.predict(df)  → { change_pct, confidence }
    └─ Repository
         ├─ upsert_stock(ticker)
         ├─ save_training_run(ticker, val_mae, ...)
         └─ save_prediction(ticker, price, prediction, confidence)
  status → "idle"  (or "failed" on unhandled exception)
```

---

## Database Schema

### Tables

```
stocks
  ticker          TEXT PRIMARY KEY
  company_name    TEXT
  sector          TEXT
  created_at      TIMESTAMPTZ
  updated_at      TIMESTAMPTZ  ← auto-updated via trigger

historical_prices
  id              BIGSERIAL PK
  ticker          TEXT FK → stocks
  price_date      DATE
  open / high / low / close  NUMERIC(18,6)
  volume          BIGINT
  UNIQUE (ticker, price_date)

model_training_runs
  id              BIGSERIAL PK
  ticker          TEXT FK → stocks
  model_version   TEXT           e.g. "regression_v1"
  training_date   TIMESTAMPTZ
  dataset_period  TEXT           e.g. "5y"
  val_mae         NUMERIC
  val_accuracy    NUMERIC
  extra_metrics   JSONB

predictions
  id                          BIGSERIAL PK
  ticker                      TEXT FK → stocks
  prediction_date             TIMESTAMPTZ
  price                       NUMERIC(18,6)    last known close
  predicted_change_percentage NUMERIC(10,4)    XGBoost output (%)
  trend                       TEXT             bullish | bearish | neutral
  confidence_level            NUMERIC(5,2)     0.00–100.00
  sentiment_score             NUMERIC(6,4)     VADER compound (-1 to 1)
  model_version               TEXT
  training_run_id             BIGINT FK → model_training_runs
```

### Indexes

| Table | Index |
|---|---|
| `historical_prices` | `(ticker, price_date DESC)` |
| `predictions` | `(ticker, prediction_date DESC)` |
| `predictions` | `(confidence_level DESC)` |

### Fault tolerance

Every repository method catches all exceptions, logs a warning, and returns a safe empty value. A database outage never raises an HTTP error — only persistence is affected.

---

## Error Reference

| Scenario | HTTP Status |
|---|---|
| Invalid ticker format | `422 Unprocessable Entity` |
| Ticker not found / no data | `404 Not Found` |
| Batch produces no results | `503 Service Unavailable` |
| Duplicate refresh trigger | `202 Accepted` (ignored silently) |
| Database unavailable | Request succeeds — DB errors are logged, not raised |

Ticker validation: `^[A-Z0-9.\-\^=]+$` · max 20 characters · uppercase only.

---

## Testing

```bash
pytest
```

The test suite covers the feature engineering pipeline, model evaluator, and prediction service. Integration tests require no external services — all I/O is mocked.

---

## Known Limitations

- **`POST /predict/` retrains on every request.** The RandomForest is fit from scratch per call. Acceptable for low-traffic or exploratory use; for production, pre-train and cache the model artifact.
- **`GET /stocks` is empty until the first prediction run.** The `stocks` table is populated by the prediction pipeline, not pre-seeded.
- **`company_name` and `sector` are not yet populated.** The columns exist and brapi.dev provides this data — not yet wired up.
- **NewsAPI free tier.** Limited to 30 days of article history with rate limits. Sentiment defaults to `0.0` when the key is absent or the quota is exceeded.

---

## License

MIT
