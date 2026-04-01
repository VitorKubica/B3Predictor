# B3Predictor

A REST API for stock market trend prediction, combining **technical analysis** and **news sentiment** to classify the next-day movement of any publicly traded ticker as **bullish**, **bearish**, or **neutral**.

Built with FastAPI, scikit-learn, and VADER sentiment analysis.

---

## How It Works

For each prediction request, the API:

1. Fetches historical OHLCV data via **yfinance**
2. Computes technical indicators: RSI (Wilder), SMA 5/20, MACD, daily return
3. Fetches recent news articles via **NewsAPI** and scores sentiment with **VADER**
4. Trains a **RandomForestClassifier** on labeled historical data (±1% next-day return → bullish/bearish/neutral)
5. Returns the predicted trend, model confidence, and sentiment score

> Model retrains on every request (MVP design — acceptable latency for exploratory use).

---

## Architecture

```
B3Predictor/
├── integrations/        # External data sources
│   ├── stock_client.py  #   yfinance wrapper → pd.DataFrame (OHLCV)
│   └── news_client.py   #   NewsAPI wrapper  → list[dict]
│
├── models/              # ML & NLP
│   ├── sentiment_analyzer.py  # VADER: analyze(text) → float
│   └── stock_predictor.py     # RandomForest: train/predict
│
├── services/            # Business logic
│   ├── stock_service.py
│   ├── news_service.py
│   └── prediction_service.py  # Orchestrates integrations + models
│
├── api/                 # HTTP layer
│   ├── schemas.py       # Pydantic v2 request/response models
│   ├── dependencies.py  # Singleton DI for services
│   └── routes/
│       ├── predictions.py  # POST /predict/
│       ├── stocks.py       # GET  /stocks/{ticker}
│       └── news.py         # GET  /news/{ticker}
│
├── config.py            # pydantic-settings (.env loader)
├── main.py              # App entry point
└── tests/               # 39 passing tests
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| API framework | FastAPI + Uvicorn |
| Validation | Pydantic v2 + pydantic-settings |
| Stock data | yfinance |
| News data | newsapi-python |
| Sentiment | vaderSentiment |
| ML model | scikit-learn (RandomForestClassifier) |
| Data processing | pandas, numpy, joblib |
| Testing | pytest + httpx |
| Runtime | Python 3.11+ |

---

## Getting Started

### Prerequisites

- Python 3.11+
- A free [NewsAPI](https://newsapi.org) API key

### 1. Clone and set up the environment

```bash
git clone https://github.com/your-username/B3Predictor.git
cd B3Predictor

python -m venv .venv
source .venv/bin/activate        # Linux/macOS
.venv\Scripts\activate           # Windows

pip install -r requirements.txt
```

### 2. Configure environment variables

Create a `.env` file in the project root:

```env
NEWS_API_KEY=your_newsapi_key_here
```

> Without this key, the app starts normally but news/sentiment features will fail.

### 3. Run the API

```bash
uvicorn main:app --reload --port 8000
```

Interactive docs available at: `http://localhost:8000/docs`

---

## API Reference

### `POST /predict/`

Predicts the next-day trend for a given ticker using ML + sentiment.

**Request body:**

```json
{
  "ticker": "PETR4.SA",
  "days_back": 30
}
```

| Field | Type | Default | Description |
|---|---|---|---|
| `ticker` | string | required | Uppercase ticker symbol (e.g. `AAPL`, `PETR4.SA`) |
| `days_back` | int | `30` | Days of news history for sentiment (1–365) |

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
| `confidence` | Model confidence (0.0–1.0) |
| `sentiment_score` | Avg. VADER compound score across news articles (-1.0 to 1.0) |

---

### `GET /stocks/{ticker}`

Returns historical OHLCV data for the given ticker.

**Parameters:**

| Param | Location | Default | Description |
|---|---|---|---|
| `ticker` | path | required | Uppercase ticker symbol |
| `period` | query | `3mo` | yfinance period (e.g. `1mo`, `6mo`, `1y`) |

**Example:**

```
GET /stocks/AAPL?period=1mo
```

**Response:**

```json
{
  "ticker": "AAPL",
  "period": "1mo",
  "data": [
    {
      "date": "2026-03-01",
      "open": 172.5,
      "high": 175.0,
      "low": 171.2,
      "close": 174.1,
      "volume": 58340000
    }
  ]
}
```

---

### `GET /news/{ticker}`

Returns recent news articles with per-article sentiment scores.

**Parameters:**

| Param | Location | Default | Description |
|---|---|---|---|
| `ticker` | path | required | Uppercase ticker symbol |
| `days_back` | query | `7` | Days of history to fetch (1–30) |

**Example:**

```
GET /news/VALE3.SA?days_back=7
```

**Response:**

```json
{
  "ticker": "VALE3.SA",
  "days_back": 7,
  "articles": [
    {
      "title": "Vale posts strong quarterly results",
      "description": "Vale exceeded analyst expectations...",
      "published_at": "2026-03-28T10:00:00Z",
      "sentiment_score": 0.62
    }
  ]
}
```

---

## Error Handling

| Scenario | HTTP Status |
|---|---|
| Invalid ticker format | `422 Unprocessable Entity` |
| Ticker not found / no data | `404 Not Found` |

Ticker validation pattern: `^[A-Z0-9.\-\^=]+$` (max 20 chars)

---

## Running Tests

```bash
pytest
```

39 tests covering integrations, models, services, and API routes.

---

## Known Limitations

- **Model retrains per request** — no caching. Fine for MVP, not suitable for high-traffic production.
- **requirements.txt is unpinned** — pin versions before setting up CI/CD.
- **NEWS_API_KEY required** for sentiment features — the free tier has rate limits and only returns 30 days of history.

---

## License

MIT
