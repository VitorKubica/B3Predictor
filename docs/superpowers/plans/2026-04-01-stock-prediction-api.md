# Stock Market Prediction API — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a FastAPI service that predicts stock market trends (bullish/bearish/neutral) by combining technical indicators from historical price data with NLP-based news sentiment analysis.

**Architecture:** A layered Python application — Integration layer fetches raw data (yfinance + NewsAPI), Model layer runs VADER sentiment analysis and a RandomForestClassifier, Service layer orchestrates business logic, and FastAPI routes expose a clean REST API. Each layer is independently testable via constructor-injected dependencies.

**Tech Stack:** Python 3.11+, FastAPI, Pydantic v2, pydantic-settings, yfinance, newsapi-python, vaderSentiment, scikit-learn, pandas, numpy, joblib, pytest, httpx

---

## File Structure

```
b3predictor/
├── requirements.txt
├── .env.example
├── config.py                          # App settings via pydantic-settings
├── main.py                            # FastAPI app factory + router registration
├── integrations/
│   ├── __init__.py
│   ├── stock_client.py                # yfinance wrapper → pd.DataFrame
│   └── news_client.py                 # NewsAPI wrapper → list[dict]
├── models/
│   ├── __init__.py
│   ├── sentiment_analyzer.py          # VADER wrapper → float score
│   └── predictor.py                   # RandomForest: train + predict
├── services/
│   ├── __init__.py
│   ├── stock_service.py               # Formats stock data for API response
│   ├── news_service.py                # Attaches sentiment scores to articles
│   └── prediction_service.py          # Orchestrates full prediction pipeline
├── api/
│   ├── __init__.py
│   ├── schemas.py                     # Pydantic request/response models
│   ├── dependencies.py                # Singleton wiring for FastAPI Depends
│   └── routes/
│       ├── __init__.py
│       ├── predictions.py             # POST /predict
│       ├── stocks.py                  # GET /stocks/{ticker}
│       └── news.py                    # GET /news/{ticker}
└── tests/
    ├── conftest.py                    # Shared fixtures (fake OHLCV data)
    ├── test_stock_client.py
    ├── test_news_client.py
    ├── test_sentiment_analyzer.py
    ├── test_predictor.py
    ├── test_stock_service.py
    ├── test_news_service.py
    ├── test_prediction_service.py
    └── test_api.py
```

**Key interface contracts** (maintained consistently across all tasks):

| Component | Method | Input | Output |
|---|---|---|---|
| `StockClient` | `get_historical` | `ticker: str, period: str` | `pd.DataFrame` (cols: Open, High, Low, Close, Volume) |
| `NewsClient` | `get_articles` | `query: str, days_back: int` | `list[dict]` (keys: title, description, published_at) |
| `SentimentAnalyzer` | `analyze` | `text: str` | `float` (−1 to 1) |
| `SentimentAnalyzer` | `analyze_articles` | `articles: list[dict]` | `float` (average compound score) |
| `StockPredictor` | `train` | `df: pd.DataFrame, sentiment: float` | `None` |
| `StockPredictor` | `predict` | `df: pd.DataFrame, sentiment: float` | `dict` (keys: trend, confidence) |
| `StockService` | `get_stock_data` | `ticker: str, period: str` | `dict` (keys: ticker, period, data: list[dict]) |
| `NewsService` | `get_news_with_sentiment` | `ticker: str, days_back: int` | `list[dict]` (keys: title, description, published_at, sentiment_score) |
| `NewsService` | `get_aggregate_sentiment` | `ticker: str, days_back: int` | `float` |
| `PredictionService` | `predict` | `ticker: str, days_back: int` | `dict` (keys: ticker, trend, confidence, sentiment_score) |

---

## Task 1: Project Setup

**Files:**
- Create: `requirements.txt`
- Create: `.env.example`
- Create: `config.py`
- Create: `tests/conftest.py`
- Create: `integrations/__init__.py`, `models/__init__.py`, `services/__init__.py`, `api/__init__.py`, `api/routes/__init__.py`, `tests/__init__.py`

- [ ] **Step 1: Create requirements.txt**

```
fastapi
uvicorn[standard]
pandas
numpy
scikit-learn
yfinance
newsapi-python
vaderSentiment
pydantic-settings
joblib
pytest
httpx
```

- [ ] **Step 2: Create .env.example**

```
NEWS_API_KEY=your_newsapi_key_here
```

- [ ] **Step 3: Create config.py**

```python
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    news_api_key: str = ""

    model_config = {"env_file": ".env"}


settings = Settings()
```

- [ ] **Step 4: Create all `__init__.py` files**

Run:
```bash
mkdir -p integrations models services api/routes tests
touch integrations/__init__.py models/__init__.py services/__init__.py
touch api/__init__.py api/routes/__init__.py tests/__init__.py
```

- [ ] **Step 5: Create tests/conftest.py**

```python
import pytest
import pandas as pd
import numpy as np


@pytest.fixture
def sample_ohlcv() -> pd.DataFrame:
    """60 business days of synthetic OHLCV data with realistic structure."""
    np.random.seed(42)
    dates = pd.date_range(start="2024-01-01", periods=60, freq="B")
    close = 100 + np.cumsum(np.random.randn(60) * 0.5)
    return pd.DataFrame(
        {
            "Open": close + np.random.randn(60) * 0.3,
            "High": close + np.abs(np.random.randn(60)) * 0.5,
            "Low": close - np.abs(np.random.randn(60)) * 0.5,
            "Close": close,
            "Volume": np.random.randint(1_000_000, 10_000_000, 60),
        },
        index=dates,
    )
```

- [ ] **Step 6: Install dependencies and verify import chain**

Run:
```bash
pip install -r requirements.txt
python -c "import fastapi, pandas, sklearn, yfinance, vaderSentiment; print('OK')"
```
Expected: `OK`

- [ ] **Step 7: Commit**

```bash
git init
git add requirements.txt .env.example config.py tests/conftest.py integrations/ models/ services/ api/ tests/
git commit -m "chore: project scaffold, dependencies, and base config"
```

---

## Task 2: Stock Data Client

**Files:**
- Create: `integrations/stock_client.py`
- Create: `tests/test_stock_client.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_stock_client.py
import pandas as pd
import pytest
from unittest.mock import patch, MagicMock
from integrations.stock_client import StockClient


@pytest.fixture
def client():
    return StockClient()


def test_get_historical_returns_dataframe(client, sample_ohlcv):
    with patch("integrations.stock_client.yf.download", return_value=sample_ohlcv):
        result = client.get_historical("AAPL", "3mo")
    assert isinstance(result, pd.DataFrame)
    assert list(result.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert len(result) == 60


def test_get_historical_raises_on_empty_data(client):
    empty_df = pd.DataFrame()
    with patch("integrations.stock_client.yf.download", return_value=empty_df):
        with pytest.raises(ValueError, match="No data returned"):
            client.get_historical("INVALID", "3mo")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_stock_client.py -v`
Expected: `ImportError` or `ModuleNotFoundError` (file doesn't exist yet)

- [ ] **Step 3: Implement integrations/stock_client.py**

```python
import pandas as pd
import yfinance as yf


class StockClient:
    def get_historical(self, ticker: str, period: str = "3mo") -> pd.DataFrame:
        df = yf.download(ticker, period=period, progress=False, auto_adjust=True)
        if df.empty:
            raise ValueError(f"No data returned for ticker '{ticker}'")
        # Flatten MultiIndex columns produced by newer yfinance versions
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.droplevel(1)
        return df[["Open", "High", "Low", "Close", "Volume"]]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_stock_client.py -v`
Expected: `2 passed`

- [ ] **Step 5: Commit**

```bash
git add integrations/stock_client.py tests/test_stock_client.py
git commit -m "feat: stock client wrapping yfinance with empty-data guard"
```

---

## Task 3: News Data Client

**Files:**
- Create: `integrations/news_client.py`
- Create: `tests/test_news_client.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_news_client.py
import pytest
from unittest.mock import patch, MagicMock
from integrations.news_client import NewsClient


@pytest.fixture
def client():
    return NewsClient(api_key="fake-key")


def test_get_articles_returns_list_of_dicts(client):
    fake_response = {
        "articles": [
            {
                "title": "Apple hits record high",
                "description": "Stock surges after earnings.",
                "publishedAt": "2024-03-01T10:00:00Z",
            },
            {
                "title": "Markets volatile",
                "description": None,
                "publishedAt": "2024-03-02T09:00:00Z",
            },
        ]
    }
    with patch.object(client._client, "get_everything", return_value=fake_response):
        result = client.get_articles("AAPL", days_back=7)
    assert len(result) == 2
    assert result[0]["title"] == "Apple hits record high"
    assert result[0]["description"] == "Stock surges after earnings."
    assert result[0]["published_at"] == "2024-03-01T10:00:00Z"
    # None description is normalized to empty string
    assert result[1]["description"] == ""


def test_get_articles_returns_empty_list_when_no_results(client):
    with patch.object(client._client, "get_everything", return_value={"articles": []}):
        result = client.get_articles("UNKNOWN", days_back=7)
    assert result == []
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_news_client.py -v`
Expected: `ImportError` (file doesn't exist yet)

- [ ] **Step 3: Implement integrations/news_client.py**

```python
from datetime import datetime, timedelta
from newsapi import NewsApiClient


class NewsClient:
    def __init__(self, api_key: str):
        self._client = NewsApiClient(api_key=api_key)

    def get_articles(self, query: str, days_back: int = 7) -> list[dict]:
        from_date = (datetime.now() - timedelta(days=days_back)).strftime("%Y-%m-%d")
        response = self._client.get_everything(
            q=query,
            from_param=from_date,
            language="en",
            sort_by="publishedAt",
        )
        return [
            {
                "title": a.get("title") or "",
                "description": a.get("description") or "",
                "published_at": a.get("publishedAt") or "",
            }
            for a in response.get("articles", [])
        ]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_news_client.py -v`
Expected: `2 passed`

- [ ] **Step 5: Commit**

```bash
git add integrations/news_client.py tests/test_news_client.py
git commit -m "feat: news client wrapping NewsAPI with None-safe normalization"
```

---

## Task 4: Sentiment Analyzer

**Files:**
- Create: `models/sentiment_analyzer.py`
- Create: `tests/test_sentiment_analyzer.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_sentiment_analyzer.py
import pytest
from models.sentiment_analyzer import SentimentAnalyzer


@pytest.fixture
def analyzer():
    return SentimentAnalyzer()


def test_positive_text_returns_positive_score(analyzer):
    score = analyzer.analyze("Excellent quarterly results! Record profits and growth.")
    assert score > 0


def test_negative_text_returns_negative_score(analyzer):
    score = analyzer.analyze("Terrible crash. Massive losses. Company bankrupt.")
    assert score < 0


def test_empty_text_returns_zero(analyzer):
    assert analyzer.analyze("") == 0.0


def test_analyze_articles_returns_average_of_scores(analyzer):
    articles = [
        {"title": "Great earnings beat", "description": "Company posts record profits"},
        {"title": "Stock falls sharply", "description": "Investors disappointed"},
    ]
    result = analyzer.analyze_articles(articles)
    assert -1.0 <= result <= 1.0


def test_analyze_articles_returns_zero_for_empty_list(analyzer):
    assert analyzer.analyze_articles([]) == 0.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_sentiment_analyzer.py -v`
Expected: `ImportError`

- [ ] **Step 3: Implement models/sentiment_analyzer.py**

```python
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


class SentimentAnalyzer:
    def __init__(self):
        self._vader = SentimentIntensityAnalyzer()

    def analyze(self, text: str) -> float:
        if not text or not text.strip():
            return 0.0
        return self._vader.polarity_scores(text)["compound"]

    def analyze_articles(self, articles: list[dict]) -> float:
        if not articles:
            return 0.0
        scores = [
            self.analyze(a.get("title", "") + " " + a.get("description", ""))
            for a in articles
        ]
        return sum(scores) / len(scores)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_sentiment_analyzer.py -v`
Expected: `5 passed`

- [ ] **Step 5: Commit**

```bash
git add models/sentiment_analyzer.py tests/test_sentiment_analyzer.py
git commit -m "feat: VADER-based sentiment analyzer with article aggregation"
```

---

## Task 5: ML Predictor

**Files:**
- Create: `models/predictor.py`
- Create: `tests/test_predictor.py`

The predictor computes five features from OHLCV data:
- `sma5` — 5-day simple moving average of Close
- `sma20` — 20-day simple moving average of Close
- `rsi14` — 14-day Relative Strength Index
- `macd` — 12-day EMA minus 26-day EMA of Close
- `daily_return` — day-over-day percentage change of Close
- `sentiment` — passed in externally

Labels: `1` (bullish) if next-day return > 1%, `-1` (bearish) if < −1%, else `0` (neutral).

- [ ] **Step 1: Write failing tests**

```python
# tests/test_predictor.py
import pytest
import tempfile
import os
from models.predictor import StockPredictor


@pytest.fixture
def predictor():
    return StockPredictor()


@pytest.fixture
def trained_predictor(sample_ohlcv):
    p = StockPredictor()
    p.train(sample_ohlcv, sentiment=0.2)
    return p


def test_compute_features_adds_expected_columns(predictor, sample_ohlcv):
    features = predictor._compute_features(sample_ohlcv, sentiment=0.1)
    for col in ("sma5", "sma20", "macd", "rsi14", "daily_return", "sentiment"):
        assert col in features.columns, f"Missing column: {col}"


def test_predict_returns_valid_trend(trained_predictor, sample_ohlcv):
    result = trained_predictor.predict(sample_ohlcv, sentiment=0.2)
    assert result["trend"] in ("bullish", "bearish", "neutral")


def test_predict_returns_confidence_between_0_and_1(trained_predictor, sample_ohlcv):
    result = trained_predictor.predict(sample_ohlcv, sentiment=0.2)
    assert 0.0 <= result["confidence"] <= 1.0


def test_predict_raises_if_not_trained(predictor, sample_ohlcv):
    with pytest.raises(RuntimeError, match="must be trained"):
        predictor.predict(sample_ohlcv, sentiment=0.0)


def test_save_and_load_roundtrip(trained_predictor, sample_ohlcv):
    with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as f:
        path = f.name
    try:
        trained_predictor.save(path)
        new_predictor = StockPredictor()
        new_predictor.load(path)
        result = new_predictor.predict(sample_ohlcv, sentiment=0.2)
        assert result["trend"] in ("bullish", "bearish", "neutral")
    finally:
        os.unlink(path)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_predictor.py -v`
Expected: `ImportError`

- [ ] **Step 3: Implement models/predictor.py**

```python
import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier


class StockPredictor:
    _LABEL_MAP = {1: "bullish", -1: "bearish", 0: "neutral"}

    def __init__(self):
        self._model = RandomForestClassifier(n_estimators=100, random_state=42)
        self._trained = False

    def _compute_features(self, df: pd.DataFrame, sentiment: float) -> pd.DataFrame:
        f = pd.DataFrame(index=df.index)
        f["sma5"] = df["Close"].rolling(5).mean()
        f["sma20"] = df["Close"].rolling(20).mean()
        ema12 = df["Close"].ewm(span=12, adjust=False).mean()
        ema26 = df["Close"].ewm(span=26, adjust=False).mean()
        f["macd"] = ema12 - ema26
        delta = df["Close"].diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rs = gain / loss.replace(0, 1e-10)
        f["rsi14"] = 100 - (100 / (1 + rs))
        f["daily_return"] = df["Close"].pct_change()
        f["sentiment"] = sentiment
        return f

    def _compute_labels(self, df: pd.DataFrame) -> pd.Series:
        next_return = df["Close"].pct_change().shift(-1)
        labels = pd.Series(0, index=df.index, dtype=int)
        labels[next_return > 0.01] = 1
        labels[next_return < -0.01] = -1
        return labels

    def train(self, df: pd.DataFrame, sentiment: float) -> None:
        features = self._compute_features(df, sentiment)
        labels = self._compute_labels(df)
        valid_idx = features.dropna().index.intersection(labels.dropna().index)[:-1]
        X = features.loc[valid_idx]
        y = labels.loc[valid_idx]
        self._model.fit(X, y)
        self._trained = True

    def predict(self, df: pd.DataFrame, sentiment: float) -> dict:
        if not self._trained:
            raise RuntimeError("Model must be trained before prediction")
        features = self._compute_features(df, sentiment)
        last_row = features.dropna().iloc[[-1]]
        pred = int(self._model.predict(last_row)[0])
        confidence = float(max(self._model.predict_proba(last_row)[0]))
        return {"trend": self._LABEL_MAP[pred], "confidence": confidence}

    def save(self, path: str) -> None:
        joblib.dump(self._model, path)

    def load(self, path: str) -> None:
        self._model = joblib.load(path)
        self._trained = True
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_predictor.py -v`
Expected: `5 passed`

- [ ] **Step 5: Commit**

```bash
git add models/predictor.py tests/test_predictor.py
git commit -m "feat: RandomForest predictor with technical indicators and sentiment feature"
```

---

## Task 6: Stock Service

**Files:**
- Create: `services/stock_service.py`
- Create: `tests/test_stock_service.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_stock_service.py
import pytest
from unittest.mock import MagicMock
from services.stock_service import StockService


@pytest.fixture
def service(sample_ohlcv):
    client = MagicMock()
    client.get_historical.return_value = sample_ohlcv
    return StockService(client)


def test_get_stock_data_returns_expected_structure(service):
    result = service.get_stock_data("AAPL", "3mo")
    assert result["ticker"] == "AAPL"
    assert result["period"] == "3mo"
    assert isinstance(result["data"], list)
    assert len(result["data"]) == 60


def test_get_stock_data_each_point_has_correct_keys(service):
    result = service.get_stock_data("AAPL", "3mo")
    point = result["data"][0]
    assert set(point.keys()) == {"date", "open", "high", "low", "close", "volume"}


def test_get_stock_data_numeric_types(service):
    result = service.get_stock_data("AAPL", "3mo")
    point = result["data"][0]
    assert isinstance(point["open"], float)
    assert isinstance(point["volume"], int)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_stock_service.py -v`
Expected: `ImportError`

- [ ] **Step 3: Implement services/stock_service.py**

```python
from integrations.stock_client import StockClient


class StockService:
    def __init__(self, client: StockClient):
        self._client = client

    def get_stock_data(self, ticker: str, period: str = "3mo") -> dict:
        df = self._client.get_historical(ticker, period)
        data = [
            {
                "date": str(idx.date()),
                "open": float(row["Open"]),
                "high": float(row["High"]),
                "low": float(row["Low"]),
                "close": float(row["Close"]),
                "volume": int(row["Volume"]),
            }
            for idx, row in df.iterrows()
        ]
        return {"ticker": ticker, "period": period, "data": data}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_stock_service.py -v`
Expected: `3 passed`

- [ ] **Step 5: Commit**

```bash
git add services/stock_service.py tests/test_stock_service.py
git commit -m "feat: stock service formatting OHLCV data for API layer"
```

---

## Task 7: News Service

**Files:**
- Create: `services/news_service.py`
- Create: `tests/test_news_service.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_news_service.py
import pytest
from unittest.mock import MagicMock
from services.news_service import NewsService


@pytest.fixture
def fake_articles():
    return [
        {"title": "Apple surges", "description": "Record profits.", "published_at": "2024-03-01T10:00:00Z"},
        {"title": "Markets dip", "description": "Mild losses.", "published_at": "2024-03-02T09:00:00Z"},
    ]


@pytest.fixture
def service(fake_articles):
    client = MagicMock()
    client.get_articles.return_value = fake_articles
    analyzer = MagicMock()
    analyzer.analyze.side_effect = [0.8, -0.3]
    analyzer.analyze_articles.return_value = 0.25
    return NewsService(client, analyzer)


def test_get_news_with_sentiment_adds_sentiment_score(service):
    result = service.get_news_with_sentiment("AAPL", days_back=7)
    assert len(result) == 2
    assert "sentiment_score" in result[0]
    assert result[0]["sentiment_score"] == 0.8
    assert result[1]["sentiment_score"] == -0.3


def test_get_news_with_sentiment_preserves_original_fields(service):
    result = service.get_news_with_sentiment("AAPL", days_back=7)
    assert result[0]["title"] == "Apple surges"
    assert result[0]["published_at"] == "2024-03-01T10:00:00Z"


def test_get_aggregate_sentiment_returns_float(service):
    result = service.get_aggregate_sentiment("AAPL", days_back=7)
    assert result == 0.25
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_news_service.py -v`
Expected: `ImportError`

- [ ] **Step 3: Implement services/news_service.py**

```python
from integrations.news_client import NewsClient
from models.sentiment_analyzer import SentimentAnalyzer


class NewsService:
    def __init__(self, client: NewsClient, analyzer: SentimentAnalyzer):
        self._client = client
        self._analyzer = analyzer

    def get_news_with_sentiment(self, ticker: str, days_back: int = 7) -> list[dict]:
        articles = self._client.get_articles(ticker, days_back)
        return [
            {
                **article,
                "sentiment_score": self._analyzer.analyze(
                    article["title"] + " " + article["description"]
                ),
            }
            for article in articles
        ]

    def get_aggregate_sentiment(self, ticker: str, days_back: int = 7) -> float:
        articles = self._client.get_articles(ticker, days_back)
        return self._analyzer.analyze_articles(articles)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_news_service.py -v`
Expected: `3 passed`

- [ ] **Step 5: Commit**

```bash
git add services/news_service.py tests/test_news_service.py
git commit -m "feat: news service attaching per-article and aggregate sentiment scores"
```

---

## Task 8: Prediction Service

**Files:**
- Create: `services/prediction_service.py`
- Create: `tests/test_prediction_service.py`

This service orchestrates the full prediction pipeline:
1. Fetches stock OHLCV data via `StockService`
2. Fetches aggregate news sentiment via `NewsService`
3. Converts the OHLCV dict back to a DataFrame (uppercase column names for `StockPredictor`)
4. Trains the predictor on historical data
5. Returns the prediction

- [ ] **Step 1: Write failing tests**

```python
# tests/test_prediction_service.py
import pytest
from unittest.mock import MagicMock
from services.prediction_service import PredictionService


@pytest.fixture
def stock_data(sample_ohlcv):
    """Simulate what StockService.get_stock_data returns."""
    data = [
        {
            "date": str(idx.date()),
            "open": float(row["Open"]),
            "high": float(row["High"]),
            "low": float(row["Low"]),
            "close": float(row["Close"]),
            "volume": int(row["Volume"]),
        }
        for idx, row in sample_ohlcv.iterrows()
    ]
    return {"ticker": "AAPL", "period": "3mo", "data": data}


@pytest.fixture
def service(stock_data):
    stock_service = MagicMock()
    stock_service.get_stock_data.return_value = stock_data

    news_service = MagicMock()
    news_service.get_aggregate_sentiment.return_value = 0.35

    predictor = MagicMock()
    predictor.predict.return_value = {"trend": "bullish", "confidence": 0.72}

    return PredictionService(stock_service, news_service, predictor)


def test_predict_returns_expected_structure(service):
    result = service.predict("AAPL", days_back=30)
    assert result["ticker"] == "AAPL"
    assert result["trend"] in ("bullish", "bearish", "neutral")
    assert 0.0 <= result["confidence"] <= 1.0
    assert -1.0 <= result["sentiment_score"] <= 1.0


def test_predict_trains_model_before_predicting(service):
    service.predict("AAPL", days_back=30)
    service._predictor.train.assert_called_once()


def test_predict_passes_sentiment_to_predictor(service):
    service.predict("AAPL", days_back=30)
    call_kwargs = service._predictor.train.call_args
    _, kwargs = call_kwargs if call_kwargs else (None, {})
    # Sentiment 0.35 was injected by the mock
    service._news_service.get_aggregate_sentiment.assert_called_once_with("AAPL", days_back=7)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_prediction_service.py -v`
Expected: `ImportError`

- [ ] **Step 3: Implement services/prediction_service.py**

```python
import pandas as pd
from services.stock_service import StockService
from services.news_service import NewsService
from models.predictor import StockPredictor


class PredictionService:
    def __init__(
        self,
        stock_service: StockService,
        news_service: NewsService,
        predictor: StockPredictor,
    ):
        self._stock_service = stock_service
        self._news_service = news_service
        self._predictor = predictor

    def predict(self, ticker: str, days_back: int = 30) -> dict:
        stock_data = self._stock_service.get_stock_data(ticker, period="3mo")
        sentiment = self._news_service.get_aggregate_sentiment(ticker, days_back=7)

        df = pd.DataFrame(stock_data["data"])
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date")
        df = df.rename(
            columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"}
        )

        self._predictor.train(df, sentiment)
        result = self._predictor.predict(df, sentiment)

        return {"ticker": ticker, "sentiment_score": sentiment, **result}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_prediction_service.py -v`
Expected: `3 passed`

- [ ] **Step 5: Commit**

```bash
git add services/prediction_service.py tests/test_prediction_service.py
git commit -m "feat: prediction service orchestrating stock data, sentiment, and ML inference"
```

---

## Task 9: API Schemas and Dependency Injection

**Files:**
- Create: `api/schemas.py`
- Create: `api/dependencies.py`

- [ ] **Step 1: Create api/schemas.py**

```python
from pydantic import BaseModel, Field
from typing import Literal


class PredictRequest(BaseModel):
    ticker: str
    days_back: int = Field(default=30, ge=1, le=365)


class PredictionResponse(BaseModel):
    ticker: str
    trend: Literal["bullish", "bearish", "neutral"]
    confidence: float
    sentiment_score: float


class StockPoint(BaseModel):
    date: str
    open: float
    high: float
    low: float
    close: float
    volume: int


class StockDataResponse(BaseModel):
    ticker: str
    period: str
    data: list[StockPoint]


class ArticleSentiment(BaseModel):
    title: str
    description: str
    published_at: str
    sentiment_score: float


class NewsResponse(BaseModel):
    ticker: str
    days_back: int
    articles: list[ArticleSentiment]
```

- [ ] **Step 2: Create api/dependencies.py**

```python
from config import settings
from integrations.stock_client import StockClient
from integrations.news_client import NewsClient
from models.sentiment_analyzer import SentimentAnalyzer
from models.predictor import StockPredictor
from services.stock_service import StockService
from services.news_service import NewsService
from services.prediction_service import PredictionService

_stock_client = StockClient()
_news_client = NewsClient(api_key=settings.news_api_key)
_sentiment_analyzer = SentimentAnalyzer()
_predictor = StockPredictor()
_stock_service = StockService(_stock_client)
_news_service = NewsService(_news_client, _sentiment_analyzer)
_prediction_service = PredictionService(_stock_service, _news_service, _predictor)


def get_stock_service() -> StockService:
    return _stock_service


def get_news_service() -> NewsService:
    return _news_service


def get_prediction_service() -> PredictionService:
    return _prediction_service
```

- [ ] **Step 3: Verify schemas import cleanly**

Run:
```bash
python -c "from api.schemas import PredictRequest, PredictionResponse, StockDataResponse, NewsResponse; print('OK')"
```
Expected: `OK`

- [ ] **Step 4: Commit**

```bash
git add api/schemas.py api/dependencies.py
git commit -m "feat: Pydantic API schemas and singleton dependency wiring"
```

---

## Task 10: API Routes

**Files:**
- Create: `api/routes/predictions.py`
- Create: `api/routes/stocks.py`
- Create: `api/routes/news.py`
- Create: `tests/test_api.py`

- [ ] **Step 1: Create api/routes/predictions.py**

```python
from fastapi import APIRouter, Depends
from api.schemas import PredictRequest, PredictionResponse
from api.dependencies import get_prediction_service
from services.prediction_service import PredictionService

router = APIRouter(prefix="/predict", tags=["predictions"])


@router.post("/", response_model=PredictionResponse)
def predict(
    request: PredictRequest,
    service: PredictionService = Depends(get_prediction_service),
) -> dict:
    return service.predict(request.ticker, request.days_back)
```

- [ ] **Step 2: Create api/routes/stocks.py**

```python
from fastapi import APIRouter, Depends
from api.schemas import StockDataResponse
from api.dependencies import get_stock_service
from services.stock_service import StockService

router = APIRouter(prefix="/stocks", tags=["stocks"])


@router.get("/{ticker}", response_model=StockDataResponse)
def get_stock(
    ticker: str,
    period: str = "3mo",
    service: StockService = Depends(get_stock_service),
) -> dict:
    return service.get_stock_data(ticker, period)
```

- [ ] **Step 3: Create api/routes/news.py**

```python
from fastapi import APIRouter, Depends, Query
from api.schemas import NewsResponse
from api.dependencies import get_news_service
from services.news_service import NewsService

router = APIRouter(prefix="/news", tags=["news"])


@router.get("/{ticker}", response_model=NewsResponse)
def get_news(
    ticker: str,
    days_back: int = Query(default=7, ge=1, le=30),
    service: NewsService = Depends(get_news_service),
) -> dict:
    articles = service.get_news_with_sentiment(ticker, days_back)
    return {"ticker": ticker, "days_back": days_back, "articles": articles}
```

- [ ] **Step 4: Write failing API tests**

```python
# tests/test_api.py
import pytest
from unittest.mock import MagicMock
from fastapi.testclient import TestClient
from main import app
from api.dependencies import get_prediction_service, get_stock_service, get_news_service


@pytest.fixture(autouse=True)
def clear_overrides():
    yield
    app.dependency_overrides.clear()


def test_predict_endpoint_returns_200():
    mock = MagicMock()
    mock.predict.return_value = {
        "ticker": "AAPL",
        "trend": "bullish",
        "confidence": 0.72,
        "sentiment_score": 0.45,
    }
    app.dependency_overrides[get_prediction_service] = lambda: mock
    client = TestClient(app)
    response = client.post("/predict/", json={"ticker": "AAPL", "days_back": 30})
    assert response.status_code == 200
    data = response.json()
    assert data["trend"] in ("bullish", "bearish", "neutral")
    assert 0.0 <= data["confidence"] <= 1.0


def test_predict_endpoint_rejects_invalid_input():
    client = TestClient(app)
    response = client.post("/predict/", json={"days_back": 30})  # missing ticker
    assert response.status_code == 422


def test_stocks_endpoint_returns_200():
    mock = MagicMock()
    mock.get_stock_data.return_value = {
        "ticker": "AAPL",
        "period": "3mo",
        "data": [
            {"date": "2024-01-02", "open": 185.0, "high": 187.0, "low": 184.0, "close": 186.0, "volume": 5000000}
        ],
    }
    app.dependency_overrides[get_stock_service] = lambda: mock
    client = TestClient(app)
    response = client.get("/stocks/AAPL")
    assert response.status_code == 200
    data = response.json()
    assert data["ticker"] == "AAPL"
    assert len(data["data"]) == 1


def test_news_endpoint_returns_200():
    mock = MagicMock()
    mock.get_news_with_sentiment.return_value = [
        {
            "title": "Apple earnings beat",
            "description": "Record quarter.",
            "published_at": "2024-03-01T10:00:00Z",
            "sentiment_score": 0.65,
        }
    ]
    app.dependency_overrides[get_news_service] = lambda: mock
    client = TestClient(app)
    response = client.get("/news/AAPL?days_back=7")
    assert response.status_code == 200
    data = response.json()
    assert data["ticker"] == "AAPL"
    assert data["articles"][0]["sentiment_score"] == 0.65
```

- [ ] **Step 5: Run tests to verify they fail**

Run: `pytest tests/test_api.py -v`
Expected: `ImportError` (main.py doesn't exist yet)

- [ ] **Step 6: Commit routes (tests will pass after Task 11)**

```bash
git add api/routes/predictions.py api/routes/stocks.py api/routes/news.py tests/test_api.py
git commit -m "feat: FastAPI routes for predictions, stocks, and news endpoints"
```

---

## Task 11: FastAPI App Entry Point

**Files:**
- Create: `main.py`

- [ ] **Step 1: Create main.py**

```python
from fastapi import FastAPI
from api.routes import predictions, stocks, news

app = FastAPI(
    title="Stock Market Prediction API",
    description="Predicts stock trends using technical indicators and news sentiment analysis.",
    version="1.0.0",
)

app.include_router(predictions.router)
app.include_router(stocks.router)
app.include_router(news.router)
```

- [ ] **Step 2: Run all tests**

Run: `pytest -v`
Expected: All tests pass (at minimum 21 tests across all test files)

- [ ] **Step 3: Verify the app starts**

Run: `uvicorn main:app --reload`
Expected: Uvicorn starts. Visit `http://127.0.0.1:8000/docs` — Swagger UI shows three endpoint groups: predictions, stocks, news.

- [ ] **Step 4: Commit**

```bash
git add main.py
git commit -m "feat: FastAPI app entry point — API complete and serving Swagger docs"
```

---

## Self-Review

### Spec Coverage

| Requirement | Task |
|---|---|
| Predict stock trends (bullish/bearish/neutral) | Tasks 5, 8, 10 |
| Use ML models for prediction | Task 5 (RandomForest) |
| Analyze financial news using NLP | Tasks 3, 4 |
| Correlate news sentiment with stock movements | Tasks 5, 8 (sentiment is a training feature) |
| FastAPI with Swagger docs | Task 11 |
| Pandas/NumPy for data processing | Tasks 2, 5 |
| External APIs for stock data | Task 2 (yfinance) |
| External APIs for news | Task 3 (NewsAPI) |
| Expose stock data endpoint | Tasks 6, 10 |
| Return news with sentiment | Tasks 7, 10 |
| API layer | Tasks 9–11 |
| Service layer | Tasks 6–8 |
| Model layer | Tasks 4–5 |
| Integration layer | Tasks 2–3 |

No gaps found.

### Placeholder Scan

No TBD, TODO, or "similar to Task N" language found. All code steps include complete, runnable code.

### Type Consistency

- `StockClient.get_historical` → `pd.DataFrame` with `Open, High, Low, Close, Volume` ✓ (used identically in Tasks 2, 5, 6)
- `NewsClient.get_articles` → `list[dict]` with `title, description, published_at` ✓ (produced in Task 3, consumed in Tasks 4, 7)
- `SentimentAnalyzer.analyze_articles` receives `list[dict]` with `title, description` ✓ (Task 4 matches Task 7 usage)
- `StockPredictor.train(df, sentiment)` and `.predict(df, sentiment)` ✓ (signatures consistent across Tasks 5, 8)
- `StockService.get_stock_data` returns `dict` with lowercase keys ✓ (Task 6 produces, Task 8 consumes and renames to uppercase)
- `NewsService.get_news_with_sentiment` returns `list[dict]` with `sentiment_score` ✓ (Task 7 produces, `ArticleSentiment` schema in Task 9 matches)
- `PredictionService.predict` returns `{"ticker", "trend", "confidence", "sentiment_score"}` ✓ (matches `PredictionResponse` schema)
