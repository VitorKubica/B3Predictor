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
    service._news_service.get_aggregate_sentiment.assert_called_once_with("AAPL", days_back=30)


def test_predict_raises_on_empty_stock_data():
    stock_service = MagicMock()
    stock_service.get_stock_data.return_value = {"ticker": "AAPL", "period": "3mo", "data": []}
    news_service = MagicMock()
    predictor = MagicMock()
    service = PredictionService(stock_service, news_service, predictor)
    with pytest.raises(ValueError, match="No stock data"):
        service.predict("AAPL")
