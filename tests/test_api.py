# tests/test_api.py
import pytest
from unittest.mock import MagicMock
from fastapi import FastAPI
from fastapi.testclient import TestClient
from api.routes import predictions, stocks, news
from api.dependencies import get_prediction_service, get_stock_service, get_news_service


@pytest.fixture
def app():
    from fastapi import Request
    from fastapi.responses import JSONResponse
    application = FastAPI()
    application.include_router(predictions.router)
    application.include_router(stocks.router)
    application.include_router(news.router)

    @application.exception_handler(ValueError)
    async def value_error_handler(request: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    return application


@pytest.fixture(autouse=True)
def clear_overrides(app):
    yield
    app.dependency_overrides.clear()


def test_predict_endpoint_returns_200(app):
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


def test_predict_endpoint_rejects_invalid_input(app):
    client = TestClient(app)
    response = client.post("/predict/", json={"days_back": 30})  # missing ticker
    assert response.status_code == 422


def test_stocks_endpoint_returns_200(app):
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


def test_news_endpoint_returns_200(app):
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
    assert len(data["articles"]) == 1
    assert data["articles"][0]["sentiment_score"] == 0.65


def test_predict_endpoint_validates_days_back_bounds(app):
    client = TestClient(app)
    # days_back=0 violates ge=1
    response = client.post("/predict/", json={"ticker": "AAPL", "days_back": 0})
    assert response.status_code == 422
    # days_back=366 violates le=365
    response = client.post("/predict/", json={"ticker": "AAPL", "days_back": 366})
    assert response.status_code == 422


def test_news_endpoint_validates_days_back_bounds(app):
    client = TestClient(app)
    # days_back=0 violates ge=1
    response = client.get("/news/AAPL?days_back=0")
    assert response.status_code == 422
    # days_back=31 violates le=30
    response = client.get("/news/AAPL?days_back=31")
    assert response.status_code == 422


def test_predict_endpoint_rejects_invalid_ticker(app):
    client = TestClient(app)
    response = client.post("/predict/", json={"ticker": "aapl lower"})  # lowercase with space
    assert response.status_code == 422


def test_stocks_endpoint_rejects_invalid_ticker(app):
    client = TestClient(app)
    response = client.get("/stocks/invalid ticker!")
    assert response.status_code in (404, 422)


def test_predict_endpoint_returns_404_on_value_error(app):
    mock = MagicMock()
    mock.predict.side_effect = ValueError("No stock data available for ticker 'ZZZZZ'")
    app.dependency_overrides[get_prediction_service] = lambda: mock
    client = TestClient(app)
    response = client.post("/predict/", json={"ticker": "ZZZZZ", "days_back": 30})
    assert response.status_code == 404
    assert "ZZZZZ" in response.json()["detail"]
