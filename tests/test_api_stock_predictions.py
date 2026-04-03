import pytest
from unittest.mock import AsyncMock, MagicMock
from fastapi.testclient import TestClient

from main import app
from api.dependencies import get_bulk_prediction_service


MOCK_RESPONSE = {
    "computed_at": "2026-04-01T18:30:00Z",
    "is_stale": False,
    "predictions": [
        {"ticker": "PETR4", "price": 32.15, "prediction": 1.2, "expected_return": 0.012, "confidence": 87.5},
        {"ticker": "VALE3", "price": 68.90, "prediction": -0.8, "expected_return": -0.008, "confidence": 82.1},
    ],
}


@pytest.fixture
def mock_bulk_service():
    service = MagicMock()
    service.get_predictions = AsyncMock(return_value=MOCK_RESPONSE)
    return service


@pytest.fixture
def client(mock_bulk_service):
    app.dependency_overrides[get_bulk_prediction_service] = lambda: mock_bulk_service
    yield TestClient(app)
    app.dependency_overrides.clear()


@pytest.fixture
def plain_client():
    return TestClient(app)


def test_get_predictions_returns_200(client):
    response = client.get("/stocks/predictions")
    assert response.status_code == 200


def test_get_predictions_response_schema(client):
    response = client.get("/stocks/predictions")
    data = response.json()
    assert "computed_at" in data
    assert "is_stale" in data
    assert isinstance(data["predictions"], list)
    first = data["predictions"][0]
    assert set(first.keys()) == {"ticker", "price", "prediction", "expected_return", "confidence"}


def test_get_predictions_sorted_by_confidence(client):
    response = client.get("/stocks/predictions")
    predictions = response.json()["predictions"]
    confidences = [p["confidence"] for p in predictions]
    assert confidences == sorted(confidences, reverse=True)


def test_get_predictions_does_not_conflict_with_ticker_route(client):
    """Ensure /stocks/predictions is not matched by /stocks/{ticker}.

    StockDataResponse has a 'period' field; StockPredictionsResponse does not.
    If the wrong route matched, we'd get a stock-data shape instead.
    """
    response = client.get("/stocks/predictions")
    assert response.status_code == 200
    data = response.json()
    assert "predictions" in data
    assert "period" not in data  # would be present if /stocks/{ticker} matched


def test_get_predictions_503_when_service_raises(plain_client):
    error_service = MagicMock()
    error_service.get_predictions = AsyncMock(
        side_effect=ValueError("No predictions could be computed for any ticker")
    )
    app.dependency_overrides[get_bulk_prediction_service] = lambda: error_service
    try:
        response = plain_client.get("/stocks/predictions")
        assert response.status_code == 503
    finally:
        app.dependency_overrides.clear()
