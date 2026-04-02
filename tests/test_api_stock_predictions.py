from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from main import app


MOCK_RESPONSE = {
    "computed_at": "2026-04-01T18:30:00Z",
    "is_stale": False,
    "predictions": [
        {"ticker": "PETR4", "price": 32.15, "prediction": 1.2, "confidence": 87.5},
        {"ticker": "VALE3", "price": 68.90, "prediction": -0.8, "confidence": 82.1},
    ],
}


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def mock_bulk_service():
    service = MagicMock()
    service.get_predictions = AsyncMock(return_value=MOCK_RESPONSE)
    return service


def test_get_predictions_returns_200(client, mock_bulk_service):
    with patch("api.routes.stock_predictions.get_bulk_prediction_service", return_value=mock_bulk_service):
        response = client.get("/stocks/predictions")
    assert response.status_code == 200


def test_get_predictions_response_schema(client, mock_bulk_service):
    with patch("api.routes.stock_predictions.get_bulk_prediction_service", return_value=mock_bulk_service):
        response = client.get("/stocks/predictions")
    data = response.json()
    assert "computed_at" in data
    assert "is_stale" in data
    assert isinstance(data["predictions"], list)
    first = data["predictions"][0]
    assert set(first.keys()) == {"ticker", "price", "prediction", "confidence"}


def test_get_predictions_sorted_by_confidence(client, mock_bulk_service):
    with patch("api.routes.stock_predictions.get_bulk_prediction_service", return_value=mock_bulk_service):
        response = client.get("/stocks/predictions")
    predictions = response.json()["predictions"]
    confidences = [p["confidence"] for p in predictions]
    assert confidences == sorted(confidences, reverse=True)


def test_get_predictions_does_not_conflict_with_ticker_route(client):
    """Ensure /stocks/predictions is not matched by /stocks/{ticker}."""
    with patch("api.routes.stock_predictions.get_bulk_prediction_service") as mock_dep:
        service = MagicMock()
        service.get_predictions = AsyncMock(return_value=MOCK_RESPONSE)
        mock_dep.return_value = service
        response = client.get("/stocks/predictions")
    assert response.status_code == 200
    assert "predictions" in response.json()


def test_get_predictions_503_when_service_raises(client):
    service = MagicMock()
    service.get_predictions = AsyncMock(side_effect=ValueError("No predictions could be computed for any ticker"))
    with patch("api.routes.stock_predictions.get_bulk_prediction_service", return_value=service):
        response = client.get("/stocks/predictions")
    assert response.status_code == 503
