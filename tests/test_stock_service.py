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


def test_get_stock_data_date_format(service):
    import re
    result = service.get_stock_data("AAPL", "3mo")
    for point in result["data"]:
        assert re.match(r"^\d{4}-\d{2}-\d{2}$", point["date"]), f"Bad date format: {point['date']}"
