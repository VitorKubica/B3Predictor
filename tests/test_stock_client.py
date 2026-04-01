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
