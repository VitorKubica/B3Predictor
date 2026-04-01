# tests/test_stock_client.py
import pandas as pd
import pytest
from unittest.mock import patch
from integrations.stock_client import StockClient


@pytest.fixture
def client():
    return StockClient()


def test_get_historical_returns_dataframe(client, sample_ohlcv):
    with patch("integrations.stock_client.yf.download", return_value=sample_ohlcv):
        result = client.get_historical("AAPL", "3mo")
    assert isinstance(result, pd.DataFrame)
    assert list(result.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert len(result) == len(sample_ohlcv)
    assert isinstance(result.index, pd.DatetimeIndex)


def test_get_historical_handles_multiindex_columns(client, sample_ohlcv):
    """Verifies the MultiIndex flattening path for modern yfinance (>=0.2.x)."""
    multi_df = sample_ohlcv.copy()
    multi_df.columns = pd.MultiIndex.from_tuples(
        [(col, "AAPL") for col in sample_ohlcv.columns]
    )
    with patch("integrations.stock_client.yf.download", return_value=multi_df):
        result = client.get_historical("AAPL", "3mo")
    assert list(result.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert isinstance(result.index, pd.DatetimeIndex)


def test_get_historical_raises_on_empty_data(client):
    empty_df = pd.DataFrame()
    with patch("integrations.stock_client.yf.download", return_value=empty_df):
        with pytest.raises(ValueError, match="No data returned"):
            client.get_historical("INVALID", "3mo")
