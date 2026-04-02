import pytest
from unittest.mock import patch, MagicMock
from integrations.ticker_client import TickerClient


@pytest.fixture(autouse=True)
def reset_cache():
    """Reset class-level cache between tests."""
    TickerClient._last_known = []
    yield
    TickerClient._last_known = []


def _mock_response(tickers: list[str]):
    response = MagicMock()
    response.json.return_value = {
        "stocks": [{"stock": t} for t in tickers]
    }
    response.raise_for_status.return_value = None
    return response


def test_fetch_returns_tickers_with_sa_suffix():
    mock_resp = _mock_response(["PETR4", "VALE3", "ITUB4"])
    with patch("integrations.ticker_client.httpx.get", return_value=mock_resp):
        result = TickerClient().fetch_ibovespa_tickers()
    assert result == ["PETR4.SA", "VALE3.SA", "ITUB4.SA"]


def test_fetch_does_not_duplicate_sa_suffix():
    mock_resp = _mock_response(["PETR4.SA", "VALE3"])
    with patch("integrations.ticker_client.httpx.get", return_value=mock_resp):
        result = TickerClient().fetch_ibovespa_tickers()
    assert result == ["PETR4.SA", "VALE3.SA"]


def test_fetch_updates_last_known_cache():
    mock_resp = _mock_response(["PETR4", "VALE3"])
    with patch("integrations.ticker_client.httpx.get", return_value=mock_resp):
        TickerClient().fetch_ibovespa_tickers()
    assert TickerClient._last_known == ["PETR4.SA", "VALE3.SA"]


def test_fetch_uses_cache_on_http_failure():
    TickerClient._last_known = ["PETR4.SA", "VALE3.SA"]
    with patch("integrations.ticker_client.httpx.get", side_effect=Exception("timeout")):
        result = TickerClient().fetch_ibovespa_tickers()
    assert result == ["PETR4.SA", "VALE3.SA"]


def test_fetch_raises_runtime_error_when_no_cache():
    with patch("integrations.ticker_client.httpx.get", side_effect=Exception("timeout")):
        with pytest.raises(RuntimeError, match="no cache available"):
            TickerClient().fetch_ibovespa_tickers()
