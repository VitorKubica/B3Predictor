import pytest
import httpx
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
    with patch("integrations.ticker_client.httpx.get", side_effect=httpx.TimeoutException("timeout")):
        result = TickerClient().fetch_ibovespa_tickers()
    assert result == ["PETR4.SA", "VALE3.SA"]


def test_fetch_raises_runtime_error_when_no_cache():
    with patch("integrations.ticker_client.httpx.get", side_effect=httpx.TimeoutException("timeout")):
        with pytest.raises(RuntimeError, match="no cache available"):
            TickerClient().fetch_ibovespa_tickers()


def test_fetch_excludes_fractional_shares():
    """Tickers com sufixo F (fracionários) devem ser excluídos."""
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "stocks": [
            {"stock": "PETR4"},
            {"stock": "PETR4F"},
            {"stock": "BBAS3"},
            {"stock": "BBAS3F"},
        ]
    }
    mock_resp.raise_for_status.return_value = None
    with patch("integrations.ticker_client.httpx.get", return_value=mock_resp):
        result = TickerClient().fetch_ibovespa_tickers()
    assert "PETR4F.SA" not in result
    assert "BBAS3F.SA" not in result
    assert "PETR4.SA" in result
    assert "BBAS3.SA" in result


def test_fetch_excludes_non_ibovespa_when_field_present():
    """Quando o campo ibovespa está presente, excluir stocks com ibovespa=False."""
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "stocks": [
            {"stock": "PETR4", "ibovespa": True},
            {"stock": "VALE3", "ibovespa": True},
            {"stock": "XPTO3", "ibovespa": False},
        ]
    }
    mock_resp.raise_for_status.return_value = None
    with patch("integrations.ticker_client.httpx.get", return_value=mock_resp):
        result = TickerClient().fetch_ibovespa_tickers()
    assert "XPTO3.SA" not in result
    assert "PETR4.SA" in result
    assert "VALE3.SA" in result


def test_fetch_includes_all_when_ibovespa_field_absent():
    """Quando o campo ibovespa está ausente, incluir o ticker (comportamento legado)."""
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "stocks": [
            {"stock": "PETR4"},
            {"stock": "VALE3"},
        ]
    }
    mock_resp.raise_for_status.return_value = None
    with patch("integrations.ticker_client.httpx.get", return_value=mock_resp):
        result = TickerClient().fetch_ibovespa_tickers()
    assert len(result) == 2


def test_fetch_fractional_with_sa_suffix_excluded():
    """Fracionários com .SA já no ticker também devem ser excluídos."""
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "stocks": [
            {"stock": "PETR4.SA"},
            {"stock": "PETR4F.SA"},
        ]
    }
    mock_resp.raise_for_status.return_value = None
    with patch("integrations.ticker_client.httpx.get", return_value=mock_resp):
        result = TickerClient().fetch_ibovespa_tickers()
    assert result == ["PETR4.SA"]


def test_cache_fallback_returns_copy_not_reference():
    """Verify that cache fallback returns a copy, not a mutable reference to the internal cache."""
    TickerClient._last_known = ["PETR4.SA", "VALE3.SA"]
    with patch("integrations.ticker_client.httpx.get", side_effect=httpx.TimeoutException("timeout")):
        result = TickerClient().fetch_ibovespa_tickers()
    # Mutate the returned list
    result.append("MUTATED.SA")
    # Verify internal cache is unaffected
    assert TickerClient._last_known == ["PETR4.SA", "VALE3.SA"]
    assert "MUTATED.SA" not in TickerClient._last_known
