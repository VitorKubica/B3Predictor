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
