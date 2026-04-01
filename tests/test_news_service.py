import pytest
from unittest.mock import MagicMock
from services.news_service import NewsService


@pytest.fixture
def fake_articles():
    return [
        {"title": "Apple surges", "description": "Record profits.", "published_at": "2024-03-01T10:00:00Z"},
        {"title": "Markets dip", "description": "Mild losses.", "published_at": "2024-03-02T09:00:00Z"},
    ]


@pytest.fixture
def service(fake_articles):
    client = MagicMock()
    client.get_articles.return_value = fake_articles
    analyzer = MagicMock()
    analyzer.analyze.side_effect = [0.8, -0.3]
    analyzer.analyze_articles.return_value = 0.25
    return NewsService(client, analyzer)


def test_get_news_with_sentiment_adds_sentiment_score(service):
    result = service.get_news_with_sentiment("AAPL", days_back=7)
    assert len(result) == 2
    assert "sentiment_score" in result[0]
    assert result[0]["sentiment_score"] == 0.8
    assert result[1]["sentiment_score"] == -0.3


def test_get_news_with_sentiment_preserves_original_fields(service):
    result = service.get_news_with_sentiment("AAPL", days_back=7)
    assert result[0]["title"] == "Apple surges"
    assert result[0]["published_at"] == "2024-03-01T10:00:00Z"


def test_get_aggregate_sentiment_returns_float(service):
    result = service.get_aggregate_sentiment("AAPL", days_back=7)
    assert result == 0.25


def test_get_news_with_sentiment_handles_empty_articles():
    client = MagicMock()
    client.get_articles.return_value = []
    analyzer = MagicMock()
    service = NewsService(client, analyzer)
    result = service.get_news_with_sentiment("AAPL", days_back=7)
    assert result == []


def test_get_aggregate_sentiment_handles_empty_articles():
    client = MagicMock()
    client.get_articles.return_value = []
    analyzer = MagicMock()
    analyzer.analyze_articles.return_value = 0.0
    service = NewsService(client, analyzer)
    result = service.get_aggregate_sentiment("AAPL", days_back=7)
    assert result == 0.0
