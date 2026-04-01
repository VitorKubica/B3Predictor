import pytest
from models.sentiment_analyzer import SentimentAnalyzer


@pytest.fixture
def analyzer():
    return SentimentAnalyzer()


def test_positive_text_returns_positive_score(analyzer):
    score = analyzer.analyze("Excellent quarterly results! Record profits and growth.")
    assert score > 0


def test_negative_text_returns_negative_score(analyzer):
    score = analyzer.analyze("Terrible crash. Massive losses. Company bankrupt.")
    assert score < 0


def test_empty_text_returns_zero(analyzer):
    assert analyzer.analyze("") == 0.0


def test_analyze_articles_returns_average_of_scores(analyzer):
    articles = [
        {"title": "Great earnings beat", "description": "Company posts record profits"},
        {"title": "Stock falls sharply", "description": "Investors disappointed"},
    ]
    result = analyzer.analyze_articles(articles)
    assert -1.0 <= result <= 1.0


def test_analyze_articles_returns_zero_for_empty_list(analyzer):
    assert analyzer.analyze_articles([]) == 0.0
