from integrations.news_client import NewsClient
from models.sentiment_analyzer import SentimentAnalyzer


class NewsService:
    def __init__(self, client: NewsClient, analyzer: SentimentAnalyzer):
        self._client = client
        self._analyzer = analyzer

    def get_news_with_sentiment(self, ticker: str, days_back: int = 7) -> list[dict]:
        articles = self._client.get_articles(ticker, days_back)
        return [
            {
                **article,
                "sentiment_score": self._analyzer.analyze(
                    article["title"] + " " + article["description"]
                ),
            }
            for article in articles
        ]

    def get_aggregate_sentiment(self, ticker: str, days_back: int = 7) -> float:
        articles = self._client.get_articles(ticker, days_back)
        return self._analyzer.analyze_articles(articles)
