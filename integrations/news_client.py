from datetime import datetime, timedelta, timezone
from newsapi import NewsApiClient


class NewsClient:
    def __init__(self, api_key: str):
        self._client = NewsApiClient(api_key=api_key)

    def get_articles(self, query: str, days_back: int = 7) -> list[dict]:
        from_date = (datetime.now(timezone.utc) - timedelta(days=days_back)).strftime("%Y-%m-%d")
        response = self._client.get_everything(
            q=query,
            from_param=from_date,
            language="en",
            sort_by="publishedAt",
        )
        return [
            {
                "title": a.get("title") or "",
                "description": a.get("description") or "",
                "published_at": a.get("publishedAt") or "",
            }
            for a in response.get("articles", [])
        ]
