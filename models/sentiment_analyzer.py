from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


class SentimentAnalyzer:
    def __init__(self):
        self._vader = SentimentIntensityAnalyzer()

    def analyze(self, text: str) -> float:
        if not text or not text.strip():
            return 0.0
        return self._vader.polarity_scores(text)["compound"]

    def analyze_articles(self, articles: list[dict]) -> float:
        if not articles:
            return 0.0
        scores = [
            self.analyze(a.get("title", "") + " " + a.get("description", ""))
            for a in articles
        ]
        return sum(scores) / len(scores)
