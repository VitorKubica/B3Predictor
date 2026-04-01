import pandas as pd
from services.stock_service import StockService
from services.news_service import NewsService
from models.predictor import StockPredictor


class PredictionService:
    def __init__(
        self,
        stock_service: StockService,
        news_service: NewsService,
        predictor: StockPredictor,
    ):
        self._stock_service = stock_service
        self._news_service = news_service
        self._predictor = predictor

    def predict(self, ticker: str, days_back: int = 30) -> dict:
        stock_data = self._stock_service.get_stock_data(ticker, period="3mo")
        if not stock_data["data"]:
            raise ValueError(f"No stock data available for ticker '{ticker}'")

        sentiment = self._news_service.get_aggregate_sentiment(ticker, days_back=days_back)

        df = pd.DataFrame(stock_data["data"])
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date")
        df = df.rename(
            columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"}
        )

        self._predictor.train(df, sentiment)
        result = self._predictor.predict(df, sentiment)

        return {"ticker": ticker, "sentiment_score": sentiment, **result}
