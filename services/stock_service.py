import pandas as pd
from integrations.stock_client import StockClient


class StockService:
    def __init__(self, client: StockClient):
        self._client = client

    def get_stock_data(self, ticker: str, period: str = "3mo") -> dict:
        df = self._client.get_historical(ticker, period)
        data = [
            {
                "date": str(idx.date()),
                "open": float(row["Open"]),
                "high": float(row["High"]),
                "low": float(row["Low"]),
                "close": float(row["Close"]),
                "volume": int(row["Volume"]) if pd.notna(row["Volume"]) else 0,
            }
            for idx, row in df.iterrows()
        ]
        return {"ticker": ticker, "period": period, "data": data}
