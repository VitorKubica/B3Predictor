from fastapi import FastAPI
from api.routes import predictions, stocks, news

app = FastAPI(
    title="Stock Market Prediction API",
    description="Predicts stock trends using technical indicators and news sentiment analysis.",
    version="1.0.0",
)

app.include_router(predictions.router)
app.include_router(stocks.router)
app.include_router(news.router)
