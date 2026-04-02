from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from api.routes import predictions, stocks, news, stock_predictions

app = FastAPI(
    title="Stock Market Prediction API",
    description="Predicts stock trends using technical indicators and news sentiment analysis.",
    version="1.0.0",
)

# stock_predictions must be included before stocks to avoid /stocks/{ticker} catching "predictions"
app.include_router(stock_predictions.router)
app.include_router(predictions.router)
app.include_router(stocks.router)
app.include_router(news.router)


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": str(exc)})
