from config import settings
from integrations.stock_client import StockClient
from integrations.news_client import NewsClient
from integrations.ticker_client import TickerClient
from models.sentiment_analyzer import SentimentAnalyzer
from models.predictor import StockPredictor
from services.stock_service import StockService
from services.news_service import NewsService
from services.prediction_service import PredictionService
from services.bulk_prediction_service import BulkPredictionService

_stock_client = StockClient()
_news_client = NewsClient(api_key=settings.news_api_key)
_sentiment_analyzer = SentimentAnalyzer()
_predictor = StockPredictor()
_stock_service = StockService(_stock_client)
_news_service = NewsService(_news_client, _sentiment_analyzer)
_prediction_service = PredictionService(_stock_service, _news_service, _predictor)

_bulk_prediction_service: BulkPredictionService | None = None


def get_stock_service() -> StockService:
    return _stock_service


def get_news_service() -> NewsService:
    return _news_service


def get_prediction_service() -> PredictionService:
    return _prediction_service


def get_bulk_prediction_service() -> BulkPredictionService:
    global _bulk_prediction_service
    if _bulk_prediction_service is None:
        _bulk_prediction_service = BulkPredictionService(
            stock_client=_stock_client,
            tickers=TickerClient().fetch_ibovespa_tickers(),
            cache_ttl_minutes=settings.cache_ttl_minutes,
        )
    return _bulk_prediction_service
