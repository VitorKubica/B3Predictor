from config import settings
from database.client import get_supabase
from database.repository import Repository
from integrations.news_client import NewsClient
from integrations.stock_client import StockClient
from models.predictor import StockPredictor
from models.sentiment_analyzer import SentimentAnalyzer
from services.bulk_prediction_service import BulkPredictionService
from services.news_service import NewsService
from services.prediction_service import PredictionService
from services.stock_service import StockService

_repository = Repository(get_supabase())

_stock_client = StockClient()
_news_client = NewsClient(api_key=settings.news_api_key)
_sentiment_analyzer = SentimentAnalyzer()
_predictor = StockPredictor()
_stock_service = StockService(_stock_client)
_news_service = NewsService(_news_client, _sentiment_analyzer)
_prediction_service = PredictionService(
    _stock_service, _news_service, _predictor, repository=_repository
)

_bulk_prediction_service: BulkPredictionService | None = None


def get_repository() -> Repository:
    return _repository


def get_stock_service() -> StockService:
    return _stock_service


def get_news_service() -> NewsService:
    return _news_service


def get_prediction_service() -> PredictionService:
    return _prediction_service


def init_bulk_prediction_service(tickers: list[str]) -> None:
    """Called once at app startup after fetching tickers asynchronously."""
    global _bulk_prediction_service
    _bulk_prediction_service = BulkPredictionService(
        stock_client=_stock_client,
        tickers=tickers,
        repository=_repository,
        max_workers=settings.batch_max_workers,
    )


def get_bulk_prediction_service() -> BulkPredictionService:
    if _bulk_prediction_service is None:
        raise RuntimeError("BulkPredictionService not initialized — lifespan did not complete")
    return _bulk_prediction_service
