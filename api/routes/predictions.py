from fastapi import APIRouter, Depends
from api.schemas import PredictRequest, PredictionResponse
from api.dependencies import get_prediction_service
from services.prediction_service import PredictionService

router = APIRouter(prefix="/predict", tags=["predictions"])


@router.post("/", response_model=PredictionResponse)
def predict(
    request: PredictRequest,
    service: PredictionService = Depends(get_prediction_service),
) -> dict:
    return service.predict(request.ticker, request.days_back)
