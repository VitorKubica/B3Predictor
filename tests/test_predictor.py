import pytest
import tempfile
import os
from models.predictor import StockPredictor


@pytest.fixture
def predictor():
    return StockPredictor()


@pytest.fixture
def trained_predictor(sample_ohlcv):
    p = StockPredictor()
    p.train(sample_ohlcv, sentiment=0.2)
    return p


def test_compute_features_adds_expected_columns(predictor, sample_ohlcv):
    features = predictor._compute_features(sample_ohlcv, sentiment=0.1)
    for col in ("sma5", "sma20", "macd", "rsi14", "daily_return", "sentiment"):
        assert col in features.columns, f"Missing column: {col}"


def test_predict_returns_valid_trend(trained_predictor, sample_ohlcv):
    result = trained_predictor.predict(sample_ohlcv, sentiment=0.2)
    assert result["trend"] in ("bullish", "bearish", "neutral")


def test_predict_returns_confidence_between_0_and_1(trained_predictor, sample_ohlcv):
    result = trained_predictor.predict(sample_ohlcv, sentiment=0.2)
    assert 0.0 <= result["confidence"] <= 1.0


def test_predict_raises_if_not_trained(predictor, sample_ohlcv):
    with pytest.raises(RuntimeError, match="must be trained"):
        predictor.predict(sample_ohlcv, sentiment=0.0)


def test_save_and_load_roundtrip(trained_predictor, sample_ohlcv):
    with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as f:
        path = f.name
    try:
        trained_predictor.save(path)
        new_predictor = StockPredictor()
        new_predictor.load(path)
        result = new_predictor.predict(sample_ohlcv, sentiment=0.2)
        assert result["trend"] in ("bullish", "bearish", "neutral")
    finally:
        os.unlink(path)
