import pytest
import numpy as np
import pandas as pd
from models.regression_predictor import RegressionPredictor


@pytest.fixture
def predictor():
    return RegressionPredictor()


@pytest.fixture
def trained_predictor(large_ohlcv):
    p = RegressionPredictor()
    p.train(large_ohlcv)
    return p


def test_compute_features_has_expected_columns(predictor, large_ohlcv):
    features = predictor._compute_features(large_ohlcv)
    expected = {"sma5", "sma20", "macd", "rsi14", "daily_return",
                "volatility_20", "volume_ratio", "bb_width", "atr14"}
    assert expected.issubset(set(features.columns))


def test_compute_features_no_lookahead(predictor, large_ohlcv):
    """Features at index i must not use data from index i+1 or later."""
    features = predictor._compute_features(large_ohlcv)
    # Corrupt the last 5 rows and re-compute; earlier rows must be unchanged
    modified = large_ohlcv.copy()
    modified.iloc[-5:, modified.columns.get_loc("Close")] = 9999
    features_modified = predictor._compute_features(modified)
    pd.testing.assert_frame_equal(
        features.iloc[:-5],
        features_modified.iloc[:-5],
    )


def test_train_sets_trained_flag(predictor, large_ohlcv):
    assert not predictor._trained
    predictor.train(large_ohlcv)
    assert predictor._trained


def test_predict_returns_float_prediction(trained_predictor, large_ohlcv):
    result = trained_predictor.predict(large_ohlcv)
    assert isinstance(result["prediction"], float)


def test_predict_confidence_between_0_and_100(trained_predictor, large_ohlcv):
    result = trained_predictor.predict(large_ohlcv)
    assert 0.0 <= result["confidence"] <= 100.0


def test_predict_raises_if_not_trained(predictor, large_ohlcv):
    with pytest.raises(RuntimeError, match="must be trained"):
        predictor.predict(large_ohlcv)


def test_prediction_magnitude_is_reasonable(trained_predictor, large_ohlcv):
    """Adjusted prediction should be within ±20% (volatility damping applied)."""
    result = trained_predictor.predict(large_ohlcv)
    assert -20.0 <= result["prediction"] <= 20.0
