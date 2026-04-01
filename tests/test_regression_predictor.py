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


def test_predict_returns_correct_structure(trained_predictor, large_ohlcv):
    result = trained_predictor.predict(large_ohlcv)
    assert set(result.keys()) == {"prediction", "confidence"}
    assert isinstance(result["prediction"], float)
    assert isinstance(result["confidence"], float)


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


def test_confidence_increases_with_strong_rsi_signal(predictor):
    """Confidence should be higher when RSI signals an extreme (clear signal)."""
    np.random.seed(1)
    # Build a base large_ohlcv-like df
    dates = pd.date_range(start="2019-01-01", periods=300, freq="B")
    # Neutral RSI: flat close prices
    close_neutral = np.ones(300) * 50 + np.random.randn(300) * 0.1
    df_neutral = pd.DataFrame({
        "Open": close_neutral, "High": close_neutral + 0.1,
        "Low": close_neutral - 0.1, "Close": close_neutral,
        "Volume": np.ones(300) * 5_000_000,
    }, index=dates)
    # Strong RSI: monotonically increasing close (RSI >> 70)
    close_strong = 50 + np.arange(300) * 0.2
    df_strong = pd.DataFrame({
        "Open": close_strong, "High": close_strong + 0.1,
        "Low": close_strong - 0.1, "Close": close_strong,
        "Volume": np.ones(300) * 5_000_000,
    }, index=dates)
    p_neutral = RegressionPredictor()
    p_neutral.train(df_neutral)
    conf_neutral = p_neutral.predict(df_neutral)["confidence"]
    p_strong = RegressionPredictor()
    p_strong.train(df_strong)
    conf_strong = p_strong.predict(df_strong)["confidence"]
    assert 0.0 <= conf_neutral <= 100.0
    assert 0.0 <= conf_strong <= 100.0
    # Strong RSI signal should contribute higher confidence
    assert conf_strong > conf_neutral
