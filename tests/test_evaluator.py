"""Tests for models/evaluator.py.

Covers clamp_prediction, evaluate_model, and run_backtest.
"""
import numpy as np
import pandas as pd
import pytest

from models.evaluator import clamp_prediction, evaluate_model, run_backtest


# ---------------------------------------------------------------------------
# clamp_prediction tests
# ---------------------------------------------------------------------------


def test_clamp_prediction_returns_tuple_of_two() -> None:
    result = clamp_prediction(
        pred_normalized=1.5,
        vol_14_recent=0.01,
        current_price=100.0,
    )
    assert isinstance(result, tuple) and len(result) == 2


def test_clamp_prediction_both_values_are_float() -> None:
    ret, price = clamp_prediction(1.5, 0.01, 100.0)
    assert isinstance(ret, float)
    assert isinstance(price, float)


def test_clamp_prediction_clips_extreme_positive() -> None:
    """A normalised prediction of 100 should be clamped to +2 sigma."""
    vol = 0.01
    ret, _ = clamp_prediction(pred_normalized=100.0, vol_14_recent=vol, current_price=100.0)
    # Max allowed log return = 2 * vol = 0.02 → simple return = e^0.02 - 1
    max_allowed_return = float(np.expm1(2 * vol))
    assert abs(ret - max_allowed_return) < 1e-8


def test_clamp_prediction_clips_extreme_negative() -> None:
    """A normalised prediction of -100 should be clamped to -2 sigma."""
    vol = 0.01
    ret, _ = clamp_prediction(pred_normalized=-100.0, vol_14_recent=vol, current_price=100.0)
    min_allowed_return = float(np.expm1(-2 * vol))
    assert abs(ret - min_allowed_return) < 1e-8


def test_clamp_prediction_small_values_pass_through() -> None:
    """A normalised prediction of 0.5 (within ±2 sigma) should not be clipped."""
    vol = 0.02
    pred_norm = 0.5  # denormalised = 0.5 * 0.02 = 0.01 log return
    expected_log = 0.5 * vol
    ret, _ = clamp_prediction(pred_normalized=pred_norm, vol_14_recent=vol, current_price=100.0)
    assert abs(ret - float(np.expm1(expected_log))) < 1e-8


def test_clamp_prediction_price_uses_expected_return() -> None:
    """predicted_price ≈ current_price * (1 + expected_return)."""
    ret, price = clamp_prediction(0.5, 0.01, 200.0)
    assert abs(price - round(200.0 * (1.0 + ret), 2)) < 0.01


def test_clamp_prevents_absurd_daily_gain() -> None:
    """With typical 1% daily vol, max clamped return must be < 5%."""
    vol = 0.01
    ret, _ = clamp_prediction(pred_normalized=50.0, vol_14_recent=vol, current_price=50.0)
    assert abs(ret) < 0.05, f"Expected return {ret:.4f} exceeds 5% — clamping failed"


def test_clamp_prediction_zero_input_gives_zero_return() -> None:
    """Prediction of 0 → expected_return of 0."""
    ret, price = clamp_prediction(pred_normalized=0.0, vol_14_recent=0.01, current_price=100.0)
    assert ret == pytest.approx(0.0, abs=1e-8)
    assert price == pytest.approx(100.0, abs=0.01)


# ---------------------------------------------------------------------------
# evaluate_model tests
# ---------------------------------------------------------------------------


@pytest.fixture
def perfect_arrays() -> tuple:
    """Model perfectly predicts direction and magnitude."""
    np.random.seed(42)
    n = 100
    y_test = np.random.randn(n) * 0.5
    y_pred = y_test.copy()
    vol = np.full(n, 0.01)
    return y_pred, y_test, vol


@pytest.fixture
def random_arrays() -> tuple:
    """Model predicts randomly (expected Sharpe ≈ 0, dir_acc ≈ 50%)."""
    np.random.seed(0)
    n = 200
    y_test = np.random.randn(n) * 0.01
    y_pred = np.random.randn(n) * 0.01
    vol = np.full(n, 0.01)
    return y_pred, y_test, vol


def test_evaluate_model_returns_required_keys(perfect_arrays: tuple) -> None:
    y_pred, y_test, vol = perfect_arrays
    metrics = evaluate_model(y_pred, y_test, vol, np.ones(len(y_pred)))
    for key in ("directional_accuracy", "sharpe", "mae_log_return", "promoted", "summary"):
        assert key in metrics, f"Missing key: {key}"


def test_evaluate_model_perfect_prediction_promoted(perfect_arrays: tuple) -> None:
    y_pred, y_test, vol = perfect_arrays
    metrics = evaluate_model(y_pred, y_test, vol, np.ones(len(y_pred)))
    assert metrics["directional_accuracy"] == pytest.approx(1.0)
    assert metrics["promoted"] is True


def test_evaluate_model_random_predictions_not_promoted(random_arrays: tuple) -> None:
    y_pred, y_test, vol = random_arrays
    metrics = evaluate_model(y_pred, y_test, vol, np.ones(len(y_pred)))
    # Random predictions should fail promotion (dir_acc ≈ 50%, Sharpe ≈ 0)
    assert metrics["promoted"] is False


def test_evaluate_model_directional_accuracy_in_range(random_arrays: tuple) -> None:
    y_pred, y_test, vol = random_arrays
    metrics = evaluate_model(y_pred, y_test, vol, np.ones(len(y_pred)))
    assert 0.0 <= metrics["directional_accuracy"] <= 1.0


def test_evaluate_model_mae_is_non_negative(random_arrays: tuple) -> None:
    y_pred, y_test, vol = random_arrays
    metrics = evaluate_model(y_pred, y_test, vol, np.ones(len(y_pred)))
    assert metrics["mae_log_return"] >= 0.0


def test_evaluate_model_perfect_mae_is_zero(perfect_arrays: tuple) -> None:
    y_pred, y_test, vol = perfect_arrays
    metrics = evaluate_model(y_pred, y_test, vol, np.ones(len(y_pred)))
    assert metrics["mae_log_return"] == pytest.approx(0.0, abs=1e-10)


def test_evaluate_model_summary_is_string(perfect_arrays: tuple) -> None:
    y_pred, y_test, vol = perfect_arrays
    metrics = evaluate_model(y_pred, y_test, vol, np.ones(len(y_pred)))
    assert isinstance(metrics["summary"], str)
    assert "Directional accuracy" in metrics["summary"]


def test_evaluate_model_promoted_is_bool(perfect_arrays: tuple) -> None:
    y_pred, y_test, vol = perfect_arrays
    metrics = evaluate_model(y_pred, y_test, vol, np.ones(len(y_pred)))
    assert isinstance(metrics["promoted"], bool)


# ---------------------------------------------------------------------------
# run_backtest tests
# ---------------------------------------------------------------------------


@pytest.fixture
def perfect_backtest_df() -> pd.DataFrame:
    """Signal always matches actual return direction."""
    np.random.seed(7)
    n = 100
    actual = np.random.randn(n) * 0.01
    predicted = actual * 0.5  # same direction, different magnitude
    return pd.DataFrame({"predicted_return": predicted, "actual_return": actual})


@pytest.fixture
def random_backtest_df() -> pd.DataFrame:
    np.random.seed(3)
    n = 200
    actual = np.random.randn(n) * 0.01
    predicted = np.random.randn(n) * 0.01
    return pd.DataFrame({"predicted_return": predicted, "actual_return": actual})


def test_run_backtest_returns_required_keys(perfect_backtest_df: pd.DataFrame) -> None:
    result = run_backtest(perfect_backtest_df)
    for key in ("sharpe", "cumulative_return", "max_drawdown"):
        assert key in result, f"Missing key: {key}"


def test_run_backtest_max_drawdown_is_non_positive(
    random_backtest_df: pd.DataFrame,
) -> None:
    result = run_backtest(random_backtest_df)
    assert result["max_drawdown"] <= 0.0


def test_run_backtest_perfect_signal_positive_sharpe(
    perfect_backtest_df: pd.DataFrame,
) -> None:
    result = run_backtest(perfect_backtest_df)
    assert result["sharpe"] > 0.0


def test_run_backtest_cumulative_return_positive(
    perfect_backtest_df: pd.DataFrame,
) -> None:
    result = run_backtest(perfect_backtest_df)
    assert result["cumulative_return"] > 0.0


def test_run_backtest_all_values_are_float(
    random_backtest_df: pd.DataFrame,
) -> None:
    result = run_backtest(random_backtest_df)
    for key, val in result.items():
        assert isinstance(val, float), f"Expected float for {key}, got {type(val)}"
