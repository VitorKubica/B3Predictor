"""Model evaluation utilities for the B3Predictor quant pipeline.

Public functions:
  - clamp_prediction(pred_normalized, vol_14_recent, current_price)
  - evaluate_model(y_pred_norm, y_test_norm, vol_14_test, prices)
  - run_backtest(df_predictions)
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def clamp_prediction(
    pred_normalized: float,
    vol_14_recent: float,
    current_price: float,
) -> tuple[float, float]:
    """Denormalise, clamp, and convert a model prediction to price.

    The model predicts in vol-normalised space (z-score of log returns).
    This function:
      1. Denormalises: pred_log_return = pred_normalized * vol_14_recent
      2. Clamps to ±2σ: prevents absurd forecasts like +46% in one day
      3. Converts to simple expected return and predicted price

    Args:
        pred_normalized: Raw model output (normalised log return z-score).
        vol_14_recent: 14-day rolling std of log returns at prediction time.
        current_price: Most recent closing price.

    Returns:
        Tuple of (expected_return, predicted_price) where expected_return
        is a decimal fraction (e.g., 0.012 means +1.2%).
    """
    # Denormalise from z-score space back to log-return space
    pred_log_return = pred_normalized * vol_14_recent

    # Clamp to ±2 standard deviations of recent log returns
    pred_clamped = float(
        np.clip(pred_log_return, -2.0 * vol_14_recent, 2.0 * vol_14_recent)
    )

    # Convert log return to simple return: e^x - 1
    expected_return = float(np.expm1(pred_clamped))

    predicted_price = round(current_price * (1.0 + expected_return), 2)

    return expected_return, predicted_price


def evaluate_model(
    y_pred_norm: np.ndarray,
    y_test_norm: np.ndarray,
    vol_14_test: np.ndarray,
    prices: np.ndarray,
) -> dict:
    """Compute out-of-sample acceptance metrics for the global model.

    Promotion thresholds (all must pass):
      - Directional accuracy > 55%
      - Simulated Sharpe > 1.0 (annualised, long/short strategy)
      - MAE of daily log return < 1.5% (0.015)

    Args:
        y_pred_norm: Normalised predictions from model.predict(X_test).
        y_test_norm: Actual normalised targets (test set ground truth).
        vol_14_test: Per-row vol_14 values (used to denormalise to log-return space).
        prices: Closing prices aligned with test rows (informational, not used in metrics).

    Returns:
        dict with keys: directional_accuracy, sharpe, mae_log_return,
        promoted (bool), and summary (str).
    """
    # Denormalise to raw log-return space
    y_pred_log = y_pred_norm * vol_14_test
    y_test_log = y_test_norm * vol_14_test

    # 1. Directional accuracy
    dir_correct = np.sign(y_pred_log) == np.sign(y_test_log)
    directional_accuracy = float(dir_correct.mean())

    # 2. Simulated Sharpe (annualised, simple long/short signal)
    signals = np.sign(y_pred_log)
    strategy_returns = signals * y_test_log
    mean_ret = float(strategy_returns.mean())
    std_ret = float(strategy_returns.std())
    sharpe = float((mean_ret / std_ret) * np.sqrt(252)) if std_ret > 1e-10 else 0.0

    # 3. MAE of log returns
    mae_log_return = float(np.mean(np.abs(y_pred_log - y_test_log)))

    # Promotion check
    promoted = (
        directional_accuracy > 0.55
        and sharpe > 1.0
        and mae_log_return < 0.015
    )

    summary = (
        f"Directional accuracy: {directional_accuracy:.2%} (threshold >55%) "
        f"{'PASS' if directional_accuracy > 0.55 else 'FAIL'}\n"
        f"Simulated Sharpe:     {sharpe:.4f} (threshold >1.0) "
        f"{'PASS' if sharpe > 1.0 else 'FAIL'}\n"
        f"MAE log return:       {mae_log_return:.6f} (threshold <0.015) "
        f"{'PASS' if mae_log_return < 0.015 else 'FAIL'}\n"
        f"Promoted to production: {'YES' if promoted else 'NO'}"
    )
    print(summary)

    return {
        "directional_accuracy": directional_accuracy,
        "sharpe": sharpe,
        "mae_log_return": mae_log_return,
        "promoted": promoted,
        "summary": summary,
    }


def run_backtest(df_predictions: pd.DataFrame) -> dict:
    """Run a simple long/short backtest on model predictions.

    Args:
        df_predictions: DataFrame with columns:
            - predicted_return (float): model's predicted return (any space)
            - actual_return (float): actual log return that occurred

    Returns:
        dict with keys: sharpe (float), cumulative_return (float), max_drawdown (float).
    """
    df = df_predictions.copy()

    # Signal: +1 if model predicts positive return, -1 otherwise
    df["signal"] = np.sign(df["predicted_return"])

    # Strategy return: yesterday's signal * today's actual return
    df["strategy_ret"] = df["signal"].shift(1) * df["actual_return"]
    df = df.dropna(subset=["strategy_ret"])

    # Sharpe (annualised)
    mean_ret = float(df["strategy_ret"].mean())
    std_ret = float(df["strategy_ret"].std())
    sharpe = float((mean_ret / std_ret) * np.sqrt(252)) if std_ret > 1e-10 else 0.0

    # Cumulative return (as multiplier, e.g. 1.25 = +25%)
    cum_returns = (1 + df["strategy_ret"]).cumprod()
    cumulative_return = float(cum_returns.iloc[-1]) if len(cum_returns) > 0 else 1.0

    # Max drawdown
    running_max = cum_returns.cummax()
    drawdown_series = (cum_returns - running_max) / running_max.where(
        running_max > 1e-10, other=1e-10
    )
    max_drawdown = float(drawdown_series.min())

    return {
        "sharpe": sharpe,
        "cumulative_return": cumulative_return,
        "max_drawdown": max_drawdown,
    }
