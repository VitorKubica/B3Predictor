"""Feature engineering for the B3Predictor quant pipeline.

All feature computation is centralised here. The public API is:
  - compute_target(df) -> pd.Series
  - build_features(df, exog_df, ticker_encoded) -> pd.DataFrame
  - prune_features(feature_names, importances, threshold) -> list[str]
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def compute_target(df: pd.DataFrame) -> pd.Series:
    """Compute the vol-normalised log-return target.

    target_t = log(close_t / close_{t-1}) / rolling_14_std(log_returns)

    The result is a z-score of daily log returns over a 14-day window.
    We shift by -1 so that the label for row t is the *next-day* return.

    Args:
        df: OHLCV DataFrame with a 'Close' column.

    Returns:
        pd.Series of float, same index as df.
    """
    log_ret = np.log(df["Close"] / df["Close"].shift(1))
    vol14 = log_ret.rolling(14).std()
    vol14 = vol14.where(vol14 > 1e-8, other=np.nan)
    target = (log_ret / vol14).shift(-1)
    return target.rename("target")


def build_features(
    df: pd.DataFrame,
    exog_df: pd.DataFrame | None,
    ticker_encoded: int,
) -> pd.DataFrame:
    """Build the full feature matrix for one ticker.

    Args:
        df: OHLCV DataFrame with columns Open, High, Low, Close, Volume.
            Index must be a DatetimeIndex.
        exog_df: DataFrame indexed by date with columns ibov_return,
            usdbrl_return, sp500_return. May be None (columns filled with 0).
        ticker_encoded: Integer label for the ticker (from LabelEncoder).

    Returns:
        pd.DataFrame of features with the same index as df.
        Rows where any feature is NaN are NOT dropped here — caller decides.
    """
    f = pd.DataFrame(index=df.index)

    close = df["Close"]
    volume = df["Volume"]
    log_ret = np.log(close / close.shift(1))

    # ---- Technical indicators ----------------------------------------
    f["sma_5"] = close.rolling(5).mean()
    f["sma_20"] = close.rolling(20).mean()
    f["ema_10"] = close.ewm(span=10, adjust=False).mean()

    # MACD = EMA12 - EMA26
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    f["macd"] = ema12 - ema26

    # RSI-14
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.where(loss > 1e-10, other=1e-10)
    f["rsi_14"] = 100 - (100 / (1 + rs))

    # Bollinger Band width (normalised by mid-band)
    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    f["bb_width"] = (4 * bb_std) / bb_mid.where(bb_mid > 1e-10, other=1e-10)

    # OBV
    direction = np.sign(close.diff()).fillna(0)
    f["obv"] = (direction * volume).cumsum()

    # ---- Derived statistics ------------------------------------------
    f["vol_7"] = log_ret.rolling(7).std()
    f["vol_14"] = log_ret.rolling(14).std()
    f["vol_21"] = log_ret.rolling(21).std()

    # Momentum: log return over the last 7 days
    f["momentum_7"] = np.log(close / close.shift(7))

    # Drawdown: distance from rolling 20-day peak
    rolling_max = close.rolling(20).max()
    f["drawdown"] = (close - rolling_max) / rolling_max.where(rolling_max > 1e-10, other=1e-10)

    # Z-score of close vs 20-day mean
    roll_mean = close.rolling(20).mean()
    roll_std = close.rolling(20).std()
    f["z_score_20"] = (close - roll_mean) / roll_std.where(roll_std > 1e-10, other=1e-10)

    # ---- Exogenous variables ----------------------------------------
    if exog_df is not None:
        aligned = exog_df.reindex(df.index, method="ffill")
        f["ibov_return"] = aligned.get("ibov_return", pd.Series(0.0, index=df.index))
        f["usdbrl_return"] = aligned.get("usdbrl_return", pd.Series(0.0, index=df.index))
        f["sp500_return"] = aligned.get("sp500_return", pd.Series(0.0, index=df.index))
    else:
        f["ibov_return"] = 0.0
        f["usdbrl_return"] = 0.0
        f["sp500_return"] = 0.0

    # Rolling correlation with IBOV (20-day)
    if exog_df is not None:
        ibov_aligned = f["ibov_return"]
        f["corr_ibov_20"] = log_ret.rolling(20).corr(ibov_aligned)
    else:
        f["corr_ibov_20"] = 0.0

    # ---- Ticker identity -------------------------------------------
    f["ticker_encoded"] = ticker_encoded

    return f


def prune_features(
    feature_names: list[str],
    importances: np.ndarray,
    threshold: float = 0.005,
) -> list[str]:
    """Return feature names whose importance is at or above threshold.

    Args:
        feature_names: Ordered list of feature column names.
        importances: Array of feature importances from model.feature_importances_.
        threshold: Minimum importance to keep a feature (default 0.005 = 0.5%).

    Returns:
        Filtered list of feature names to keep.
    """
    return [
        name for name, imp in zip(feature_names, importances) if imp >= threshold
    ]
