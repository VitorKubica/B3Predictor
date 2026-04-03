"""Tests for models/feature_engineer.py.

Uses the sample_ohlcv and large_ohlcv fixtures from conftest.py.
Exogenous data is synthesised to avoid network calls.
"""
import numpy as np
import pandas as pd
import pytest

from models.feature_engineer import build_features, compute_target, prune_features


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def exog_df(sample_ohlcv: pd.DataFrame) -> pd.DataFrame:
    """Synthetic exogenous data aligned with sample_ohlcv dates."""
    np.random.seed(99)
    dates = sample_ohlcv.index
    return pd.DataFrame(
        {
            "ibov_return": np.random.randn(len(dates)) * 0.01,
            "usdbrl_return": np.random.randn(len(dates)) * 0.005,
            "sp500_return": np.random.randn(len(dates)) * 0.008,
        },
        index=dates,
    )


@pytest.fixture
def large_exog_df(large_ohlcv: pd.DataFrame) -> pd.DataFrame:
    """Synthetic exogenous data aligned with large_ohlcv dates."""
    np.random.seed(99)
    dates = large_ohlcv.index
    return pd.DataFrame(
        {
            "ibov_return": np.random.randn(len(dates)) * 0.01,
            "usdbrl_return": np.random.randn(len(dates)) * 0.005,
            "sp500_return": np.random.randn(len(dates)) * 0.008,
        },
        index=dates,
    )


# ---------------------------------------------------------------------------
# compute_target tests
# ---------------------------------------------------------------------------


def test_compute_target_returns_series(sample_ohlcv: pd.DataFrame) -> None:
    target = compute_target(sample_ohlcv)
    assert isinstance(target, pd.Series)
    assert target.name == "target"


def test_compute_target_length_matches_input(sample_ohlcv: pd.DataFrame) -> None:
    target = compute_target(sample_ohlcv)
    assert len(target) == len(sample_ohlcv)


def test_compute_target_first_rows_are_nan(sample_ohlcv: pd.DataFrame) -> None:
    """First 13 rows must be NaN.

    log_ret[0] is NaN (shift(1)), so rolling(14).std() first becomes valid at
    index 14 (needs 14 non-NaN values starting from index 1). After shift(-1),
    target[13] = (log_ret/vol14)[14] which is the first valid value.
    Therefore rows 0..12 are NaN.
    """
    target = compute_target(sample_ohlcv)
    assert target.iloc[:13].isna().all(), "First 13 rows of target should be NaN"
    assert not pd.isna(target.iloc[13]), "Row 13 should be the first valid target"


def test_compute_target_last_row_is_nan(sample_ohlcv: pd.DataFrame) -> None:
    """Last row target is NaN because it is shifted(-1) — no future return available."""
    target = compute_target(sample_ohlcv)
    assert pd.isna(target.iloc[-1]), "Last row target should be NaN (shifted -1)"


def test_compute_target_no_extreme_outliers(large_ohlcv: pd.DataFrame) -> None:
    """After normalisation by vol, most values should be within ±10 sigma."""
    target = compute_target(large_ohlcv).dropna()
    assert (target.abs() < 10).all(), "Normalised target should not have extreme values"


# ---------------------------------------------------------------------------
# build_features tests
# ---------------------------------------------------------------------------


def test_build_features_contains_all_expected_columns(
    sample_ohlcv: pd.DataFrame, exog_df: pd.DataFrame
) -> None:
    expected = [
        "sma_5", "sma_20", "ema_10", "macd", "rsi_14", "bb_width", "obv",
        "vol_7", "vol_14", "vol_21", "momentum_7", "drawdown", "z_score_20",
        "ibov_return", "usdbrl_return", "sp500_return", "corr_ibov_20",
        "ticker_encoded",
    ]
    feats = build_features(sample_ohlcv, exog_df, ticker_encoded=0)
    for col in expected:
        assert col in feats.columns, f"Missing feature column: {col}"


def test_build_features_index_matches_input(
    sample_ohlcv: pd.DataFrame, exog_df: pd.DataFrame
) -> None:
    feats = build_features(sample_ohlcv, exog_df, ticker_encoded=1)
    assert feats.index.equals(sample_ohlcv.index)


def test_build_features_ticker_encoded_is_constant(
    sample_ohlcv: pd.DataFrame,
) -> None:
    feats = build_features(sample_ohlcv, exog_df=None, ticker_encoded=7)
    assert (feats["ticker_encoded"] == 7).all()


def test_build_features_without_exog_fills_zeros(
    sample_ohlcv: pd.DataFrame,
) -> None:
    feats = build_features(sample_ohlcv, exog_df=None, ticker_encoded=0)
    assert (feats["ibov_return"] == 0.0).all()
    assert (feats["sp500_return"] == 0.0).all()
    assert (feats["usdbrl_return"] == 0.0).all()


def test_build_features_no_inf_values(
    sample_ohlcv: pd.DataFrame, exog_df: pd.DataFrame
) -> None:
    feats = build_features(sample_ohlcv, exog_df, ticker_encoded=0)
    numeric = feats.select_dtypes(include="number")
    assert not np.isinf(numeric.values).any(), "Features contain Inf values"


def test_build_features_rsi_in_valid_range(
    large_ohlcv: pd.DataFrame,
) -> None:
    feats = build_features(large_ohlcv, exog_df=None, ticker_encoded=0)
    rsi = feats["rsi_14"].dropna()
    assert (rsi >= 0).all() and (rsi <= 100).all(), "RSI must be in [0, 100]"


def test_build_features_obv_is_cumulative(
    sample_ohlcv: pd.DataFrame,
) -> None:
    """OBV is a running cumsum — it should be monotonically non-constant."""
    feats = build_features(sample_ohlcv, exog_df=None, ticker_encoded=0)
    obv = feats["obv"].dropna()
    # OBV should not be all the same value (would mean no volume movement)
    assert obv.std() > 0, "OBV should vary across the sample"


def test_build_features_vol_columns_are_non_negative(
    large_ohlcv: pd.DataFrame,
) -> None:
    feats = build_features(large_ohlcv, exog_df=None, ticker_encoded=0)
    for col in ("vol_7", "vol_14", "vol_21"):
        valid = feats[col].dropna()
        assert (valid >= 0).all(), f"{col} should be non-negative (std dev)"


# ---------------------------------------------------------------------------
# prune_features tests
# ---------------------------------------------------------------------------


def test_prune_features_removes_low_importance() -> None:
    names = ["a", "b", "c", "d"]
    importances = np.array([0.4, 0.001, 0.3, 0.002])
    kept = prune_features(names, importances, threshold=0.005)
    assert kept == ["a", "c"]


def test_prune_features_keeps_all_above_threshold() -> None:
    names = ["x", "y"]
    importances = np.array([0.5, 0.5])
    kept = prune_features(names, importances, threshold=0.005)
    assert kept == ["x", "y"]


def test_prune_features_returns_empty_when_all_below_threshold() -> None:
    names = ["a", "b"]
    importances = np.array([0.001, 0.002])
    kept = prune_features(names, importances, threshold=0.01)
    assert kept == []


def test_prune_features_threshold_boundary_inclusive() -> None:
    """Feature exactly at threshold should be kept."""
    names = ["a", "b"]
    importances = np.array([0.005, 0.004])
    kept = prune_features(names, importances, threshold=0.005)
    assert "a" in kept
    assert "b" not in kept
