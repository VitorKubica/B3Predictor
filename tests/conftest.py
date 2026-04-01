import pytest
import pandas as pd
import numpy as np


@pytest.fixture
def sample_ohlcv() -> pd.DataFrame:
    """60 business days of synthetic OHLCV data with realistic structure."""
    np.random.seed(42)
    dates = pd.date_range(start="2024-01-01", periods=60, freq="B")
    close = 100 + np.cumsum(np.random.randn(60) * 0.5)
    open_ = close + np.random.randn(60) * 0.3
    high = np.maximum(close, open_) + np.abs(np.random.randn(60)) * 0.3
    low = np.minimum(close, open_) - np.abs(np.random.randn(60)) * 0.3
    return pd.DataFrame(
        {
            "Open": open_,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": np.random.randint(1_000_000, 10_000_000, 60).astype(float),
        },
        index=dates,
    )
