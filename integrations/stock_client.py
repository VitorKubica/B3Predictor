import logging

import numpy as np
import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

# Some tickers (e.g. fractional shares with suffix F/L) only support short
# periods on yfinance. We try the requested period first, then fall back
# through this chain until we get data.
_FALLBACK_PERIODS: dict[str, list[str]] = {
    "max": ["5y", "2y", "1y", "6mo", "5d"],
    "5y": ["2y", "1y", "6mo", "5d"],
    "2y": ["1y", "6mo", "5d"],
    "1y": ["6mo", "5d"],
}


class StockClient:
    def get_historical(self, ticker: str, period: str = "3mo") -> pd.DataFrame:
        periods_to_try = [period] + _FALLBACK_PERIODS.get(period, [])

        for attempt, p in enumerate(periods_to_try):
            if attempt > 0:
                logger.info("StockClient – %s: retrying with period=%s", ticker, p)
            df = yf.download(ticker, period=p, progress=False, auto_adjust=True)
            if not df.empty:
                if attempt > 0:
                    logger.info(
                        "StockClient – %s: got %d rows with fallback period=%s",
                        ticker, len(df), p,
                    )
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.droplevel(1)
                return df[["Open", "High", "Low", "Close", "Volume"]]

        raise ValueError(f"No data returned for ticker '{ticker}'")

    def get_exogenous_data(self, period: str = "max") -> pd.DataFrame:
        """Fetch exogenous market data: IBOV, USD/BRL, S&P 500.

        Args:
            period: yfinance period string (e.g. "max", "5y", "2y").

        Returns:
            pd.DataFrame with DatetimeIndex and columns:
              - ibov_return: daily log return of ^BVSP
              - usdbrl_return: daily log return of BRL=X
              - sp500_return: daily log return of ^GSPC
            Rows with any NaN are dropped.
        """
        tickers = {"ibov": "^BVSP", "usdbrl": "BRL=X", "sp500": "^GSPC"}
        frames: dict[str, pd.Series] = {}

        for name, symbol in tickers.items():
            try:
                df = yf.download(symbol, period=period, progress=False, auto_adjust=True)
                if df.empty:
                    logger.warning("StockClient – exogenous %s (%s): no data", name, symbol)
                    continue
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.droplevel(1)
                close = df["Close"]
                log_ret = np.log(close / close.shift(1))
                frames[f"{name}_return"] = log_ret
            except Exception as exc:
                logger.warning("StockClient – exogenous %s: %s", name, exc)

        if not frames:
            return pd.DataFrame()

        result = pd.DataFrame(frames)
        return result.dropna()
