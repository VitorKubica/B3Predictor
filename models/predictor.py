import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier


class StockPredictor:
    _LABEL_MAP = {1: "bullish", -1: "bearish", 0: "neutral"}

    def __init__(self):
        self._model = RandomForestClassifier(n_estimators=100, random_state=42)
        self._trained = False

    def _compute_features(self, df: pd.DataFrame, sentiment: float) -> pd.DataFrame:
        f = pd.DataFrame(index=df.index)
        f["sma5"] = df["Close"].rolling(5).mean()
        f["sma20"] = df["Close"].rolling(20).mean()
        ema12 = df["Close"].ewm(span=12, adjust=False).mean()
        ema26 = df["Close"].ewm(span=26, adjust=False).mean()
        f["macd"] = ema12 - ema26
        delta = df["Close"].diff()
        gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
        loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
        rs = gain / loss.where(loss != 0, 1e-10)
        f["rsi14"] = 100 - (100 / (1 + rs))
        f["daily_return"] = df["Close"].pct_change()
        f["sentiment"] = sentiment
        return f

    def _compute_labels(self, df: pd.DataFrame) -> pd.Series:
        next_return = df["Close"].pct_change().shift(-1)
        labels = pd.Series(0, index=df.index, dtype=int)
        labels[next_return > 0.01] = 1
        labels[next_return < -0.01] = -1
        return labels

    def train(self, df: pd.DataFrame, sentiment: float) -> None:
        features = self._compute_features(df, sentiment)
        labels = self._compute_labels(df)
        valid_idx = features.dropna().index.intersection(labels.dropna().index)[:-1]
        X = features.loc[valid_idx]
        y = labels.loc[valid_idx]
        self._model.fit(X, y)
        self._trained = True

    def predict(self, df: pd.DataFrame, sentiment: float) -> dict:
        if not self._trained:
            raise RuntimeError("Model must be trained before prediction")
        features = self._compute_features(df, sentiment)
        last_row = features.dropna().iloc[[-1]]
        pred = int(self._model.predict(last_row)[0])
        confidence = float(max(self._model.predict_proba(last_row)[0]))
        trend = self._LABEL_MAP.get(pred, "neutral")
        return {"trend": trend, "confidence": confidence}

    def save(self, path: str) -> None:
        joblib.dump({"model": self._model, "trained": self._trained}, path)

    def load(self, path: str) -> None:
        state = joblib.load(path)
        self._model = state["model"]
        self._trained = state["trained"]
