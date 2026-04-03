import numpy as np
import pandas as pd
from xgboost import XGBRegressor


class RegressionPredictor:
    def __init__(self):
        self._model = XGBRegressor(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            verbosity=0,
        )
        self._trained = False
        self._val_mae: float = float("inf")
        self._val_predictions: list[float] = []
        self._val_actuals: list[float] = []
        self._last_train_index: pd.Index | None = None
        self._last_features: pd.DataFrame | None = None

    def _compute_features(self, df: pd.DataFrame) -> pd.DataFrame:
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
        f["volatility_20"] = f["daily_return"].rolling(20).std()
        vol_mean = df["Volume"].rolling(20).mean()
        f["volume_ratio"] = df["Volume"] / vol_mean.where(vol_mean != 0, 1e-10)
        bb_mid = df["Close"].rolling(20).mean()
        bb_std = df["Close"].rolling(20).std()
        f["bb_width"] = (4 * bb_std) / bb_mid.where(bb_mid != 0, 1e-10)
        prev_close = df["Close"].shift(1)
        tr = pd.concat(
            [
                df["High"] - df["Low"],
                (df["High"] - prev_close).abs(),
                (df["Low"] - prev_close).abs(),
            ],
            axis=1,
        ).max(axis=1)
        f["atr14"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
        return f

    def _compute_target(self, df: pd.DataFrame) -> pd.Series:
        return df["Close"].pct_change().shift(-1) * 100

    def train(self, df: pd.DataFrame) -> None:
        features = self._compute_features(df)
        target = self._compute_target(df)
        valid_idx = features.dropna().index.intersection(target.dropna().index)[:-1]
        if valid_idx.empty:
            raise ValueError(
                f"Not enough data to train after feature computation "
                f"(got {len(df)} rows, need at least 22 after rolling windows)"
            )
        X = features.loc[valid_idx]
        y = target.loc[valid_idx]
        split = int(len(X) * 0.8)
        X_train, X_val = X.iloc[:split], X.iloc[split:]
        y_train, y_val = y.iloc[:split], y.iloc[split:]
        self._model.fit(X_train, y_train)
        self._trained = True
        self._last_train_index = df.index
        self._last_features = features
        y_pred = self._model.predict(X_val)
        self._val_mae = float(np.mean(np.abs(y_pred - y_val.values)))
        self._val_predictions = y_pred.tolist()
        self._val_actuals = y_val.values.tolist()

    def predict(self, df: pd.DataFrame) -> dict:
        if not self._trained:
            raise RuntimeError("Model must be trained before prediction")
        if self._last_train_index is not None and df.index.equals(self._last_train_index):
            features = self._last_features
        else:
            features = self._compute_features(df)
        clean = features.dropna()
        if clean.empty:
            raise ValueError("No valid feature rows available for prediction")
        last = clean.iloc[[-1]]
        raw_pred = float(self._model.predict(last)[0])
        vol = float(last["volatility_20"].iloc[0])
        multiplier = float(np.clip(1 / (1 + vol), 0.5, 1.0))
        adjusted = round(raw_pred * multiplier, 4)
        confidence = round(self._confidence_score(last), 2)
        return {"prediction": adjusted, "confidence": confidence}

    def _confidence_score(self, last_features: pd.DataFrame) -> float:
        mae_score = 1 / (1 + self._val_mae)
        recent_preds = self._val_predictions[-20:]
        recent_actuals = self._val_actuals[-20:]
        if recent_preds:
            correct = sum(
                1 for p, a in zip(recent_preds, recent_actuals) if (p >= 0) == (a >= 0)
            )
            consistency_score = correct / len(recent_preds)
        else:
            consistency_score = 0.5
        vol = float(last_features["volatility_20"].iloc[0])
        volatility_score = 1 / (1 + vol * 100)
        rsi = float(last_features["rsi14"].iloc[0])
        if rsi > 70:
            signal_score = float(np.clip((rsi - 70) / 30, 0, 1))
        elif rsi < 30:
            signal_score = float(np.clip((30 - rsi) / 30, 0, 1))
        else:
            signal_score = 0.0
        composite = (
            mae_score * 0.35
            + consistency_score * 0.25
            + volatility_score * 0.25
            + signal_score * 0.15
        )
        return float(np.clip(composite * 100, 0, 100))
