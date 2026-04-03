"""Global multi-asset XGBoost predictor for the B3Predictor pipeline.

One model is trained on all Ibovespa tickers simultaneously. Each ticker
is identified by a `ticker_encoded` integer column (LabelEncoder).

Public API:
  - GlobalPredictor.train(ticker_dfs, exog_df)
  - GlobalPredictor.predict(ticker, df, exog_df) -> dict
  - GlobalPredictor.walk_forward_validate(ticker_dfs, exog_df, n_splits) -> dict
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBRegressor

from models.evaluator import clamp_prediction, evaluate_model
from models.feature_engineer import build_features, compute_target, prune_features

logger = logging.getLogger(__name__)

_XGBOOST_PARAMS: dict = dict(
    n_estimators=500,
    max_depth=4,
    learning_rate=0.05,
    gamma=0.1,
    reg_alpha=0.5,
    reg_lambda=1.0,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    verbosity=0,
    eval_metric="mae",
)


class GlobalPredictor:
    """Single XGBoost model trained on all tickers simultaneously.

    Attributes:
        _val_mae: Validation MAE from the last training run.
        _val_directional_accuracy: Directional accuracy on the last validation fold.
        _last_eval: Full metrics dict from the last evaluate_model() call.
    """

    def __init__(self) -> None:
        self._model: XGBRegressor | None = None
        self._encoder = LabelEncoder()
        self._trained = False
        self._feature_names: list[str] = []
        self._val_mae: float = float("inf")
        self._val_directional_accuracy: float = 0.0
        self._last_eval: dict = {}

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(
        self,
        ticker_dfs: dict[str, pd.DataFrame],
        exog_df: pd.DataFrame | None = None,
        n_splits: int = 5,
        prune_threshold: float = 0.005,
    ) -> None:
        """Train the global model on all tickers simultaneously.

        Args:
            ticker_dfs: dict mapping ticker symbol -> OHLCV DataFrame
                (columns: Open, High, Low, Close, Volume; DatetimeIndex).
            exog_df: Exogenous market data (ibov_return, usdbrl_return,
                sp500_return). If None, those features are zeroed out.
            n_splits: Number of folds for TimeSeriesSplit cross-validation.
            prune_threshold: Remove features with importance below this value.
        """
        tickers = list(ticker_dfs.keys())
        self._encoder.fit(tickers)

        # --- Phase 1: build combined feature matrix ---
        all_X: list[pd.DataFrame] = []
        all_y: list[pd.Series] = []

        for ticker, df in ticker_dfs.items():
            enc = int(self._encoder.transform([ticker])[0])
            feats = build_features(df, exog_df, enc)
            target = compute_target(df)

            combined = feats.copy()
            combined["target"] = target
            combined = combined.dropna()
            # Drop last row: its target is the return we don't have yet
            combined = combined.iloc[:-1]

            if len(combined) < 30:
                logger.warning(
                    "GlobalPredictor – %s: only %d rows after feature computation, skipping",
                    ticker, len(combined),
                )
                continue

            all_X.append(combined.drop(columns=["target"]))
            all_y.append(combined["target"])

        if not all_X:
            raise ValueError("No tickers had enough data to train the global model")

        X_all = pd.concat(all_X).sort_index()
        y_all = pd.concat(all_y).loc[X_all.index]

        logger.info(
            "GlobalPredictor – combined matrix: %d rows from %d tickers",
            len(X_all), len(all_X),
        )

        # --- Phase 2: temporal train/val split (last fold of TimeSeriesSplit) ---
        tscv = TimeSeriesSplit(n_splits=n_splits)
        splits = list(tscv.split(X_all))
        train_idx, val_idx = splits[-1]

        X_train = X_all.iloc[train_idx]
        y_train = y_all.iloc[train_idx]
        X_val = X_all.iloc[val_idx]
        y_val = y_all.iloc[val_idx]

        # --- Phase 3: first fit (for feature importance) ---
        model_phase1 = XGBRegressor(**_XGBOOST_PARAMS)
        model_phase1.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
            early_stopping_rounds=50,
        )

        # --- Phase 4: prune low-importance features ---
        kept = prune_features(
            list(X_all.columns),
            model_phase1.feature_importances_,
            threshold=prune_threshold,
        )
        logger.info(
            "GlobalPredictor – kept %d / %d features after pruning (threshold=%.3f)",
            len(kept), len(X_all.columns), prune_threshold,
        )

        X_train_pruned = X_train[kept]
        X_val_pruned = X_val[kept]

        # --- Phase 5: final fit on pruned features ---
        self._model = XGBRegressor(**_XGBOOST_PARAMS)
        self._model.fit(
            X_train_pruned, y_train,
            eval_set=[(X_val_pruned, y_val)],
            verbose=False,
            early_stopping_rounds=50,
        )

        self._feature_names = kept
        self._trained = True

        # --- Validation metrics ---
        y_pred_val = self._model.predict(X_val_pruned)
        vol_14_val = (
            X_val_pruned["vol_14"].values
            if "vol_14" in X_val_pruned.columns
            else np.ones(len(y_val)) * 0.01
        )
        self._val_mae = float(np.mean(np.abs(y_pred_val - y_val.values)))
        dir_correct = np.sign(y_pred_val) == np.sign(y_val.values)
        self._val_directional_accuracy = float(dir_correct.mean())

        logger.info(
            "GlobalPredictor – training complete: val_mae=%.4f | dir_acc=%.2f%%",
            self._val_mae, self._val_directional_accuracy * 100,
        )

        self._last_eval = evaluate_model(
            y_pred_norm=y_pred_val,
            y_test_norm=y_val.values,
            vol_14_test=vol_14_val,
            prices=np.ones(len(y_val)),
        )

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(
        self,
        ticker: str,
        df: pd.DataFrame,
        exog_df: pd.DataFrame | None = None,
    ) -> dict:
        """Generate a prediction for a single ticker.

        Args:
            ticker: Ticker symbol (must have been seen during training).
            df: OHLCV DataFrame for this ticker.
            exog_df: Exogenous data (same as used in training).

        Returns:
            dict with keys:
              - expected_return (float): clamped expected decimal return
              - predicted_price (float): current price * (1 + expected_return)
              - confidence (float): 0–1 composite score
        """
        if not self._trained or self._model is None:
            raise RuntimeError("GlobalPredictor must be trained before prediction")

        # Encode ticker (fall back to 0 for unseen tickers)
        if ticker in self._encoder.classes_:
            enc = int(self._encoder.transform([ticker])[0])
        else:
            logger.warning("GlobalPredictor – unseen ticker %s, using enc=0", ticker)
            enc = 0

        feats = build_features(df, exog_df, enc)

        # Select only the pruned feature columns that exist in this feature matrix
        available = [c for c in self._feature_names if c in feats.columns]
        feats_pruned = feats[available].dropna()

        if feats_pruned.empty:
            raise ValueError(f"No valid feature rows for ticker '{ticker}'")

        last_row = feats_pruned.iloc[[-1]]
        pred_normalized = float(self._model.predict(last_row)[0])

        vol_14_recent = float(
            feats_pruned["vol_14"].iloc[-1]
            if "vol_14" in feats_pruned.columns
            else 0.01
        )
        current_price = float(df["Close"].iloc[-1])

        expected_return, predicted_price = clamp_prediction(
            pred_normalized, vol_14_recent, current_price
        )

        confidence = self._compute_confidence(last_row, vol_14_recent)

        return {
            "expected_return": round(expected_return, 6),
            "predicted_price": predicted_price,
            "confidence": round(confidence, 4),
        }

    # ------------------------------------------------------------------
    # Walk-forward validation
    # ------------------------------------------------------------------

    def walk_forward_validate(
        self,
        ticker_dfs: dict[str, pd.DataFrame],
        exog_df: pd.DataFrame | None = None,
        n_splits: int = 5,
    ) -> dict:
        """Perform walk-forward cross-validation across all tickers.

        For each fold, trains on the growing window and evaluates on the
        next period. Returns aggregate metrics across all folds.

        Args:
            ticker_dfs: dict mapping ticker -> OHLCV DataFrame.
            exog_df: Exogenous data (may be None).
            n_splits: Number of walk-forward folds.

        Returns:
            dict with mean and std of: directional_accuracy, sharpe, mae_log_return,
            and n_folds.
        """
        tickers = list(ticker_dfs.keys())
        self._encoder.fit(tickers)

        all_X_parts: list[pd.DataFrame] = []
        all_y_parts: list[pd.Series] = []

        for ticker, df in ticker_dfs.items():
            enc = int(self._encoder.transform([ticker])[0])
            feats = build_features(df, exog_df, enc)
            target = compute_target(df)
            combined = feats.copy()
            combined["target"] = target
            combined = combined.dropna().iloc[:-1]
            if len(combined) >= 30:
                all_X_parts.append(combined.drop(columns=["target"]))
                all_y_parts.append(combined["target"])

        X_all = pd.concat(all_X_parts).sort_index()
        y_all = pd.concat(all_y_parts).loc[X_all.index]

        tscv = TimeSeriesSplit(n_splits=n_splits)
        fold_metrics: list[dict] = []

        for fold, (train_idx, val_idx) in enumerate(tscv.split(X_all)):
            X_tr, y_tr = X_all.iloc[train_idx], y_all.iloc[train_idx]
            X_val, y_val = X_all.iloc[val_idx], y_all.iloc[val_idx]

            fold_model = XGBRegressor(**_XGBOOST_PARAMS)
            fold_model.fit(
                X_tr, y_tr,
                eval_set=[(X_val, y_val)],
                verbose=False,
                early_stopping_rounds=50,
            )
            y_pred = fold_model.predict(X_val)
            vol_14 = (
                X_val["vol_14"].values
                if "vol_14" in X_val.columns
                else np.ones(len(y_val)) * 0.01
            )

            metrics = evaluate_model(
                y_pred_norm=y_pred,
                y_test_norm=y_val.values,
                vol_14_test=vol_14,
                prices=np.ones(len(y_val)),
            )
            fold_metrics.append(metrics)
            logger.info(
                "Walk-forward fold %d/%d – Sharpe=%.4f | dir_acc=%.2f%%",
                fold + 1, n_splits, metrics["sharpe"],
                metrics["directional_accuracy"] * 100,
            )

        return {
            "mean_directional_accuracy": float(
                np.mean([m["directional_accuracy"] for m in fold_metrics])
            ),
            "std_directional_accuracy": float(
                np.std([m["directional_accuracy"] for m in fold_metrics])
            ),
            "mean_sharpe": float(np.mean([m["sharpe"] for m in fold_metrics])),
            "std_sharpe": float(np.std([m["sharpe"] for m in fold_metrics])),
            "mean_mae_log_return": float(
                np.mean([m["mae_log_return"] for m in fold_metrics])
            ),
            "n_folds": n_splits,
        }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _compute_confidence(
        self, last_row: pd.DataFrame, vol_14_recent: float
    ) -> float:
        """Composite confidence score in [0, 1].

        Combines val MAE, directional accuracy, volatility regime, and RSI signal.
        """
        mae_score = 1.0 / (1.0 + self._val_mae)
        dir_score = self._val_directional_accuracy
        vol_score = 1.0 / (1.0 + vol_14_recent * 100)

        rsi_col = "rsi_14"
        rsi = float(
            last_row[rsi_col].iloc[0]
            if rsi_col in last_row.columns
            else 50.0
        )
        if rsi > 70:
            signal_score = float(np.clip((rsi - 70) / 30, 0, 1))
        elif rsi < 30:
            signal_score = float(np.clip((30 - rsi) / 30, 0, 1))
        else:
            signal_score = 0.0

        composite = (
            mae_score * 0.35
            + dir_score * 0.25
            + vol_score * 0.25
            + signal_score * 0.15
        )
        return float(np.clip(composite, 0.0, 1.0))
