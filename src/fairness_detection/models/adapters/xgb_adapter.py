"""XGBAdapter — config-driven XGBoost training for the standard adapter interface."""

import json
import logging
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import tqdm
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
import xgboost as xgb_lib
from xgboost import XGBClassifier

from fairness_detection.models.adapters.base_model_adapter import (
    BaseModelAdapter,
    compute_metrics_at_threshold,
    find_best_threshold,
)
from fairness_detection.models.temporal_split import temporal_split
from fairness_detection.models.xgb_train import add_timestamp_sec

log = logging.getLogger(__name__)


class _TqdmXGBCallback(xgb_lib.callback.TrainingCallback):
    def __init__(self, pbar):
        self.pbar = pbar

    def after_iteration(self, model, epoch, evals_log):
        self.pbar.update(1)
        return False


def _kaggle_feature_spec() -> tuple[list[str], list[str], list[str]]:
    feature_cols = [
        "Timestamp_sec",
        "From Bank",
        "Account",
        "To Bank",
        "Account.1",
        "Amount Received",
        "Receiving Currency",
        "Amount Paid",
        "Payment Currency",
        "Payment Format",
    ]
    numeric_cols = ["Timestamp_sec", "Amount Received", "Amount Paid"]
    categorical_cols = [
        "From Bank",
        "Account",
        "To Bank",
        "Account.1",
        "Receiving Currency",
        "Payment Currency",
        "Payment Format",
    ]
    return feature_cols, numeric_cols, categorical_cols


def _extended_feature_spec() -> tuple[list[str], list[str], list[str]]:
    feature_cols = [
        "Timestamp_sec",
        "From Bank",
        "From Account",
        "To Bank",
        "To Account",
        "Amount Received",
        "Receiving Currency",
        "Amount Paid",
        "Payment Currency",
        "Payment Format",
        "from_country",
        "to_country",
        "from_mediator",
        "to_mediator",
    ]
    numeric_cols = [
        "Timestamp_sec",
        "Amount Received",
        "Amount Paid",
        "from_mediator",
        "to_mediator",
    ]
    categorical_cols = [
        "From Bank",
        "From Account",
        "To Bank",
        "To Account",
        "Receiving Currency",
        "Payment Currency",
        "Payment Format",
        "from_country",
        "to_country",
    ]
    return feature_cols, numeric_cols, categorical_cols


class XGBAdapter(BaseModelAdapter):
    """Config-driven XGBoost adapter.

    Reads all hyperparameters from the config dict (sourced from models.yaml).
    """

    model_name: str = "xgb"

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self._metrics: dict[str, float] = {}
        self._clf = None
        self._best_thr: float = 0.5
        self._feature_cols: list[str] = []
        # Full DataFrame + split bookkeeping for get_predictions_df()
        self._df: pd.DataFrame | None = None
        self._split_labels: np.ndarray | None = None

    def fit(self) -> None:
        """Load data, train XGBoost with config-driven hyperparams, capture metrics."""
        random_state = self.config.get("random_state", 42)
        mode = self.config.get("mode", "extended")
        if mode == "extended":
            data_path = self.config["extended_data_path"]
            feature_cols, numeric_cols, categorical_cols = _extended_feature_spec()
        elif mode == "base":
            data_path = self.config["raw_data_path"]
            feature_cols, numeric_cols, categorical_cols = _kaggle_feature_spec()
        else:
            raise ValueError(
                f"Unknown xgb mode: {mode!r}; expected 'base' or 'extended'."
            )

        df = pd.read_csv(data_path)
        df = add_timestamp_sec(df)
        df = df.sort_values("Timestamp_sec").reset_index(drop=True)

        target_col = "Is Laundering"
        y = df[target_col].astype(int)
        X = df[feature_cols].copy()

        # Build preprocessor (same structure as xgb_train.train_and_save)
        preprocessor = ColumnTransformer(
            transformers=[
                ("num", "passthrough", numeric_cols),
                ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
            ]
        )

        # 60/20/20 split
        split_strategy = self.config.get("split_strategy", "temporal")
        if split_strategy == "temporal":
            tr_idx, val_idx, te_idx = temporal_split(
                df["Timestamp_sec"].to_numpy(), y.to_numpy()
            )
            X_train, y_train = X.iloc[tr_idx], y.iloc[tr_idx]
            X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]
            X_test, y_test = X.iloc[te_idx], y.iloc[te_idx]
        else:
            X_train, X_temp, y_train, y_temp = train_test_split(
                X, y, test_size=0.4, random_state=random_state, stratify=y
            )
            X_val, X_test, y_val, y_test = train_test_split(
                X_temp, y_temp, test_size=0.5, random_state=random_state, stratify=y_temp
            )

        pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

        n_estimators = self.config.get("n_estimators", 300)
        pbar = tqdm.tqdm(total=n_estimators, desc="XGBoost", unit="tree")

        # All hyperparams from config with defaults matching xgb_train.py
        xgb = XGBClassifier(
            n_estimators=n_estimators,
            max_depth=self.config.get("max_depth", 4),
            learning_rate=self.config.get("learning_rate", 0.05),
            subsample=self.config.get("subsample", 0.8),
            colsample_bytree=self.config.get("colsample_bytree", 0.8),
            objective="binary:logistic",
            scale_pos_weight=pos_weight,
            n_jobs=-1,
            eval_metric="logloss",
            tree_method="hist",
            random_state=random_state,
            callbacks=[_TqdmXGBCallback(pbar)],
        )

        clf = Pipeline(
            steps=[
                ("preprocess", preprocessor),
                ("model", xgb),
            ]
        )

        log.info(
            "Training XGBoost (n_estimators=%d, max_depth=%d, lr=%.4f, seed=%d)",
            xgb.n_estimators, xgb.max_depth, xgb.learning_rate, random_state,
        )
        clf.fit(X_train, y_train)
        pbar.close()
        xgb.set_params(callbacks=None)

        # Threshold tuning on validation set
        y_val_proba = clf.predict_proba(X_val)[:, 1]
        best_thr = find_best_threshold(y_val.to_numpy(), y_val_proba)
        log.info("Best threshold on val: %.4f", best_thr)

        # Evaluate on test at both thresholds
        y_test_proba = clf.predict_proba(X_test)[:, 1]
        best_metrics = compute_metrics_at_threshold(y_test.to_numpy(), y_test_proba, best_thr)
        default_metrics = compute_metrics_at_threshold(y_test.to_numpy(), y_test_proba, 0.5)

        self._metrics = {
            "f1": best_metrics["f1"],
            "precision": best_metrics["precision"],
            "recall": best_metrics["recall"],
            "threshold": best_thr,
            "f1_default": default_metrics["f1"],
            "precision_default": default_metrics["precision"],
            "recall_default": default_metrics["recall"],
        }
        self._clf = clf
        self._best_thr = best_thr
        self._feature_cols = feature_cols

        # Build split labels for get_predictions_df()
        split_labels = np.empty(len(df), dtype=object)
        if split_strategy == "temporal":
            split_labels[tr_idx] = "train"
            split_labels[val_idx] = "val"
            split_labels[te_idx] = "test"
        else:
            split_labels[X_train.index] = "train"
            split_labels[X_val.index] = "val"
            split_labels[X_test.index] = "test"
        self._df = df
        self._split_labels = split_labels

        # Save model artifacts
        output_dir = Path(self.config["output_dir"])
        model_path = output_dir / "model" / "xgb.joblib"
        os.makedirs(model_path.parent, exist_ok=True)

        joblib.dump(clf, model_path)

        meta_path = model_path.with_name("xgb_meta.json")
        with open(meta_path, "w") as f:
            json.dump({"threshold": best_thr, "feature_cols": feature_cols}, f)
        log.info("Saved model to %s", model_path)
        log.info("Saved model meta to %s", meta_path)

    def evaluate(self) -> dict[str, Any]:
        """Return metrics captured during fit()."""
        return self._metrics

    def predict(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Score a DataFrame and return (y_pred, y_prob).

        Args:
            X: DataFrame containing at least ``self._feature_cols``.

        Returns:
            Tuple of (y_pred, y_prob).
        """
        if self._clf is None:
            raise RuntimeError("No model loaded. Call fit() or load_from_path() first.")
        y_prob = self._clf.predict_proba(X[self._feature_cols])[:, 1]
        y_pred = (y_prob >= self._best_thr).astype(int)
        return y_pred, y_prob

    @classmethod
    def load_from_path(cls, model_dir: str | Path, config: dict | None = None) -> "XGBAdapter":
        """Reload a trained XGBAdapter from saved artifacts.

        Args:
            model_dir: Directory containing ``xgb.joblib`` and ``xgb_meta.json``.
            config: Optional config dict (defaults to empty).

        Returns:
            A ready-to-predict XGBAdapter instance.
        """
        model_dir = Path(model_dir)
        adapter = cls(config or {})
        adapter._clf = joblib.load(model_dir / "xgb.joblib")
        with open(model_dir / "xgb_meta.json") as f:
            meta = json.load(f)
        adapter._best_thr = meta["threshold"]
        adapter._feature_cols = meta["feature_cols"]
        return adapter

    def get_predictions_df(self) -> pd.DataFrame:
        """Return full DataFrame with split, y_true, y_pred, y_prob, y_pred_best columns."""
        if self._clf is None or self._df is None:
            raise RuntimeError("No model loaded. Call fit() first.")

        df_out = self._df.copy()
        y_prob = self._clf.predict_proba(df_out[self._feature_cols])[:, 1]

        df_out["split"] = self._split_labels
        df_out["y_true"] = df_out["Is Laundering"].astype(int)
        df_out["y_pred"] = (y_prob >= 0.5).astype(int)
        df_out["y_prob"] = y_prob
        df_out["y_pred_best"] = (y_prob >= self._best_thr).astype(int)
        return df_out

    def save_model(self, path: str) -> None:
        """No-op: model is already saved during fit()."""
