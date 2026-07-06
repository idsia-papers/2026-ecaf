"""Mediator model fitting, column resolution, and GNN preparation.

Provides a tuned alternative to the frozen ``build_model_M`` /
``fit_model_M`` in ``scm/fit_mediator_model.py``.  The sklearn Pipeline
structure (ColumnTransformer + RandomForestRegressor) is identical so
that the fitted model is interchangeable with the frozen version.
"""

import logging
import os
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

log = logging.getLogger(__name__)


def fit_tuned_mediator(
    df_train: pd.DataFrame,
    A_cols: list[str],
    M_cols: list[str],
    x_cols_for_M: list[str],
    numeric_base: list[str],
    save_path: str,
) -> Pipeline:
    """Fit a hyperparameter-tuned mediator via GridSearchCV.

    Builds the same sklearn Pipeline as the frozen ``build_model_M()``
    (ColumnTransformer + RandomForestRegressor), but runs a small grid
    search to improve R² beyond the defaults (n_estimators=50,
    max_depth=8, min_samples_leaf=20).

    Args:
        df_train: Training data (temporal train split).
        A_cols: Protected attribute columns.
        M_cols: Mediator columns.
        x_cols_for_M: Feature columns for the mediator.
        numeric_base: Subset of x_cols_for_M that are numeric.
        save_path: Where to save the fitted model (.joblib).

    Returns:
        The best fitted Pipeline from grid search.
    """
    X_M = df_train[A_cols + x_cols_for_M].copy()
    y_M = df_train[M_cols].copy()

    numeric_M = [c for c in numeric_base if c in X_M.columns]
    categorical_M = [c for c in X_M.columns if c not in numeric_M]

    preproc = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric_M),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_M),
        ]
    )
    pipeline = Pipeline([
        ("preprocess", preproc),
        ("reg", RandomForestRegressor(n_jobs=-1, random_state=42)),
    ])

    param_grid = {
        "reg__n_estimators": [50, 100],
        "reg__max_depth": [6, 8, 10],
        "reg__min_samples_leaf": [10, 20],
    }
    gs = GridSearchCV(pipeline, param_grid, cv=3, scoring="r2", n_jobs=-1, verbose=1)
    gs.fit(X_M, y_M)

    log.info("Best mediator params: %s  R²=%.4f", gs.best_params_, gs.best_score_)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    joblib.dump(gs.best_estimator_, save_path)
    return gs.best_estimator_


def get_mediator_params(model_M) -> dict[str, object]:
    """Extract RF hyperparameters from a fitted mediator pipeline.

    Works with both a raw Pipeline and a GridSearchCV best_estimator_.
    """
    rf = model_M.named_steps["reg"]
    return {
        "n_estimators": rf.n_estimators,
        "max_depth": rf.max_depth,
        "min_samples_leaf": rf.min_samples_leaf,
    }


def resolve_mediator_columns(model_type: str) -> tuple[list[str], list[str]]:
    """Return (x_cols_for_M, numeric_base) appropriate for the model type."""
    if model_type == "gnn":
        from fairness_detection.models.scm.fit_mediator_model_gnn import (
            X_COLS_FOR_M_GNN,
            NUMERIC_BASE_GNN,
        )
        return X_COLS_FOR_M_GNN, NUMERIC_BASE_GNN
    from fairness_detection.models.scm.fit_mediator_model import (
        X_COLS_FOR_M,
        NUMERIC_BASE,
    )
    return X_COLS_FOR_M, NUMERIC_BASE


def prepare_gnn_columns(
    df: pd.DataFrame,
    extended_transactions_path: str | None = None,
) -> pd.DataFrame:
    """Rename GNN columns and join bank names (all splits, no filtering).

    This is Phase 1 of GNN preparation — run BEFORE mediator fitting so the
    mediator trains on all available data.

    When *extended_transactions_path* is provided, real ``From Bank`` /
    ``To Bank`` strings are joined from the source CSV so the mediator model
    uses the same bank-name features as the tabular (XGBoost) pipeline.
    ``from_id`` / ``to_id`` are preserved for graph node mapping.
    """
    from fairness_detection.models.scm.fit_mediator_model_gnn import (
        add_bank_names,
        rename_gnn_columns,
    )

    df = rename_gnn_columns(df)
    log.info("GNN: remapped columns to raw Kaggle names for mediator compatibility")

    if extended_transactions_path is not None:
        df = add_bank_names(df, extended_transactions_path)
    else:
        log.warning(
            "GNN: no extended transactions path available; "
            "From Bank / To Bank will not be available for mediator"
        )

    return df


def save_config_snapshot(
    cfg: dict[str, Any],
    output_dir: Path,
    x_cols_for_M: list[str],
    ref_A: dict[str, str],
    target_groups: list,
    A_COLS: list[str],
    M_COLS: list[str],
    effects_prefix: str,
) -> None:
    """Save a reproducibility config snapshot to output_dir/config.yaml."""
    config_snapshot = dict(cfg)
    config_snapshot["counterfactual_runtime"] = {
        "A_cols": A_COLS,
        "M_cols": M_COLS,
        "X_cols_for_M": x_cols_for_M,
        "ref_country": ref_A,
        "target_groups": target_groups,
        "effects_style": effects_prefix,
    }
    config_save_path = output_dir / "config.yaml"
    with open(config_save_path, "w") as f:
        yaml.dump(config_snapshot, f, default_flow_style=False)
    log.info("Config saved to %s", config_save_path)
