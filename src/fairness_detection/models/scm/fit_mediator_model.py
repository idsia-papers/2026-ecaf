"""
Fit and evaluate the structural mediator model M := f_M(A, X, U_M).

- Loads the preprocessed table with A, X, M
- Splits into train/validation for M
- Fits RandomForestRegressor with one-hot encoding for A and X
- Reports R^2 and MAE for from_mediator on validation
- Saves the fitted model to disk for reuse in SCM counterfactual scripts
"""

import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

# paths and columns

PREDICTIONS_PATH = "../../../../data/ibm/small_HI/predictions/xgb_predictions_extended.csv"
MODEL_M_PATH = "../../../../data/ibm/small_HI/trained_models/model_M_random_forest.joblib"

A_COLS = ["from_country"]
M_COLS = ["from_mediator"]

X_COLS_FOR_M = [
    "Timestamp_sec",
    "From Bank",
    "To Bank",
    "From Account",
    "To Account",
    "Amount Paid",
    "Amount Received",
    "Payment Format",
    "Payment Currency",
    "Receiving Currency"
]

NUMERIC_BASE = ["Timestamp_sec", "Amount Paid"]

def build_model_M(numeric_base=NUMERIC_BASE):
    """
    Construct the sklearn Pipeline implementing f_M.
    """
    # numeric/categorical will be chosen later based on available columns
    preproc = ColumnTransformer(
        transformers=[
            ("num", "passthrough", []),  # placeholder, will be set in fit_model_M
            ("cat", OneHotEncoder(handle_unknown="ignore"), []),
        ]
    )

    rf = RandomForestRegressor(
        n_estimators=50,
        max_depth=8,
        min_samples_leaf=20,
        n_jobs=-1,
        random_state=42,
    )

    model = Pipeline(
        steps=[
            ("preprocess", preproc),
            ("reg", rf),
        ]
    )

    return model


def fit_model_M(df, A_cols, M_cols, X_cols_for_M, numeric_base=NUMERIC_BASE):
    """
    Fit structural model M := f_M(A, X, U_M) on the given DataFrame.
    """
    X_M = df[A_cols + X_cols_for_M].copy()
    y_M = df[M_cols].copy()

    numeric_M = [c for c in numeric_base if c in X_M.columns]
    categorical_M = [c for c in X_M.columns if c not in numeric_M]

    model_M = build_model_M(numeric_base=numeric_M)

    # replace the placeholder column lists in the ColumnTransformer
    preproc = model_M.named_steps["preprocess"]
    preproc.transformers[0] = ("num", "passthrough", numeric_M)
    preproc.transformers[1] = ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_M)

    model_M.fit(X_M, y_M)
    return model_M, numeric_M, categorical_M


def load_or_fit_model_M(df,
                        A_cols=A_COLS,
                        M_cols=M_COLS,
                        X_cols_for_M=X_COLS_FOR_M,
                        numeric_base=NUMERIC_BASE,
                        model_path=MODEL_M_PATH,
                        force_refit=False):
    """
    Load a previously fitted M model from disk if available,
    otherwise fit and save it.

    Set force_refit=True to ignore any existing file and refit.
    """
    if (not force_refit) and os.path.exists(model_path):
        print(f"Loading existing M model from {model_path} ...")
        model_M = joblib.load(model_path)
        return model_M

    print("No existing M model found or force_refit=True, fitting a new one ...")
    model_M, numeric_M, categorical_M = fit_model_M(
        df,
        A_cols=A_cols,
        M_cols=M_cols,
        X_cols_for_M=X_cols_for_M,
        numeric_base=numeric_base,
    )
    print(f"Numeric features for M: {numeric_M}")
    print(f"Categorical features for M: {categorical_M}")

    print(f"Saving M model to {model_path} ...")
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(model_M, model_path)
    print("M model saved.")
    return model_M


def evaluate_model_M(model_M, df_val, A_cols, M_cols, X_cols_for_M):
    X_val = df_val[A_cols + X_cols_for_M].copy()
    y_val = df_val[M_cols].copy()

    y_pred = model_M.predict(X_val)

    if y_pred.ndim == 1:
        y_pred = y_pred.reshape(-1, 1)

    results = {}
    for j, col in enumerate(M_cols):
        y_true_j = y_val[col].values
        y_pred_j = y_pred[:, j]

        r2 = r2_score(y_true_j, y_pred_j)
        mae = mean_absolute_error(y_true_j, y_pred_j)
        results[col] = {"r2": r2, "mae": mae}

    return results


if __name__ == "__main__":

    print(f"Loading data from {PREDICTIONS_PATH} ...")
    df = pd.read_csv(PREDICTIONS_PATH)

    # Basic column checks
    missing = set(A_COLS + M_COLS + X_COLS_FOR_M) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for M model: {missing}")

    # Train/validation split for M (you can adjust test_size / random_state)
    df_train, df_val = train_test_split(
        df,
        test_size=0.2,
        random_state=42,
        shuffle=True,
    )

    print(f"Train size: {len(df_train)}, validation size: {len(df_val)}")

    # Fit (or load) M model on TRAIN only
    model_M = load_or_fit_model_M(
        df_train,
        A_cols=A_COLS,
        M_cols=M_COLS,
        X_cols_for_M=X_COLS_FOR_M,
        numeric_base=NUMERIC_BASE,
        model_path=MODEL_M_PATH,
        force_refit=False,  # set True if you change f_M spec
    )

    # Evaluate on validation set
    print("Evaluating M model on validation set ...")
    eval_results = evaluate_model_M(
        model_M,
        df_val,
        A_cols=A_COLS,
        M_cols=M_COLS,
        X_cols_for_M=X_COLS_FOR_M,
    )

    print("\nValidation performance for mediator model f_M:")
    for col, stats in eval_results.items():
        print(
            f"  {col}: R^2 = {stats['r2']:.4f}, "
            f"MAE = {stats['mae']:.4f}"
        )

