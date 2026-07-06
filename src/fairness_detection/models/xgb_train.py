# XGBoost baselines for AML

import os
import argparse
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, f1_score, precision_recall_curve

from xgboost import XGBClassifier
import joblib

def add_timestamp_sec(df: pd.DataFrame, ts_col: str = "Timestamp") -> pd.DataFrame:
    """Add Timestamp_sec (seconds since earliest day midnight) to df."""
    df = df.copy()
    df["Timestamp_dt"] = pd.to_datetime(df[ts_col], format="%Y/%m/%d %H:%M")
    first_day_midnight = df["Timestamp_dt"].min().normalize()
    df["Timestamp_sec"] = (
        df["Timestamp_dt"] - first_day_midnight
    ).dt.total_seconds().astype(int)
    return df

def load_kaggle():
    """
    Load the original Kaggle HI-Small_Trans.csv and construct features.

    Returns:
        df: full dataframe
        target_col: name of label column
        feature_cols: list of feature column names
        numeric_cols: numeric feature names
        categorical_cols: categorical feature names
        model_path: where to save the trained model
        pred_path: where to save full-dataset predictions
    """
    data_path = "../../../data/ibm/small_HI/raw/HI-Small_Trans.csv"
    df = pd.read_csv(data_path)
    df = add_timestamp_sec(df)

    target_col = "Is Laundering"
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

    model_path = "../../../data/ibm/small_HI/trained_models/xgb_kaggle.joblib"
    pred_path = "../../../data/ibm/small_HI/predictions/xgb_predictions_kaggle.csv"

    return (
        df,
        target_col,
        feature_cols,
        numeric_cols,
        categorical_cols,
        model_path,
        pred_path,
    )


def load_extended():
    """
    Load extended transactions with sensitive attribute (country) and mediator.

    Uses:
      data/processed/HI-Small_Trans_extended.csv

    Columns:
      Timestamp, From Bank, From Account, To Bank, To Account,
      Amount Received, Receiving Currency, Amount Paid, Payment Currency,
      Payment Format, Is Laundering,
      from_country, from_mediator, to_country, to_mediator
    """
    data_path = "../../../data/ibm/small_HI/processed/HI-Small_Trans_extended.csv"
    df = pd.read_csv(data_path)
    df = add_timestamp_sec(df)

    target_col = "Is Laundering"

    # Features: original transaction features + sensitive A + mediators M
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
        # sensitive attributes:
        "from_country",
        "to_country",
        # mediators:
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

    model_path = "../../../data/ibm/small_HI/trained_models/xgb_extended.joblib"
    pred_path = "../../../data/ibm/small_HI/predictions/xgb_predictions_extended.csv"

    return (
        df,
        target_col,
        feature_cols,
        numeric_cols,
        categorical_cols,
        model_path,
        pred_path,
    )


def train_and_save(
    df,
    target_col,
    feature_cols,
    numeric_cols,
    categorical_cols,
    model_path,
    pred_path,
):
    y = df[target_col].astype(int)
    X = df[feature_cols].copy()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ]
    )

    # Train/val/test split with stratification on minority class
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )

    pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        scale_pos_weight=pos_weight,
        n_jobs=-1,
        eval_metric="logloss",
        tree_method="hist",
        random_state=42,
    )

    clf = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", xgb),
        ]
    )

    # Fit (no early stopping for version-compatibility)
    clf.fit(X_train, y_train)

    # Validation, threshold tuning
    y_val_proba = clf.predict_proba(X_val)[:, 1]
    y_val_pred_default = (y_val_proba >= 0.5).astype(int)

    print("=== Validation (threshold 0.5) ===")
    print(classification_report(y_val, y_val_pred_default, digits=4))

    prec, rec, thr = precision_recall_curve(y_val, y_val_proba)
    f1_scores = 2 * prec * rec / (prec + rec + 1e-8)
    best_idx = f1_scores.argmax()
    best_thr = thr[best_idx]
    best_f1 = f1_scores[best_idx]

    print(f"Best F1 minority on val: {best_f1:.4f} at threshold {best_thr:.4f}")

    # Test set with best threshold
    y_test_proba = clf.predict_proba(X_test)[:, 1]
    y_test_pred = (y_test_proba >= best_thr).astype(int)

    print("=== Test (best threshold) ===")
    print(classification_report(y_test, y_test_pred, digits=4))
    print(f"F1 minority (test): {f1_score(y_test, y_test_pred, pos_label=1):.4f}")

    # Save model and predictions
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    os.makedirs(os.path.dirname(pred_path), exist_ok=True)

    joblib.dump(clf, model_path)

    y_all_proba = clf.predict_proba(X)[:, 1]
    df_out = df.copy()
    df_out["y_hat_xgb"] = y_all_proba
    df_out.to_csv(pred_path, index=False)

    print(f"Saved model to {model_path}")
    print(f"Saved predictions to {pred_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["kaggle", "extended"],
        default="kaggle",
    )
    args = parser.parse_args()

    if args.mode == "kaggle":
        (
            df,
            target_col,
            feature_cols,
            numeric_cols,
            categorical_cols,
            model_path,
            pred_path,
        ) = load_kaggle()
    else:
        (
            df,
            target_col,
            feature_cols,
            numeric_cols,
            categorical_cols,
            model_path,
            pred_path,
        ) = load_extended()

    train_and_save(
        df,
        target_col,
        feature_cols,
        numeric_cols,
        categorical_cols,
        model_path,
        pred_path,
    )
