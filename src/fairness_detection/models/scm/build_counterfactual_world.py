
"""
Build factual and counterfactual worlds for the XGB AML classifier using
the fitted mediator model f_M.

- Loads the table with A, X, M and (optionally) stored XGB predictions
- Loads the fitted mediator model (model_M_random_forest.joblib)
- Loads the trained extended XGB model (xgb_extended.joblib)
- Constructs:
    * factual predictions \hat Y^{f}_i
    * counterfactual predictions \hat Y^{cf}_i under A <- a_ref
    * TE-world for a target group a: A <- a, M <- M_{A<-a}
    * NDE-world for a target group a: A <- a, M <- M_{A<-a_ref}
- Saves all worlds to disk for later fairness metric computation
"""

import os
from pathlib import Path

import joblib
import pandas as pd

# Reuse constants from fit_mediator_model
from fit_mediator_model import (
    MODEL_M_PATH,
    A_COLS,
    M_COLS,
    X_COLS_FOR_M,
    NUMERIC_BASE,
)

# Paths and constants
PREDICTIONS_PATH = "../../../../data/ibm/small_HI/predictions/xgb_predictions_extended.csv"
XGB_MODEL_PATH   = "../../../../data/ibm/small_HI/trained_models/xgb_extended.joblib"

OUT_FACTUAL_PATH = "../../../../data/ibm/small_HI/predictions/world_factual.csv"
OUT_CF_REF_PATH  = "../../../../data/ibm/small_HI/predictions/world_cf_refUS.csv"
OUT_CF_TE_TEMPLATE    = "../../../../data/ibm/small_HI/predictions/world_cf_TE_{group}.csv"
OUT_CF_NDE_TEMPLATE    = "../../../../data/ibm/small_HI/predictions/world_cf_NDE_{group}.csv"

# The feature columns used by the extended XGB classifier
FEATURE_COLS_EXT = [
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

# Tuned threshold for converting probabilities to labels
THRESHOLD = 0.9726

# Reference sensitive attribute A <- US
REF_A_US = {
    "from_country": "United States",
}

# Example target group for TE/NDE worlds.
TARGET_GROUP_A = {
    "from_country": "Saudi Arabia",
}
TARGET_GROUP_NAME = "Saudi"  # used in filenames / column names

def predict_xgb_labels(xgb_model, df_features, feature_cols, threshold):
    """
    Apply XGB model to df_features[feature_cols] and threshold probabilities.
    """
    X = df_features[feature_cols].copy()

    if X.isnull().any().any():
        raise ValueError("NaNs present in feature columns used for XGB prediction.")

    proba = xgb_model.predict_proba(X)[:, 1]
    labels = (proba >= threshold).astype(int)
    return proba, labels

def build_cf_world(df, model_M, A_cols, M_cols, X_cols_for_M, ref_A):
    """
    Build counterfactual world under intervention A <- ref_A.

    - Set A to ref_A for all rows
    - Recompute M via model_M on (A, X)
    - Overwrite only the mediator side whose country actually changed
    """
    df_cf = df.copy()

    # Set A to reference
    for col in A_cols:
        df_cf[col] = ref_A[col]

    # Predict mediator under A <- ref_A
    X_M_cf = df_cf[A_cols + X_cols_for_M]
    M_cf = model_M.predict(X_M_cf)

    if M_cf.ndim == 1:
        M_cf = M_cf.reshape(-1, 1)

    if M_cf.shape != (len(df), len(M_cols)):
        raise ValueError(f"Unexpected shape for M_cf: {M_cf.shape}, "
                         f"expected ({len(df)}, {len(M_cols)})")

    # Start from factual mediators
    df_cf[M_cols] = df[M_cols].values

    # Masks: where each side actually changed
    mask_from_changed = df[A_cols[0]] != ref_A[A_cols[0]]

    # Assume M_COLS = ["from_mediator", "to_mediator"] in that order
    df_cf.loc[mask_from_changed, M_cols[0]] = M_cf[mask_from_changed, 0]

    return df_cf

def build_cf_world_TE(df, model_M, A_cols, M_cols, X_cols_for_M, target_A):
    """
    Build TE-world for a target group a:

      A <- a, M <- M_{A<-a}

    - Set A to target_A for all rows
    - Recompute M via model_M on (A, X)
    - Overwrite both mediator components with the new predictions
    """
    df_te = df.copy()

    # Set A to target group for all rows
    for col in A_cols:
        df_te[col] = target_A[col]

    # Predict mediator under A <- a
    X_M_te = df_te[A_cols + X_cols_for_M]
    M_te = model_M.predict(X_M_te)

    if M_te.ndim == 1:
        M_te = M_te.reshape(-1, 1)

    if M_te.shape != (len(df_te), len(M_cols)):
        raise ValueError(
            f"Unexpected shape for M_te: {M_te.shape}, expected ({len(df_te)}, {len(M_cols)})"
        )

    # Overwrite both mediator components fully: M <- M_{A<-a}
    for j, m_col in enumerate(M_cols):
        df_te[m_col] = M_te[:, j]

    return df_te


def build_cf_world_NDE_from_ref(df_ref, A_cols, target_A):
    """
    Build NDE-world for a target group a starting from the reference world.

    We assume df_ref already represents the world under:
      A <- a_ref, M <- M_{A<-a_ref}.

    To obtain:
      A <- a, M <- M_{A<-a_ref},

    we:
      - copy df_ref,
      - change A to target_A,
      - keep mediator columns as in df_ref (no recomputation).
    """
    df_nde = df_ref.copy()

    for col in A_cols:
        df_nde[col] = target_A[col]

    # from_mediator, to_mediator remain as in df_ref
    return df_nde


if __name__ == "__main__":

    # 0) Load base table
    print(f"Loading predictions table from {PREDICTIONS_PATH} ...")
    df = pd.read_csv(PREDICTIONS_PATH)

    missing_cols = [c for c in FEATURE_COLS_EXT + A_COLS + M_COLS + X_COLS_FOR_M
                    if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in predictions table: {missing_cols}")

    # 1) Load fitted mediator model f_M
    if not os.path.exists(MODEL_M_PATH):
        raise FileNotFoundError(
            f"Mediator model not found at {MODEL_M_PATH}. "
            "Run fit_mediator_model.py first."
        )

    print(f"Loading mediator model from {MODEL_M_PATH} ...")
    model_M = joblib.load(MODEL_M_PATH)

    # 2) Load extended XGB model
    print(f"Loading extended XGB model from {XGB_MODEL_PATH} ...")
    xgb_model = joblib.load(XGB_MODEL_PATH)

    # 3) Factual predictions using observed M
    print("Computing factual predictions ...")
    factual_proba, yhat_factual = predict_xgb_labels(
        xgb_model,
        df,
        feature_cols=FEATURE_COLS_EXT,
        threshold=THRESHOLD,
    )

    df_factual = df.copy()
    df_factual["yhat_factual_proba"] = factual_proba
    df_factual["yhat_factual"] = yhat_factual

    out_fact = Path(OUT_FACTUAL_PATH)
    out_fact.parent.mkdir(parents=True, exist_ok=True)
    print(f"Saving factual world to {out_fact} ...")
    df_factual.to_csv(out_fact, index=False)

    # 4) Counterfactual world A <- (US,US)
    print(f"Building counterfactual world with reference A = {REF_A_US} ...")
    df_cf_ref = build_cf_world(
        df,
        model_M=model_M,
        A_cols=A_COLS,
        M_cols=M_COLS,
        X_cols_for_M=X_COLS_FOR_M,
        ref_A=REF_A_US,
    )

    print("Computing counterfactual predictions under A <- US ...")
    cf_proba, yhat_cf_ref = predict_xgb_labels(
        xgb_model,
        df_cf_ref,
        feature_cols=FEATURE_COLS_EXT,
        threshold=THRESHOLD,
    )

    df_cf_ref = df_cf_ref.copy()
    df_cf_ref["yhat_cf_refUS_proba"] = cf_proba
    df_cf_ref["yhat_cf_refUS"] = yhat_cf_ref

    out_cf = Path(OUT_CF_REF_PATH)
    out_cf.parent.mkdir(parents=True, exist_ok=True)
    print(f"Saving counterfactual world (A <- US) to {out_cf} ...")
    df_cf_ref.to_csv(out_cf, index=False)

    # 5) TE-world for target group a: A <- a, M <- M_{A<-a}
    print(f"Building TE-world for target group A = {TARGET_GROUP_A} ...")
    df_cf_te = build_cf_world_TE(
        df,
        model_M=model_M,
        A_cols=A_COLS,
        M_cols=M_COLS,
        X_cols_for_M=X_COLS_FOR_M,
        target_A=TARGET_GROUP_A,
    )

    print("Computing TE-world predictions under A <- a, M <- M_{A<-a} ...")
    cf_te_proba, yhat_cf_te = predict_xgb_labels(
        xgb_model,
        df_cf_te,
        feature_cols=FEATURE_COLS_EXT,
        threshold=THRESHOLD,
    )

    col_te_proba = f"yhat_cf_TE_{TARGET_GROUP_NAME}_proba"
    col_te_label = f"yhat_cf_TE_{TARGET_GROUP_NAME}"
    df_cf_te[col_te_proba] = cf_te_proba
    df_cf_te[col_te_label] = yhat_cf_te

    out_cf_te = Path(OUT_CF_TE_TEMPLATE.format(group=TARGET_GROUP_NAME))
    out_cf_te.parent.mkdir(parents=True, exist_ok=True)
    print(f"Saving TE-world (A <- {TARGET_GROUP_NAME}, M <- M_A) to {out_cf_te} ...")
    df_cf_te.to_csv(out_cf_te, index=False)

    # 6) SE-world for target group a: A <- a, M <- M_{A<-a_ref}
    print(f"Building SE-world for target group A = {TARGET_GROUP_A} from reference world ...")
    df_cf_nde = build_cf_world_NDE_from_ref(
        df_cf_ref,
        A_cols=A_COLS,
        target_A=TARGET_GROUP_A,
    )

    print("Computing NDE-world predictions under A <- a, M <- M_{A<-a_ref} ...")
    cf_nde_proba, yhat_cf_nde = predict_xgb_labels(
        xgb_model,
        df_cf_nde,
        feature_cols=FEATURE_COLS_EXT,
        threshold=THRESHOLD,
    )

    col_nde_proba = f"yhat_cf_NDE_{TARGET_GROUP_NAME}_proba"
    col_nde_label = f"yhat_cf_NDE_{TARGET_GROUP_NAME}"
    df_cf_nde[col_nde_proba] = cf_nde_proba
    df_cf_nde[col_nde_label] = yhat_cf_nde

    out_cf_nde = Path(OUT_CF_NDE_TEMPLATE.format(group=TARGET_GROUP_NAME))
    out_cf_nde.parent.mkdir(parents=True, exist_ok=True)
    print(f"Saving NDE-world (A <- {TARGET_GROUP_NAME}, M <- M_ref) to {out_cf_nde} ...")
    df_cf_nde.to_csv(out_cf_nde, index=False)

    print("Done.")

