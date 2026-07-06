"""GNN-adapted mediator model constants and helpers.

Provides GNN-specific column mappings so the frozen mediator pipeline
(fit_mediator_model.py) can work with Multi-GNN formatted predictions.
"""

import logging

import pandas as pd

from fairness_detection.models.scm.fit_mediator_model import (  # noqa: F401
    A_COLS,
    M_COLS,
    build_model_M,
    evaluate_model_M,
    load_or_fit_model_M,
)

log = logging.getLogger(__name__)

# Column rename map: GNN formatted → raw Kaggle (what mediator expects)
# NOTE: from_id / to_id are intentionally NOT renamed — they are integer
# node IDs (from pd.factorize) needed by _collect_node_values() for graph
# perturbation.  Real "From Bank" / "To Bank" strings are joined separately
# via add_bank_names().
GNN_TO_RAW_COLS = {
    "Timestamp": "Timestamp_sec",
    "Amount Sent": "Amount Paid",
    "Sent Currency": "Payment Currency",
}

# GNN-adapted versions of the mediator constants (after renaming + bank join)
# "From Bank" / "To Bank" are real bank-name strings joined from the extended
# transactions CSV, matching the original XGB mediator features.
X_COLS_FOR_M_GNN = [
    "Timestamp_sec",
    "Amount Received",
    "Amount Paid",
    "Payment Format",
    "Received Currency",
    "Payment Currency",
    "From Bank",
    "To Bank",
]

NUMERIC_BASE_GNN = ["Timestamp_sec", "Amount Received", "Amount Paid"]


def rename_gnn_columns(df):
    """Rename GNN formatted columns to raw Kaggle names expected by the mediator."""
    return df.rename(
        columns={k: v for k, v in GNN_TO_RAW_COLS.items() if k in df.columns}
    )


def add_bank_names(df: pd.DataFrame, extended_transactions_path: str) -> pd.DataFrame:
    """Join real ``From Bank`` / ``To Bank`` strings from the extended transactions CSV.

    The GNN formatted CSV only has integer ``from_id`` / ``to_id`` (factorized
    account keys).  The mediator model needs the original bank-name strings to
    match the reference (XGBoost) implementation.

    ``EdgeID`` in the formatted CSV equals the row index in the original
    extended transactions CSV (assigned before Timestamp sorting in
    ``format_extended_kaggle.py``), so we use it as a join key.
    """
    raw = pd.read_csv(extended_transactions_path, dtype=str, usecols=["From Bank", "To Bank"])

    # EdgeID maps to the row position in the raw extended CSV.
    # The formatted CSV is sorted by Timestamp, so we must sort by EdgeID
    # first, assign bank names by position, then restore the original order.
    orig_order = df.index.copy()
    df = df.sort_values("EdgeID").reset_index(drop=True)

    if len(df) != len(raw):
        log.warning(
            "EdgeID count (%d) != extended CSV rows (%d); joining by EdgeID value",
            len(df), len(raw),
        )
        # Fallback: use EdgeID as an explicit integer index into the raw CSV
        edge_ids = df["EdgeID"].astype(int).values
        df["From Bank"] = raw["From Bank"].iloc[edge_ids].values
        df["To Bank"] = raw["To Bank"].iloc[edge_ids].values
    else:
        df["From Bank"] = raw["From Bank"].values
        df["To Bank"] = raw["To Bank"].values

    # Restore original row order
    df.index = orig_order
    df = df.sort_index()

    log.info(
        "Joined From Bank / To Bank from %s (%d rows)",
        extended_transactions_path, len(df),
    )
    return df
