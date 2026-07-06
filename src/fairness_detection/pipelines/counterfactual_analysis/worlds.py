"""Counterfactual world construction.

Builds the factual, CF-reference, TE, and direct-effect (SE/NDE) worlds
used by the counterfactual fairness analysis pipeline.
"""

import pandas as pd

from fairness_detection.pipelines.counterfactual_analysis.config import COUNTRY_ABBREV


def derive_ref_name(ref_A: dict[str, str], A_COLS: list[str]) -> str:
    """Derive short reference name from ref_A using COUNTRY_ABBREV.

    Only uses keys present in A_COLS, so works for both single-sided
    (``["from_country"]``) and dual-sided configurations.
    Falls back to stripping spaces if a country is not in the mapping.
    """
    parts = [ref_A[col] for col in A_COLS if col in ref_A]
    return "".join(COUNTRY_ABBREV.get(c, c.replace(" ", "")) for c in parts)


def build_default_ref_A(A_COLS: list[str]) -> dict[str, str]:
    """Build default reference A dict from A_COLS."""
    return {col: "United States" for col in A_COLS}


def build_target_A(tg: dict, A_COLS: list[str]) -> dict[str, str]:
    """Extract target A values matching A_COLS from a config entry."""
    return {col: tg[col] for col in A_COLS}


def build_cf_world_ref(
    df: pd.DataFrame,
    model_M,
    ref_A: dict[str, str],
    A_COLS: list[str],
    M_COLS: list[str],
    x_cols_for_M: list[str],
) -> pd.DataFrame:
    """Build CF world under A <- ref_A, recomputing M where A changed."""
    df_cf = df.copy()

    for col in A_COLS:
        df_cf[col] = ref_A[col]

    X_M_cf = df_cf[A_COLS + x_cols_for_M]
    M_cf = model_M.predict(X_M_cf)
    if M_cf.ndim == 1:
        M_cf = M_cf.reshape(-1, 1)

    # Start from factual mediators
    df_cf[M_COLS] = df[M_COLS].values

    # Only overwrite mediator where the protected attribute actually changed
    for j, (a_col, m_col) in enumerate(zip(A_COLS, M_COLS)):
        mask = df[a_col] != ref_A[a_col]
        df_cf.loc[mask, m_col] = M_cf[mask, j]

    return df_cf


def build_cf_world_te(
    df: pd.DataFrame,
    model_M,
    target_A: dict[str, str],
    A_COLS: list[str],
    M_COLS: list[str],
    x_cols_for_M: list[str],
) -> pd.DataFrame:
    """Build TE world: A <- target, M <- M_{A<-target} (with masking).

    Paper §3.3: rows where factual A already equals the target keep their
    factual M unchanged — only rows whose A actually changed get the
    counterfactual mediator value from f_M_hat.
    """
    df_te = df.copy()

    for col in A_COLS:
        df_te[col] = target_A[col]

    X_M_te = df_te[A_COLS + x_cols_for_M]
    M_te = model_M.predict(X_M_te)
    if M_te.ndim == 1:
        M_te = M_te.reshape(-1, 1)

    # Start from factual mediators
    df_te[M_COLS] = df[M_COLS].values

    # Only overwrite mediator where the protected attribute actually changed
    for j, (a_col, m_col) in enumerate(zip(A_COLS, M_COLS)):
        mask = df[a_col] != target_A[a_col]
        df_te.loc[mask, m_col] = M_te[mask, j]

    return df_te


def build_cf_world_direct_effect(
    df_ref: pd.DataFrame,
    target_A: dict[str, str],
    A_COLS: list[str],
) -> pd.DataFrame:
    """Build direct-effect world: A <- target, M frozen from reference world.

    Depending on the metrics naming in use, this is the SE or NDE world.
    """
    df_de = df_ref.copy()
    for col in A_COLS:
        df_de[col] = target_A[col]
    return df_de
