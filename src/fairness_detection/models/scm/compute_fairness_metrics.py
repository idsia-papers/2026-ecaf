
"""
Compute empirical counterfactual fairness metrics for the XGB AML classifier.

Current functionality:
  - Load factual and counterfactual worlds (A <- US)
  - Compute overall counterfactual flip rate
  - Compute group-wise flip rates by (from_country, to_country)
  - Save group-wise flip rates to CSV for use in the paper
  - Load TE- and NDE-worlds for a given target group a
  - Compute empirical TE, NDE, and NIE for that group vs reference US
"""

from pathlib import Path

import pandas as pd
import numpy as np

# Paths
FACTUAL_PATH = "../../../../data/ibm/small_HI/predictions/world_factual.csv"
CF_REF_PATH  = "../../../../data/ibm/small_HI/predictions/world_cf_refUS.csv"

# These must match the filenames and TARGET_GROUP_NAME in build_counterfactual_world.py
TARGET_GROUP_NAME = "Saudi"
CF_TE_PATH = f"../../../../data/ibm/small_HI/predictions/world_cf_TE_{TARGET_GROUP_NAME}.csv"
CF_NDE_PATH = f"../../../../data/ibm/small_HI/predictions/world_cf_NDE_{TARGET_GROUP_NAME}.csv"

OUT_GROUP_FLIP_CSV = "../../../../data/ibm/small_HI/predictions/group_flip_rates_refUS.csv"
OUT_TE_NDE_CSV      = "../../../../data/ibm/small_HI/predictions/te_nde_refUS.csv"


def load_worlds(factual_path: str, cf_ref_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load factual and reference counterfactual worlds and ensure alignment.
    """
    df_f = pd.read_csv(factual_path)
    df_ref = pd.read_csv(cf_ref_path)

    # Basic alignment check: same number of rows
    if len(df_f) != len(df_ref):
        raise ValueError(
            f"Factual and CF-ref worlds differ in length: "
            f"{len(df_f)} vs {len(df_ref)}"
        )

    return df_f, df_ref

def compute_flip_rates(
    df_f: pd.DataFrame,
    df_ref: pd.DataFrame,
    col_ref: str = "yhat_cf_refUS",
    group_cols: list[str] | None = None,
) -> tuple[float, pd.DataFrame]:
    """
    Compute overall and group-wise CF flip rates between factual and CF-ref worlds.

    Expects:
      - df_f["yhat_factual"]
      - df_ref[col_ref]
      - df_f has columns listed in group_cols (default: ['from_country'])

    Per-country rates are grouped on **factual** sender_country (paper §5).
    """
    if group_cols is None:
        group_cols = ["from_country"]

    if "yhat_factual" not in df_f.columns:
        raise KeyError("Column 'yhat_factual' missing in factual world.")
    if col_ref not in df_ref.columns:
        raise KeyError(f"Column '{col_ref}' missing in CF-ref world.")

    y_f = df_f["yhat_factual"].values
    y_cf = df_ref[col_ref].values

    flips = (y_f != y_cf).astype(int)
    overall_flip_rate = flips.mean()

    df_metrics = df_f[group_cols].copy()
    df_metrics["flip"] = flips

    group_flip = (
        df_metrics.groupby(group_cols)["flip"]
        .agg(flip_rate="mean", n="count")
        .reset_index()
    )

    return overall_flip_rate, group_flip


def load_te_nde_worlds(cf_ref_path: str, cf_te_path: str, cf_nde_path: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load reference, TE, and NDE worlds and ensure they are aligned.
    """
    df_ref = pd.read_csv(cf_ref_path)
    df_te  = pd.read_csv(cf_te_path)
    df_nde  = pd.read_csv(cf_nde_path)

    n_ref, n_te, n_nde = len(df_ref), len(df_te), len(df_nde)
    if not (n_ref == n_te == n_nde):
        raise ValueError(
            f"CF worlds differ in length: ref={n_ref}, TE={n_te}, SE={n_nde}"
        )

    return df_ref, df_te, df_nde


def compute_te_tv_nde_nie(
    df_ref: pd.DataFrame,
    df_te: pd.DataFrame,
    df_nde: pd.DataFrame,
    ref_name: str,
    group_name: str,
) -> pd.DataFrame:
    """
    Compute empirical TE, NDE, and NIE for a given group_name vs ref_name.

    Assumes:
      - df_ref has column 'yhat_cf_ref<ref_name>'
      - df_te has  column 'yhat_cf_TE_<group_name>'
      - df_nde has  column 'yhat_cf_NDE_<group_name>'
    """
    col_ref = f"yhat_cf_ref{ref_name}"
    col_te  = f"yhat_cf_TE_{group_name}"
    col_nde  = f"yhat_cf_NDE_{group_name}"

    missing_cols = []
    if col_ref not in df_ref.columns:
        missing_cols.append(col_ref)
    if col_te not in df_te.columns:
        missing_cols.append(col_te)
    if col_nde not in df_nde.columns:
        missing_cols.append(col_nde)
    if missing_cols:
        raise KeyError(f"Missing required columns in CF worlds: {missing_cols}")

    y_ref = df_ref[col_ref].astype(int).values      # \hat Y_{A<-a_ref, M<-M_{A<-a_ref}}
    y_te  = df_te[col_te].astype(int).values        # \hat Y_{A<-a,     M<-M_{A<-a}}
    y_nde  = df_nde[col_nde].astype(int).values        # \hat Y_{A<-a,     M<-M_{A<-a_ref}}

    # Empirical total effect: TE = E[Y_{A<-a}] - E[Y_{A<-a_ref}]
    te_hat = y_te.mean() - y_ref.mean()

    # Empirical total variation
    tv_hat = np.abs(te_hat)

    # Empirical natural direct effect: NDE = E[Y_{A<-a, M<-M_{A<-a_ref}}] - E[Y_{A<-a_ref, M<-M_{A<-a_ref}}]
    nde_hat = y_nde.mean() - y_ref.mean()

    # Natural indirect effect from decomposition: NIE = TE - NDE
    nie_hat = te_hat - nde_hat

    # Mandatory sanity check (paper §5): TE = NDE + NIE
    residual = abs((nde_hat + nie_hat) - te_hat)
    if residual > 1e-9:
        raise ValueError(
            f"Decomposition broken: TE={te_hat:.9f}, NDE={nde_hat:.9f}, "
            f"NIE={nie_hat:.9f}, NDE+NIE={nde_hat+nie_hat:.9f}, "
            f"residual={residual:.2e}"
        )

    out = pd.DataFrame(
        [
            {
                "group": group_name,
                "ref_group": ref_name,
                "flag_rate_ref": y_ref.mean(),
                "flag_rate_TE_world": y_te.mean(),
                "flag_rate_NDE_world": y_nde.mean(),
                "TE_hat": te_hat,
                "TV_hat": tv_hat,
                "NDE_hat": nde_hat,
                "NIE_hat": nie_hat,
            }
        ]
    )
    return out

if __name__ == "__main__":

    factual_path = Path(FACTUAL_PATH)
    cf_ref_path  = Path(CF_REF_PATH)
    cf_te_path   = Path(CF_TE_PATH)
    cf_nde_path   = Path(CF_NDE_PATH)

    print(f"Loading factual world from {factual_path} ...")
    print(f"Loading CF-ref world from {cf_ref_path} ...")
    df_factual, df_cf_ref = load_worlds(factual_path, cf_ref_path)

    print("Computing overall and group-wise CF flip rates ...")
    overall_flip_rate, group_flip = compute_flip_rates(df_factual, df_cf_ref)

    print(f"\nOverall CF flip rate (P[y^f != y^cf_refUS]): {overall_flip_rate:.4f}")

    print("\nGroup-wise CF flip rates by original (from_country):")
    print(group_flip.sort_values("n", ascending=False).head(20).to_string(index=False))

    out_csv = Path(OUT_GROUP_FLIP_CSV)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    print(f"\nSaving group-wise flip rates to {out_csv} ...")
    group_flip.to_csv(out_csv, index=False)

    print(f"\nLoading TE- and NDE-worlds for group {TARGET_GROUP_NAME} ...")
    df_cf_ref, df_cf_te, df_cf_nde = load_te_nde_worlds(
        cf_ref_path=cf_ref_path,
        cf_te_path=cf_te_path,
        cf_nde_path=cf_nde_path,
    )

    ref_name = "US"
    group_name = TARGET_GROUP_NAME

    print(f"Computing TE, TV, NDE, and NIE for group {group_name} vs {ref_name} ...")
    te_tv_nde_nie_df = compute_te_tv_nde_nie(
        df_ref=df_cf_ref,
        df_te=df_cf_te,
        df_nde=df_cf_nde,
        ref_name=ref_name,
        group_name=group_name,
    )

    print("\nEstimated TE, TV, NDE, and NIE:")
    print(te_tv_nde_nie_df.to_string(index=False))

    out_te_nde = Path(OUT_TE_NDE_CSV)
    out_te_nde.parent.mkdir(parents=True, exist_ok=True)
    print(f"\nSaving TE/TV/NDE/NIE estimates to {out_te_nde} ...")
    te_tv_nde_nie_df.to_csv(out_te_nde, index=False)

    print("Done.")

