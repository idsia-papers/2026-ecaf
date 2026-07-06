"""Build and save a counterfactual analysis summary CSV."""

import logging
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)


def build_summary(
    target_groups: list[dict],
    ref_name: str,
    model_type: str,
    A_cols: list[str],
    group_flip: pd.DataFrame,
    overall_flip: float,
    effects_all: pd.DataFrame | None,
    mediator_hparams: dict[str, object],
    effects_direct_col: str,
    effects_indirect_col: str,
) -> pd.DataFrame:
    """Build a summary DataFrame with one row per target group.

    Args:
        target_groups: List of target group config dicts.
        ref_name: Short reference group name (e.g. "US").
        model_type: "xgb" or "gnn".
        A_cols: Protected attribute column names.
        group_flip: Per-group flip rate DataFrame from compute_flip_rates.
        overall_flip: Overall flip rate scalar.
        effects_all: Concatenated effects DataFrame, or None.
        mediator_hparams: Dict of mediator RF hyperparameters.
        effects_direct_col: Column name for direct effect (NDE_hat or SE_hat).
        effects_indirect_col: Column name for indirect effect (NIE_hat or LE_hat).

    Returns:
        Summary DataFrame.
    """
    rows = []
    for tg in target_groups:
        group_name = tg["name"]
        row: dict[str, object] = {
            "target_group": group_name,
            "ref_group": ref_name,
            "model_type": model_type,
        }

        # Protected attribute values
        for col in A_cols:
            row[col] = tg.get(col, "")

        # Per-group flip rate
        for col in A_cols:
            match = group_flip[group_flip[col] == tg.get(col)]
            if not match.empty:
                row["flip_rate"] = match["flip_rate"].iloc[0]
                row["n"] = int(match["n"].iloc[0])
                break
        else:
            row["flip_rate"] = None
            row["n"] = None

        # Causal effects
        if effects_all is not None and not effects_all.empty:
            eff = effects_all[effects_all["group"] == group_name]
            if not eff.empty:
                row["TE_hat"] = eff["TE_hat"].iloc[0]
                row[effects_direct_col] = eff[effects_direct_col].iloc[0]
                row[effects_indirect_col] = eff[effects_indirect_col].iloc[0]

        # Mediator hyperparameters
        for k, v in mediator_hparams.items():
            row[f"mediator_{k}"] = v

        rows.append(row)

    summary_df = pd.DataFrame(rows)
    summary_df["overall_flip_rate"] = overall_flip
    return summary_df


def save_summary(
    summary_df: pd.DataFrame,
    output_dir: Path,
) -> Path:
    """Save summary CSV as a sibling to the {ref}/ folder.

    Args:
        summary_df: Summary DataFrame from build_summary.
        output_dir: The ref-specific output dir (e.g. .../counterfactual/US/).

    Returns:
        Path to the saved CSV.
    """
    summary_path = output_dir.parent / "counterfactual_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    log.info("Summary saved to %s", summary_path)
    return summary_path
