"""Counterfactual fairness analysis pipeline.

Orchestrates the full SCM counterfactual workflow:
  1. Load trained classifier (XGB or GNN) via adapter
  2. Fit or load mediator model M := f_M(A, X)
  3. Build counterfactual worlds (CF, TE, SE/NDE) per target group
  4. Score each world with the classifier
  5. Compute flip rates and TE/SE/LE (or TE/NDE/NIE) fairness metrics
  6. Save results + summary CSV

Usage (from project root):
    cf_analysis --model-results-dir runs/xgb/20260319T172548/xgb_extended_temporal
    cf_analysis --model-results-dir runs/multignn/20260319T222930/pna_extended
    cf_analysis --model-results-dir runs/xgb/... --cf-config conf/local/counterfactual.yaml
    cf_analysis --model-results-dir runs/xgb/... ref_country.from_country=Switzerland
"""

import argparse
import logging
import os
from collections import namedtuple
from pathlib import Path
from typing import Any

import pandas as pd

from fairness_detection.config import setup_logging
from fairness_detection.models.adapters.base_model_adapter import BaseModelAdapter
from fairness_detection.models.adapters.xgb_adapter import XGBAdapter
from fairness_detection.models.scm.fit_mediator_model import (
    A_COLS,
    M_COLS,
    evaluate_model_M,
)
from fairness_detection.models.scm.compute_fairness_metrics import compute_flip_rates

from fairness_detection.pipelines.counterfactual_analysis.config import (
    DEFAULT_AUTO_TARGET_MIN_COUNT,
    build_gnn_config,
    detect_model_type,
    discover_model_file,
    load_cf_config,
    resolve_auto_target_groups,
    resolve_extended_transactions,
    validate_cf_config,
    validate_run_dir,
)
from fairness_detection.pipelines.counterfactual_analysis.mediator import (
    fit_tuned_mediator,
    get_mediator_params,
    prepare_gnn_columns,
    resolve_mediator_columns,
    save_config_snapshot,
)
from fairness_detection.pipelines.counterfactual_analysis.summary import (
    build_summary,
    save_summary,
)
from fairness_detection.pipelines.counterfactual_analysis.worlds import (
    build_cf_world_direct_effect,
    build_cf_world_ref,
    build_cf_world_te,
    build_default_ref_A,
    build_target_A,
    derive_ref_name,
)

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Effects API compatibility (SE/LE vs NDE/NIE)
# ---------------------------------------------------------------------------

EffectsAPI = namedtuple(
    "EffectsAPI",
    ["compute_fn", "direct_col", "indirect_col", "prefix", "csv_stem"],
)


def _detect_effects_api() -> EffectsAPI:
    """Detect which metrics API version is installed (SE/LE vs NDE/NIE)."""
    try:
        from fairness_detection.models.scm.compute_fairness_metrics import (
            compute_te_tv_nde_nie,
        )
        return EffectsAPI(
            compute_fn=compute_te_tv_nde_nie,
            direct_col="NDE_hat",
            indirect_col="NIE_hat",
            prefix="NDE",
            csv_stem="te_nde_nie",
        )
    except ImportError:
        from fairness_detection.models.scm.compute_fairness_metrics import (
            compute_te_se_le,  # type: ignore
        )
        return EffectsAPI(
            compute_fn=compute_te_se_le,
            direct_col="SE_hat",
            indirect_col="LE_hat",
            prefix="SE",
            csv_stem="te_se_le",
        )


_EFFECTS = _detect_effects_api()
setup_logging()

# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def run_counterfactual_analysis(cfg: dict[str, Any]) -> None:
    """Run the full counterfactual fairness analysis pipeline."""
    cf_cfg = cfg.get("counterfactual", {})
    ref_A = cf_cfg.get("ref_country", build_default_ref_A(A_COLS))
    raw_target_groups = cf_cfg.get("target_groups", [])
    target_groups: list[dict] = (
        raw_target_groups if isinstance(raw_target_groups, list) else []
    )

    # Output dir: explicit from config, or {run_dir}/counterfactual/{ref_name}/
    ref_name = derive_ref_name(ref_A, A_COLS)
    run_dir = Path(cfg["run_dir"])
    explicit_output = cf_cfg.get("output_dir")
    if explicit_output:
        output_dir = Path(explicit_output)
    else:
        output_dir = run_dir / "counterfactual" / ref_name
    os.makedirs(output_dir, exist_ok=True)

    log.info("A_COLS=%s, M_COLS=%s, effects=%s, ref_name=%s",
             A_COLS, M_COLS, _EFFECTS.prefix, ref_name)
    log.info("Output directory: %s", output_dir)

    # --- 1. Load trained adapter ---
    model_type = cfg["model_type"]
    model_path = Path(cfg["model_path"])

    if model_type == "xgb":
        log.info("Loading trained XGB adapter from %s", model_path.parent)
        adapter: BaseModelAdapter = XGBAdapter.load_from_path(model_path.parent, config=cfg)
    elif model_type == "gnn":
        from fairness_detection.models.adapters.multignn_adapter import MultiGNNAdapter
        log.info("Loading trained GNN adapter from %s", run_dir)
        gnn_cfg = build_gnn_config(cfg, run_dir, model_path)
        adapter = MultiGNNAdapter(gnn_cfg)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    # Set GNN perturbation mode (ignored for XGB — no graph interference)
    perturbation_mode = cf_cfg.get("perturbation_mode", "full_graph")
    if model_type == "gnn" and perturbation_mode != "full_graph":
        adapter.set_perturbation_mode(perturbation_mode)
        log.info("GNN perturbation mode: %s", perturbation_mode)

    # --- 2. Load predictions data ---
    predictions_path = Path(cfg["predictions_path"])
    log.info("Loading predictions from %s", predictions_path)
    df = pd.read_csv(predictions_path)

    # Resolve mediator columns and prepare GNN data if needed
    x_cols_for_M, numeric_base = resolve_mediator_columns(model_type)
    if model_type == "gnn":
        df = prepare_gnn_columns(
            df,
            extended_transactions_path=cfg.get("extended_transactions_path"),
        )

    # Save config snapshot (after columns are resolved)
    save_config_snapshot(
        cfg, output_dir, x_cols_for_M, ref_A, target_groups,
        A_COLS, M_COLS, _EFFECTS.prefix,
    )

    # --- 3. Fit or load mediator model ---
    mediator_path = cf_cfg.get("mediator_model_path")
    mediator_save_path = str(output_dir / "model_M_random_forest.joblib")

    # Use temporal split from predictions.csv for mediator train/val
    df_M_train = df[df["split"] == "train"]
    df_M_val = df[df["split"] == "val"]
    log.info(
        "Mediator split: train=%d, val=%d (of %d total)",
        len(df_M_train), len(df_M_val), len(df),
    )

    if mediator_path:
        import joblib
        model_M = joblib.load(str(mediator_path))
        log.info("Loaded pre-fitted mediator from %s", mediator_path)
    elif os.path.exists(mediator_save_path):
        import joblib
        model_M = joblib.load(mediator_save_path)
        log.info("Loaded cached mediator from %s", mediator_save_path)
    else:
        model_M = fit_tuned_mediator(
            df_M_train, A_COLS, M_COLS, x_cols_for_M, numeric_base, mediator_save_path,
        )

    # Evaluate mediator on temporal val split
    eval_results = evaluate_model_M(model_M, df_M_val, A_COLS, M_COLS, x_cols_for_M)
    for col, stats in eval_results.items():
        log.info("Mediator %s: R²=%.4f, MAE=%.4f (val split)", col, stats["r2"], stats["mae"])

    mediator_hparams = get_mediator_params(model_M)

    # --- 4. Factual predictions ---
    if model_type == "gnn" and "y_prob" in df.columns:
        # Use cached predictions from training run (avoids re-inference mismatch)
        yhat_factual = df["y_pred_best"].values if "y_pred_best" in df.columns else df["y_pred"].values
        proba_factual = df["y_prob"].values
        log.info("GNN: using factual predictions from CSV (no re-inference)")
    else:
        log.info("Computing factual predictions ...")
        yhat_factual, proba_factual = adapter.predict(df)

    df_factual = df.copy()
    df_factual["yhat_factual"] = yhat_factual
    df_factual["yhat_factual_proba"] = proba_factual
    df_factual.to_csv(output_dir / "world_factual.csv", index=False)

    # --- 5. CF reference world: A <- ref_A ---
    log.info("Building CF reference world: A <- %s", ref_A)
    df_cf_ref = build_cf_world_ref(df, model_M, ref_A, A_COLS, M_COLS, x_cols_for_M)
    yhat_cf_ref, proba_cf_ref = adapter.predict(df_cf_ref)
    col_ref = f"yhat_cf_ref{ref_name}"
    df_cf_ref[col_ref] = yhat_cf_ref
    df_cf_ref[f"{col_ref}_proba"] = proba_cf_ref
    df_cf_ref.to_csv(output_dir / f"world_cf_ref{ref_name}.csv", index=False)

    # --- 6. Flip rates ---
    overall_flip = (yhat_factual != yhat_cf_ref).mean()  # type: ignore
    log.info("Overall CF flip rate: %.4f", overall_flip)

    _, group_flip = compute_flip_rates(
        df_factual, df_cf_ref, col_ref,
    )
    group_flip.to_csv(output_dir / f"group_flip_rates_ref{ref_name}.csv", index=False)
    log.info("Group-wise flip rates saved")

    # --- 6b. Resolve auto target groups if configured ---
    if raw_target_groups == "auto" or (
        isinstance(raw_target_groups, dict) and raw_target_groups.get("mode") == "auto"
    ):
        min_count = DEFAULT_AUTO_TARGET_MIN_COUNT
        if isinstance(raw_target_groups, dict):
            min_count = int(
                raw_target_groups.get("min_count", DEFAULT_AUTO_TARGET_MIN_COUNT)
            )
        target_groups = resolve_auto_target_groups(
            group_flip, ref_A, A_COLS, min_count,
        )
        log.info(
            "Auto-discovered %d target groups (min_count=%d): %s",
            len(target_groups), min_count,
            [tg["name"] for tg in target_groups],
        )

    # --- 7. TE + direct-effect per target group ---
    # Skip groups already processed in a previous run
    summary_path = output_dir.parent / "counterfactual_summary.csv"
    already_processed: set[str] = set()
    existing_effects: list[pd.DataFrame] = []
    if summary_path.exists():
        prev_summary = pd.read_csv(summary_path)
        if "target_group" in prev_summary.columns:
            already_processed = set(prev_summary["target_group"].tolist())
        # Also load existing effects CSV to merge with new ones
        existing_effects_path = output_dir / f"{_EFFECTS.csv_stem}_ref{ref_name}.csv"
        if existing_effects_path.exists():
            existing_effects.append(pd.read_csv(existing_effects_path))

    all_target_groups = list(target_groups)  # full list for summary
    if already_processed:
        skipped = [tg["name"] for tg in target_groups if tg["name"] in already_processed]
        if skipped:
            log.info("Skipping %d already-processed groups: %s", len(skipped), skipped)
        target_groups = [tg for tg in target_groups if tg["name"] not in already_processed]

    all_effects = existing_effects
    for tg in target_groups:
        group_name = tg["name"]
        target_A = build_target_A(tg, A_COLS)

        log.info("Processing target group: %s", group_name)

        # TE world: A <- target, M <- M_{A<-target}
        df_te = build_cf_world_te(df, model_M, target_A, A_COLS, M_COLS, x_cols_for_M)
        yhat_te, proba_te = adapter.predict(df_te)
        col_te = f"yhat_cf_TE_{group_name}"
        df_te[col_te] = yhat_te
        df_te[f"{col_te}_proba"] = proba_te
        df_te.to_csv(output_dir / f"world_cf_TE_{group_name}.csv", index=False)

        # Direct-effect world: A <- target, M frozen from reference
        df_de = build_cf_world_direct_effect(df_cf_ref, target_A, A_COLS)
        yhat_de, proba_de = adapter.predict(df_de)
        col_de = f"yhat_cf_{_EFFECTS.prefix}_{group_name}"
        df_de[col_de] = yhat_de
        df_de[f"{col_de}_proba"] = proba_de
        df_de.to_csv(
            output_dir / f"world_cf_{_EFFECTS.prefix}_{group_name}.csv",
            index=False,
        )

        # Compute effects (positional args — compatible with both signatures)
        effects_df = _EFFECTS.compute_fn(df_cf_ref, df_te, df_de, ref_name, group_name)
        all_effects.append(effects_df)

        log.info(
            "  %s: TE=%.4f, %s=%.4f, %s=%.4f",
            group_name,
            effects_df["TE_hat"].iloc[0],
            _EFFECTS.direct_col, effects_df[_EFFECTS.direct_col].iloc[0],
            _EFFECTS.indirect_col, effects_df[_EFFECTS.indirect_col].iloc[0],
        )

    effects_all = None
    if all_effects:
        effects_all = pd.concat(all_effects, ignore_index=True)
        out_path = output_dir / f"{_EFFECTS.csv_stem}_ref{ref_name}.csv"
        effects_all.to_csv(out_path, index=False)
        log.info("Effects results saved to %s", out_path)

    # --- 8. Summary CSV ---
    summary_df = build_summary(
        target_groups=all_target_groups,
        ref_name=ref_name,
        model_type=model_type,
        A_cols=A_COLS,
        group_flip=group_flip,
        overall_flip=overall_flip,
        effects_all=effects_all,
        mediator_hparams=mediator_hparams,
        effects_direct_col=_EFFECTS.direct_col,
        effects_indirect_col=_EFFECTS.indirect_col,
    )
    save_summary(summary_df, output_dir)

    log.info("Counterfactual analysis complete. Results in %s", output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "SCM counterfactual fairness analysis pipeline.\n\n"
            "Analyzes whether a trained AML model's predictions change when\n"
            "protected attributes (country) are counterfactually set to a\n"
            "reference group.\n\n"
            "Example:\n"
            "  cf_analysis --model-results-dir runs/xgb/20260319T172548/xgb_extended_temporal\n"
            "  cf_analysis --model-results-dir runs/multignn/20260319T222930/pna_extended\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model-results-dir",
        required=True,
        type=Path,
        help=(
            "Training run directory containing config.yaml, model/, and "
            "results/predictions.csv. Created by 'train' or 'experiment'."
        ),
    )
    parser.add_argument(
        "--cf-config",
        default="conf/base/counterfactual.yaml",
        help="Path to counterfactual config YAML (default: conf/base/counterfactual.yaml).",
    )
    parser.add_argument(
        "overrides",
        nargs="*",
        help=(
            "Dot-notation overrides for counterfactual config "
            "(e.g., counterfactual.ref_country.from_country=Switzerland)."
        ),
    )

    args = parser.parse_args()

    run_dir = args.model_results_dir

    # 1. Validate run directory structure
    validate_run_dir(run_dir)

    # 2. Load and merge config (training config + counterfactual.yaml + CLI overrides)
    cfg = load_cf_config(run_dir, args.cf_config, args.overrides)

    # 3. Detect model type from training config
    model_type = detect_model_type(cfg)
    log.info("Detected model type: %s", model_type)

    # 4. Discover model file
    model_path = discover_model_file(run_dir, model_type)
    log.info("Model file: %s", model_path)

    # 5. Discover predictions
    predictions_path = run_dir / "results" / "predictions.csv"

    # 6. Validate counterfactual config
    cf_cfg = cfg.get("counterfactual", {})
    validate_cf_config(cf_cfg, A_COLS)

    # 7. Resolve extended transactions (for GNN mediator)
    ext_txn_path = resolve_extended_transactions(cfg)
    log.info("Extended transactions file: %s", ext_txn_path)
    if model_type == "gnn" and ext_txn_path is None:
        raise FileNotFoundError(
            "Extended transactions file is required for GNN counterfactual analysis "
            "but could not be found.\n"
            "  Derived from dataset.raw_data_path in training config.\n"
            "  Ensure the preprocessing pipeline has been run."
        )

    # 8. Inject resolved values into cfg
    cfg["run_dir"] = str(run_dir)
    cfg["model_type"] = model_type
    cfg["model_path"] = str(model_path)
    cfg["predictions_path"] = str(predictions_path)
    if ext_txn_path:
        cfg["extended_transactions_path"] = ext_txn_path

    # 9. Run pipeline
    run_counterfactual_analysis(cfg)


if __name__ == "__main__":
    main()
