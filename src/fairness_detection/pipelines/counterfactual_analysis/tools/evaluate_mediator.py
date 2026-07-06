"""Evaluate a pre-fitted mediator model (f_M) on the test set.

Standalone script that loads a mediator saved by cf_analysis and reports
R²/MAE on the temporal test split from predictions.csv.

Usage (from project root):
    python -m fairness_detection.pipelines.counterfactual_analysis.tools.evaluate_mediator \
        --model-results-dir runs/xgb/20260319T172548/xgb_extended_temporal
    python -m fairness_detection.pipelines.counterfactual_analysis.tools.evaluate_mediator \
        --model-results-dir runs/xgb/... \
        --mediator-path runs/xgb/.../counterfactual/US/model_M_random_forest.joblib
    python -m fairness_detection.pipelines.counterfactual_analysis.tools.evaluate_mediator \
        --model-results-dir runs/xgb/... --output mediator_test.csv
"""

import argparse
import logging
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from fairness_detection.config import setup_logging
from fairness_detection.models.scm.fit_mediator_model import (
    A_COLS,
    M_COLS,
    evaluate_model_M,
)
from fairness_detection.pipelines.counterfactual_analysis.config import (
    detect_model_type,
    load_cf_config,
    resolve_extended_transactions,
    validate_run_dir,
)
from fairness_detection.pipelines.counterfactual_analysis.mediator import (
    prepare_gnn_columns,
    resolve_mediator_columns,
)

setup_logging()
log = logging.getLogger(__name__)


def _discover_mediator(run_dir: Path) -> Path:
    """Find a mediator joblib from a prior cf_analysis run."""
    candidates = list(run_dir.glob("counterfactual/*/model_M_random_forest.joblib"))
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise FileNotFoundError(
            f"No mediator model found under {run_dir}/counterfactual/*/.\n"
            f"  Run cf_analysis first, or specify --mediator-path explicitly."
        )
    raise ValueError(
        "Multiple mediator models found:\n"
        + "\n".join(f"  {p}" for p in candidates)
        + "\n  Specify --mediator-path to choose one."
    )


def run_mediator_evaluation(
    run_dir: Path,
    mediator_path: Path,
    model_type: str,
    cfg: dict[str, Any],
    output_path: Path | None = None,
) -> dict[str, dict]:
    """Load mediator and evaluate on test split.

    Args:
        run_dir: Training run directory.
        mediator_path: Path to fitted mediator .joblib.
        model_type: "xgb" or "gnn".
        cfg: Full pipeline config (needed for GNN column prep).
        output_path: If set, save test predictions to this CSV.

    Returns:
        Dict mapping mediator column name to {"r2": float, "mae": float}.
    """
    predictions_path = run_dir / "results" / "predictions.csv"
    log.info("Loading predictions from %s", predictions_path)
    df = pd.read_csv(predictions_path)

    x_cols_for_M, numeric_base = resolve_mediator_columns(model_type)
    if model_type == "gnn":
        ext_txn_path = resolve_extended_transactions(cfg)
        df = prepare_gnn_columns(df, extended_transactions_path=ext_txn_path)

    df_test = df[df["split"] == "test"]
    if df_test.empty:
        raise ValueError(
            "No rows with split=='test' in predictions.csv. "
            "Check that the training pipeline produced a test split."
        )
    log.info("Test set: %d rows (of %d total)", len(df_test), len(df))

    log.info("Loading mediator from %s", mediator_path)
    model_M = joblib.load(mediator_path)

    eval_results = evaluate_model_M(model_M, df_test, A_COLS, M_COLS, x_cols_for_M)

    print(f"\nMediator evaluation on TEST split ({len(df_test)} rows):")
    for col, stats in eval_results.items():
        print(f"  {col}: R² = {stats['r2']:.4f}, MAE = {stats['mae']:.4f}")

    if output_path is not None:
        df_out = df_test.copy()
        X_test = df_out[A_COLS + x_cols_for_M]
        y_pred = model_M.predict(X_test)
        if y_pred.ndim == 1:
            y_pred = y_pred.reshape(-1, 1)
        for j, col in enumerate(M_COLS):
            df_out[f"M_pred_{col}"] = y_pred[:, j]
        df_out.to_csv(output_path, index=False)
        log.info("Test predictions saved to %s", output_path)

    return eval_results


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a pre-fitted mediator model (f_M) on the test set.\n\n"
            "Loads a mediator saved by cf_analysis and reports R²/MAE on\n"
            "the temporal test split from predictions.csv.\n\n"
            "Example:\n"
            "  python -m fairness_detection.pipelines.counterfactual_analysis.tools.evaluate_mediator \\\n"
            "      --model-results-dir runs/xgb/20260319T172548/xgb_extended_temporal\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model-results-dir",
        required=True,
        type=Path,
        help="Training run directory (same as cf_analysis --model-results-dir).",
    )
    parser.add_argument(
        "--mediator-path",
        type=Path,
        default=None,
        help=(
            "Path to pre-fitted mediator .joblib. "
            "If omitted, auto-discovers from {run_dir}/counterfactual/*/."
        ),
    )
    parser.add_argument(
        "--cf-config",
        default="conf/base/counterfactual.yaml",
        help="Counterfactual config YAML (default: conf/base/counterfactual.yaml).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Save test-set predictions (with M_pred_* columns) to this CSV.",
    )
    parser.add_argument(
        "overrides",
        nargs="*",
        help="Dot-notation config overrides.",
    )

    args = parser.parse_args()
    run_dir = args.model_results_dir

    validate_run_dir(run_dir)
    cfg = load_cf_config(run_dir, args.cf_config, args.overrides)
    model_type = detect_model_type(cfg)

    mediator_path = args.mediator_path or _discover_mediator(run_dir)
    log.info("Model type: %s, mediator: %s", model_type, mediator_path)

    run_mediator_evaluation(run_dir, mediator_path, model_type, cfg, args.output)


if __name__ == "__main__":
    main()
