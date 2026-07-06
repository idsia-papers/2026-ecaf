"""Training pipeline — single train + evaluate run.

Usage (from project root):
    PYTHONPATH=external/Multi-GNN python -m fairness_detection.pipelines.training
    PYTHONPATH=external/Multi-GNN python -m fairness_detection.pipelines.training \\
        --config conf/base/parameters.yaml \\
        model.n_epochs=50 model.testing=true

CLI arguments:
    --config PATH       Path to parameters.yaml (default: conf/base/parameters.yaml)
    KEY=VALUE ...       OmegaConf dot-notation overrides, e.g. model.n_epochs=50

Output directory:
    runs/<model_name>/<timestamp>/
        config.yaml      Resolved config snapshot
        model/           Adapter's save_model() target (no-op for Multi-GNN)
        results/
            metrics.json  {"f1": ..., "precision": ..., "recall": ...}
"""

import argparse
import json
import logging
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from fairness_detection.config import load_config, setup_logging
from fairness_detection.datasets import get_dataset_class
from fairness_detection.models.adapters import get_model_adapter

log = logging.getLogger(__name__)


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description="Train and evaluate an AML GNN model.")
    parser.add_argument(
        "--config",
        default="conf/base/parameters.yaml",
        help="Path to parameters.yaml",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Path to a run directory (e.g. runs/multignn/20260316T185030). "
        "Loads config.yaml from that run and sets inference=true automatically.",
    )
    args, overrides = parser.parse_known_args()
    return args, overrides


def train_and_evaluate(cfg: DictConfig) -> dict[str, float]:
    """Orchestrate one full train + evaluate cycle.

    Args:
        cfg: Fully merged DictConfig (from load_config).

    Returns:
        Metrics dict from adapter.evaluate().
    """
    # 1. Resolve output_dir (fires the ${timestamp:} resolver once, pinning the value)
    output_dir = Path(cfg.output_dir)
    (output_dir / "model").mkdir(parents=True, exist_ok=True)
    (output_dir / "results").mkdir(parents=True, exist_ok=True)
    log.info("Output directory: %s", output_dir)

    # 2. Save resolved config snapshot before training starts
    OmegaConf.save(cfg, output_dir / "config.yaml", resolve=True)

    # 3. Prepare dataset — triggers preprocessing pipeline if formatted CSV is missing
    DatasetClass = get_dataset_class(cfg.dataset_name)
    dataset_config = OmegaConf.to_container(cfg.dataset, resolve=True)
    dataset = DatasetClass(dataset_config) # type: ignore
    log.info("Preparing dataset '%s' ...", cfg.dataset_name)
    dataset.load_formatted()

    # 4. Instantiate model adapter
    AdapterClass = get_model_adapter(cfg.model_name)
    model_config = OmegaConf.to_container(cfg.model, resolve=True)
    assert isinstance(model_config, dict)
    model_config["output_dir"] = str(output_dir)
    model_config["pipeline"] = dataset_config.get("pipeline", "extended")  # type: ignore[union-attr]
    model_config["processed_base_dir"] = str(dataset.formatted_path.parent.parent)
    adapter = AdapterClass(model_config)
    log.info("Model adapter: %s", adapter.model_name)

    # 5. Train (skip when inference-only)
    if not model_config.get("inference", False):
        log.info("Starting training ...")
        adapter.fit()
    else:
        log.info("Inference-only mode — skipping training, loading from checkpoint.")
        adapter._load_data()

    # 6. Evaluate (also caches predictions for get_predictions_df)
    log.info("Evaluating ...")
    metrics = adapter.evaluate()
    log.info("Test metrics: %s", metrics)

    # 7. Save results
    results_path = output_dir / "results" / "metrics.json"
    results_path.write_text(json.dumps(metrics, indent=2))
    log.info("Metrics saved to %s", results_path)

    # 8. Save predictions CSV (for counterfactual pipeline)
    if hasattr(adapter, "get_predictions_df"):
        pred_df = adapter.get_predictions_df()
        pred_path = output_dir / "results" / "predictions.csv"
        pred_df.to_csv(pred_path, index=False)
        log.info("Predictions saved to %s", pred_path)

    # 9. Save model artifact (no-op for MultiGNNAdapter unless save_model=true in config)
    adapter.save_model(str(output_dir / "model"))

    return metrics


def main():
    args, overrides = parse_args()
    setup_logging()

    if args.checkpoint:
        # Load config from the checkpoint run directory
        run_dir = Path(args.checkpoint)
        config_path = run_dir / "config.yaml"
        if not config_path.exists():
            log.error("No config.yaml found in %s", run_dir)
            raise SystemExit(1)
        cfg = OmegaConf.load(config_path)
        assert isinstance(cfg, DictConfig)
        # Force inference mode and point output to the same run dir
        OmegaConf.update(cfg, "model.inference", True)
        OmegaConf.update(cfg, "output_dir", str(run_dir))
        # Apply any CLI overrides on top
        if overrides:
            cli_cfg = OmegaConf.from_dotlist(overrides)
            cfg = OmegaConf.merge(cfg, cli_cfg)  # type: ignore[assignment]
    else:
        cfg = load_config(args.config, cli_overrides=overrides)

    train_and_evaluate(cfg) # type: ignore

if __name__ == "__main__":
    main()
