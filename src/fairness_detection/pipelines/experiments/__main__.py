"""Experiment sweep pipeline — run named experiments from a YAML grid.

Usage (from project root):
    # Run all experiments:
    PYTHONPATH=external/Multi-GNN python -m fairness_detection.pipelines.experiments

    # Run specific named experiments:
    PYTHONPATH=external/Multi-GNN python -m fairness_detection.pipelines.experiments \\
        --names baseline emlps_enabled

    # Custom config paths:
    PYTHONPATH=external/Multi-GNN python -m fairness_detection.pipelines.experiments \\
        --config conf/base/parameters.yaml \\
        --experiments conf/base/experiments.yaml

Output:
    runs/<model>/<timestamp>/<exp_name>/  — per-experiment artifacts (same layout as
                                            training pipeline output)
    runs/experiments_summary_<timestamp>.csv — aggregated results table
"""

import argparse
import csv
import logging
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from fairness_detection.config import load_config, materialize_refs, setup_logging
from fairness_detection.pipelines.training.__main__ import train_and_evaluate

log = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run named experiment sweep.")
    parser.add_argument(
        "--config",
        default="conf/base/parameters.yaml",
        help="Path to parameters.yaml",
    )
    parser.add_argument(
        "--experiments",
        default="conf/base/experiments.yaml",
        help="Path to experiments.yaml",
    )
    parser.add_argument(
        "--names",
        nargs="*",
        default=None,
        metavar="NAME",
        help="Run only these named experiments. Default: run all.",
    )
    return parser.parse_args()


def build_run_config(base_cfg: DictConfig, experiment: DictConfig) -> DictConfig:
    """Produce a per-experiment config by merging overrides onto base_cfg.

    The experiment's output_dir is set to <base_output_dir>/<experiment_name>
    so each run gets its own subdirectory within the sweep's timestamped folder.

    Args:
        base_cfg: The fully merged base config (from load_config).
        experiment: One entry from experiments.yaml (has .name and .overrides).

    Returns:
        A new DictConfig with overrides applied and output_dir scoped to the
        experiment name.
    """
    # Deep copy via merge with empty dict
    run_cfg = OmegaConf.merge(base_cfg, {})

    overrides: dict = OmegaConf.to_container(experiment.get("overrides", {})) or {}  # type: ignore[assignment]
    if overrides:
        # Apply model_name/dataset_name first so resolver picks up the new name
        if "model_name" in overrides:
            OmegaConf.update(run_cfg, "model_name", overrides.pop("model_name"))
        if "dataset_name" in overrides:
            OmegaConf.update(run_cfg, "dataset_name", overrides.pop("dataset_name"))
        # Resolve model/dataset from (possibly updated) names
        materialize_refs(run_cfg)  # type: ignore[arg-type]
        # Apply remaining field-level overrides (OmegaConf.update interprets dots as nesting)
        for k, v in overrides.items():
            OmegaConf.update(run_cfg, k, v)
    else:
        materialize_refs(run_cfg)  # type: ignore[arg-type]

    # Append experiment name to output_dir for unique per-run artifacts
    base_output_dir = OmegaConf.select(run_cfg, "output_dir")
    OmegaConf.update(
        run_cfg,
        "output_dir",
        f"{base_output_dir}/{experiment.name}",
        merge=False,
    )

    return run_cfg # type: ignore


def run_experiments(
    config_path: str,
    experiments_path: str,
    experiment_names: list[str] | None = None,
) -> list[dict]:
    """Run all (or selected) named experiments and return aggregated results.

    Args:
        config_path: Path to parameters.yaml.
        experiments_path: Path to experiments.yaml.
        experiment_names: If given, only run experiments whose name is in this list.

    Returns:
        List of result dicts, one per experiment:
            {"name": str, "status": "ok"|"error", **metrics_or_error}
    """
    setup_logging()
    base_cfg = load_config(config_path)
    exp_yaml = OmegaConf.load(experiments_path)
    experiments_local = Path("conf/local") / Path(experiments_path).name
    if experiments_local.exists():
        exp_yaml = OmegaConf.merge(exp_yaml, OmegaConf.load(experiments_local))
        log.info("Applied local override: %s", experiments_local)

    # Force-resolve the shared timestamp now so all experiments in this sweep
    # share the same top-level output directory prefix.
    sweep_output_dir = OmegaConf.select(base_cfg, "output_dir")
    log.info("Sweep output root: %s", sweep_output_dir)

    results: list[dict] = []

    for experiment in exp_yaml.experiments:
        name = experiment.name
        if experiment_names is not None and name not in experiment_names:
            log.info("Skipping experiment '%s' (not in --names filter)", name)
            continue

        log.info("--- Running experiment: %s ---", name)
        run_cfg = build_run_config(base_cfg, experiment)

        try:
            metrics = train_and_evaluate(run_cfg)
            results.append({"name": name, "status": "ok", **metrics})
            log.info("Experiment '%s' finished: %s", name, metrics)
        except Exception as exc:
            log.error("Experiment '%s' failed: %s", name, exc, exc_info=True)
            results.append({"name": name, "status": "error", "error": str(exc)})

    # Write summary CSV
    if results:
        summary_path = Path(f"runs/experiments_summary_{sweep_output_dir.split('/')[-1]}.csv")
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(results[0].keys())
        # Ensure all rows have all keys
        for row in results[1:]:
            for k in row:
                if k not in fieldnames:
                    fieldnames.append(k)
        with open(summary_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(results)
        log.info("Summary written to %s", summary_path)

    return results

def main():
    args = parse_args()
    results = run_experiments(args.config, args.experiments, args.names)
    print("\n=== Experiment Summary ===")
    for r in results:
        print(r)

if __name__ == "__main__":
    main()
