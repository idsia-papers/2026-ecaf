"""Configuration helpers for the counterfactual analysis pipeline.

Handles config loading, validation, run directory discovery, and
GNN-specific config building.
"""

import logging
from pathlib import Path
from typing import Any

import pandas as pd
from omegaconf import OmegaConf

from fairness_detection.config import load_yaml_with_local

log = logging.getLogger(__name__)

# Default minimum transaction count for auto-discovered target groups.
DEFAULT_AUTO_TARGET_MIN_COUNT = 30_000


# ---------------------------------------------------------------------------
# Country abbreviation mapping
# ---------------------------------------------------------------------------

COUNTRY_ABBREV: dict[str, str] = {
    "United States": "US",
    "Saudi Arabia": "Saudi",
    "Switzerland": "Swiss",
    "Germany": "DE",
    "United Kingdom": "UK",
    "China": "CN",
    "Japan": "JP",
    "Russia": "RU",
    "France": "FR",
    "India": "IN",
    "Brazil": "BR",
    "Canada": "CA",
    "Australia": "AU",
    "Mexico": "MX",
    "Finland": "FI",
    "Spain": "ES",
    "Slovenia": "SL",
    "Cyprus": "CY",
    "Ireland": "IE",
}

VALID_COUNTRIES = set(COUNTRY_ABBREV.keys()) | {"Crypto", "Unknown"}


# ---------------------------------------------------------------------------
# Run directory validation and auto-discovery
# ---------------------------------------------------------------------------


def validate_run_dir(run_dir: Path) -> None:
    """Validate that the run directory has the expected structure."""
    errors = []

    config_path = run_dir / "config.yaml"
    if not config_path.exists():
        errors.append(
            f"No config.yaml found at {config_path}.\n"
            f"  This should be a training run directory created by 'train' or 'experiment'."
        )

    model_dir = run_dir / "model"
    if not model_dir.exists():
        errors.append(f"No model/ directory found at {model_dir}.")

    predictions_path = run_dir / "results" / "predictions.csv"
    if not predictions_path.exists():
        errors.append(
            f"No predictions.csv found at {predictions_path}.\n"
            f"  The training pipeline saves this automatically.\n"
            f"  Re-run training if needed: train --checkpoint {run_dir}"
        )

    if errors:
        raise FileNotFoundError(
            f"Invalid run directory: {run_dir}\n" +
            "\n".join(f"  - {e}" for e in errors)
        )


def detect_model_type(cfg: dict) -> str:
    """Detect model type from training config's model_name field."""
    model_name = cfg.get("model_name", "")
    if model_name == "xgb":
        return "xgb"
    if model_name in ("multignn", "gin", "gat", "pna", "rgcn"):
        return "gnn"
    raise ValueError(
        f"Cannot determine model type from model_name='{model_name}' in training config.\n"
        f"Expected 'xgb' or 'multignn' (or architecture name: gin, gat, pna, rgcn)."
    )


def discover_model_file(run_dir: Path, model_type: str) -> Path:
    """Find the model file in the run directory's model/ subdirectory."""
    model_dir = run_dir / "model"
    if model_type == "xgb":
        path = model_dir / "xgb.joblib"
        if not path.exists():
            raise FileNotFoundError(
                f"XGB model file not found: {path}\n"
                f"  Expected: {model_dir}/xgb.joblib"
            )
        return path
    # GNN: find checkpoint_*.tar
    tar_files = list(model_dir.glob("checkpoint_*.tar"))
    if not tar_files:
        raise FileNotFoundError(
            f"No GNN checkpoint found in {model_dir}/.\n"
            f"  Expected: checkpoint_<unique_name>.tar\n"
            f"  Contents: {[f.name for f in model_dir.iterdir()] if model_dir.exists() else '(empty)'}"
        )
    if len(tar_files) > 1:
        names = [f.name for f in tar_files]
        raise ValueError(
            f"Multiple GNN checkpoints found in {model_dir}/: {names}\n"
            f"  Cannot auto-select. Remove extra checkpoints or specify unique_name in config."
        )
    return tar_files[0]


def resolve_extended_transactions(cfg: dict) -> str | None:
    """Derive extended transactions path from dataset config in training config."""
    dataset_cfg = cfg.get("dataset", {})
    if not isinstance(dataset_cfg, dict):
        return None
    raw_path = dataset_cfg.get("raw_data_path")
    if not raw_path:
        return None
    raw = Path(raw_path)
    extended = raw.parent.parent / "processed" / "extended" / (raw.stem + "_extended.csv")
    if extended.exists():
        return str(extended)
    log.warning("Extended transactions not found at derived path: %s", extended)
    return None


# ---------------------------------------------------------------------------
# Counterfactual config loading and validation
# ---------------------------------------------------------------------------


def load_cf_config(
    run_dir: Path,
    cf_config_path: str,
    cli_overrides: list[str],
) -> dict[str, Any]:
    """Assemble the full config for counterfactual analysis.

    1. Load training config from {run_dir}/config.yaml (source of truth)
    2. Load counterfactual config from cf_config_path (with conf/local/ overlay)
    3. Replace training config's counterfactual block with the dedicated one
    4. Apply CLI overrides
    5. Resolve to plain dict
    """
    # 1. Training config (already validated by validate_run_dir)
    train_config_path = run_dir / "config.yaml"
    cfg = OmegaConf.load(train_config_path)

    # 2. Counterfactual config
    cf_path = Path(cf_config_path)
    if not cf_path.exists():
        raise FileNotFoundError(
            f"Counterfactual config not found: {cf_path}\n"
            f"  Create it at conf/base/counterfactual.yaml or specify --cf-config."
        )
    cf_cfg = load_yaml_with_local(str(cf_path))

    # 3. Always replace (ignore any counterfactual block from training config)
    OmegaConf.update(cfg, "counterfactual", cf_cfg, merge=False)

    # 4. CLI overrides
    if cli_overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(cli_overrides))

    return OmegaConf.to_container(cfg, resolve=True)  # type: ignore


def validate_cf_config(cf_cfg: dict, A_COLS: list[str]) -> None:
    """Validate counterfactual config — fail early with clear errors."""
    errors = []

    # Validate ref_country
    ref = cf_cfg.get("ref_country")
    if ref is None:
        errors.append("ref_country is required.")
    elif not isinstance(ref, dict):
        errors.append(f"ref_country must be a mapping, got {type(ref).__name__}.")
    else:
        for col in A_COLS:
            if col not in ref:
                errors.append(
                    f"ref_country.{col} is required (A_COLS = {A_COLS})."
                )
            elif ref[col] not in VALID_COUNTRIES:
                errors.append(
                    f"ref_country.{col} = '{ref[col]}' is not a recognized country.\n"
                    f"    Valid: {sorted(VALID_COUNTRIES)}"
                )

    # Validate target_groups
    targets = cf_cfg.get("target_groups", [])
    if targets == "auto":
        pass  # auto mode with default min_count; resolved at runtime
    elif isinstance(targets, dict) and targets.get("mode") == "auto":
        mc = targets.get("min_count", DEFAULT_AUTO_TARGET_MIN_COUNT)
        if not isinstance(mc, (int, float)) or mc <= 0:
            errors.append(
                f"target_groups.min_count must be a positive number, got {mc!r}."
            )
    elif isinstance(targets, list):
        for i, tg in enumerate(targets):
            if not isinstance(tg, dict):
                errors.append(f"target_groups[{i}] must be a mapping.")
                continue
            if "name" not in tg:
                errors.append(f"target_groups[{i}]: missing 'name' field.")
            for col in A_COLS:
                if col not in tg:
                    errors.append(
                        f"target_groups[{i}] ('{tg.get('name', '?')}'): "
                        f"missing '{col}'. Required: name, {', '.join(A_COLS)}"
                    )
                elif tg[col] not in VALID_COUNTRIES:
                    errors.append(
                        f"target_groups[{i}].{col} = '{tg[col]}' "
                        f"is not a recognized country.\n"
                        f"    Valid: {sorted(VALID_COUNTRIES)}"
                    )
    else:
        errors.append(
            f"target_groups must be a list, 'auto', or {{mode: 'auto', min_count: N}}, "
            f"got {type(targets).__name__}."
        )

    # Validate perturbation_mode (GNN-only, ignored for XGB)
    _VALID_PERTURBATION_MODES = ("full_graph", "ego_isolation")
    pm = cf_cfg.get("perturbation_mode", "full_graph")
    if pm not in _VALID_PERTURBATION_MODES:
        errors.append(
            f"perturbation_mode must be one of {_VALID_PERTURBATION_MODES}, "
            f"got '{pm}'."
        )

    if errors:
        raise ValueError(
            "Counterfactual config validation failed:\n" +
            "\n".join(f"  - {e}" for e in errors)
        )


def resolve_auto_target_groups(
    group_flip: pd.DataFrame,
    ref_A: dict[str, str],
    A_COLS: list[str],
    min_count: int = DEFAULT_AUTO_TARGET_MIN_COUNT,
) -> list[dict[str, str]]:
    """Derive target groups from group_flip rows with n >= min_count.

    Excludes the reference group and generates names using COUNTRY_ABBREV.

    Args:
        group_flip: Per-group flip rate DataFrame from compute_flip_rates
            (columns: group_cols + flip_rate + n).
        ref_A: Reference group attribute dict (e.g. {"from_country": "United States"}).
        A_COLS: Protected attribute column names.
        min_count: Minimum transaction count to include a group.

    Returns:
        Sorted list of target group dicts, each with "name" + A_COLS keys.
    """
    df = group_flip[group_flip["n"] >= min_count].copy()

    # Exclude the reference group
    for col in A_COLS:
        if col in df.columns and col in ref_A:
            df = df[df[col] != ref_A[col]]

    targets = []
    for _, row in df.iterrows():
        vals = {col: row[col] for col in A_COLS}
        # Build name: abbreviate each country, join, append "_Sending"
        parts = [COUNTRY_ABBREV.get(row[col], row[col].replace(" ", "")) for col in A_COLS]
        name = "".join(parts) + "_Sending"
        targets.append({"name": name, **vals})

    return sorted(targets, key=lambda t: t["name"])


# ---------------------------------------------------------------------------
# GNN config
# ---------------------------------------------------------------------------


def build_gnn_config(
    cfg: dict[str, Any],
    run_dir: Path,
    model_path: Path | None = None,
) -> dict[str, Any]:
    """Build a flat config dict suitable for MultiGNNAdapter from the pipeline config.

    The saved training config nests GNN-specific keys under ``model.*``.
    ``MultiGNNAdapter._build_args`` expects them at the top level.
    This function flattens ``cfg["model"]`` into the top level (without
    overwriting keys already present) and sets inference-mode defaults.

    Args:
        cfg: Full pipeline config (training config + counterfactual overrides).
        run_dir: Training run directory (used as output_dir so
            ``_load_threshold_from_metrics`` can find ``results/metrics.json``).
        model_path: Explicit path to checkpoint ``.tar`` file. If provided,
            ``unique_name`` is extracted from the filename.
    """
    gnn_cfg = dict(cfg)

    # Flatten model sub-dict so _build_args can find keys like unique_name
    if "model" in gnn_cfg and isinstance(gnn_cfg["model"], dict):
        for k, v in gnn_cfg["model"].items():
            gnn_cfg.setdefault(k, v)

    # Explicitly copy dataset keys needed by the GNN adapter
    dataset_cfg = cfg.get("dataset", {})
    if isinstance(dataset_cfg, dict):
        gnn_cfg.setdefault("pipeline", dataset_cfg.get("pipeline", "extended"))
        # Derive processed_base_dir from raw_data_path
        raw_data_path = dataset_cfg.get("raw_data_path")
        if raw_data_path:
            processed_base = str(Path(raw_data_path).parent.parent / "processed")
            gnn_cfg.setdefault("processed_base_dir", processed_base)

    # output_dir must point to the run directory (not model/ subdirectory)
    # so _load_threshold_from_metrics() can find results/metrics.json
    gnn_cfg["output_dir"] = str(run_dir)
    gnn_cfg["inference"] = True
    gnn_cfg["recover_missing_edges"] = gnn_cfg.get("recover_missing_edges", True)

    # Extract unique_name from checkpoint filename if provided
    if model_path is not None:
        stem = model_path.stem
        if stem.startswith("checkpoint_"):
            extracted = stem[len("checkpoint_"):]
            gnn_cfg["unique_name"] = extracted
            log.info("Extracted unique_name='%s' from checkpoint filename", extracted)

    return gnn_cfg
