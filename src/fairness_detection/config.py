"""Config loading and logging setup for the AML fairness project.

Provides:
    load_config  — load hierarchical config from YAML files + CLI overrides
    setup_logging — configure Python logging from conf/logging.yaml

OmegaConf resolver registered at import time:
    ${timestamp:}  — resolves to a fixed ISO-style timestamp string for the process
                     (use_cache=True ensures all references within one run agree)
"""

import logging
import logging.config
from datetime import datetime
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

def load_yaml_with_local(base_path: str, local_dir: str = "conf/local") -> DictConfig:
    """Load a YAML file with optional conf/local/ overlay.

    Args:
        base_path: Path to the base YAML file (e.g. ``conf/base/counterfactual.yaml``).
        local_dir: Directory to search for a same-named local override file.

    Returns:
        Merged DictConfig (base + local overlay if it exists).
    """
    cfg = OmegaConf.load(base_path)
    local_path = Path(local_dir) / Path(base_path).name
    if local_path.exists():
        local_cfg = OmegaConf.load(local_path)
        # OmegaConf.merge fails when types differ (e.g. list vs dict).
        # Pre-replace conflicting keys so the deep-merge succeeds.
        if isinstance(local_cfg, DictConfig):
            for key in local_cfg:
                if key in cfg and type(cfg._get_node(key)) != type(local_cfg._get_node(key)):
                    cfg[key] = local_cfg[key]
        cfg = OmegaConf.merge(cfg, local_cfg)
    return cfg


def resolve_model(model_name: str) -> dict:
    """Load model config by name from models.yaml (+ local override)."""
    models = load_yaml_with_local("conf/base/models.yaml")
    return OmegaConf.to_container(models[model_name])  # type: ignore[return-value]


def resolve_dataset(dataset_name: str) -> dict:
    """Load dataset config by name from datasets.yaml (+ local override)."""
    datasets = load_yaml_with_local("conf/base/datasets.yaml")
    return OmegaConf.to_container(datasets[dataset_name])  # type: ignore[return-value]


try:
    OmegaConf.register_new_resolver(
        "timestamp",
        lambda: datetime.now().strftime("%Y%m%dT%H%M%S"),
        use_cache=True,
    )
    OmegaConf.register_new_resolver("resolve_model", resolve_model)
    OmegaConf.register_new_resolver("resolve_dataset", resolve_dataset)
except Exception:
    pass  # already registered (e.g. re-import in interactive session)


def materialize_refs(cfg: DictConfig) -> None:
    """Resolve cfg.model and cfg.dataset by calling resolve functions directly."""
    OmegaConf.update(cfg, "model", resolve_model(cfg.model_name), merge=False)
    OmegaConf.update(cfg, "dataset", resolve_dataset(cfg.dataset_name), merge=False)


def load_config(
    config_path: str = "conf/base/parameters.yaml",
    cli_overrides: list[str] | None = None,
) -> DictConfig:
    """Load hierarchical config from parameters.yaml + CLI overrides.

    The ``${resolve_model:${model_name}}`` and ``${resolve_dataset:${dataset_name}}``
    resolvers in parameters.yaml handle model/dataset loading from their
    respective YAML files automatically.

    CLI overrides are applied in two phases so that ``model_name``/``dataset_name``
    changes take effect before ``model.*``/``dataset.*`` field overrides.

    Args:
        config_path: Path to parameters.yaml (default: conf/base/parameters.yaml).
        cli_overrides: List of dot-notation override strings, e.g.
            ["model.n_epochs=50", "seed=42"].

    Returns:
        Merged DictConfig with ``model`` and ``dataset`` resolved as concrete dicts.
    """
    log = logging.getLogger(__name__)

    base_path = Path(config_path)
    local_path = Path("conf/local") / base_path.name
    cfg = OmegaConf.load(config_path)
    if local_path.exists():
        cfg = OmegaConf.merge(cfg, OmegaConf.load(local_path))
        log.info("Applied local override: %s", local_path)

    if cli_overrides:
        # Phase 1: apply name-level overrides (may change model_name/dataset_name)
        name_ov = [o for o in cli_overrides if not o.startswith(("model.", "dataset."))]
        field_ov = [o for o in cli_overrides if o.startswith(("model.", "dataset."))]
        if name_ov:
            cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(name_ov))
        # Phase 2: apply field-level overrides on the resolved concrete dicts
        if field_ov:
            cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(field_ov))

    return cfg


def setup_logging(config_path: str = "conf/logging.yaml") -> None:
    """Configure Python logging from a YAML config file.

    Creates the logs/ directory if it does not already exist (the rotating
    file handler in logging.yaml writes there).

    Args:
        config_path: Path to the logging YAML config.
    """
    import yaml

    Path("logs").mkdir(exist_ok=True)
    with open(config_path) as f:
        log_cfg = yaml.safe_load(f)
    logging.config.dictConfig(log_cfg)
