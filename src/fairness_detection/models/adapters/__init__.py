from collections.abc import Callable

from fairness_detection.models.adapters.xgb_adapter import XGBAdapter


def _load_multignn_adapter() -> type:
    # Imported lazily: MultiGNNAdapter pulls in torch / PyG and the Multi-GNN
    # submodule, so an XGBoost-only install ("pip install -e .") need not have them.
    from fairness_detection.models.adapters.multignn_adapter import MultiGNNAdapter

    return MultiGNNAdapter


# Maps a model name to a zero-arg loader that returns the adapter class.
ADAPTER_REGISTRY: dict[str, Callable[[], type]] = {
    "multignn": _load_multignn_adapter,
    "xgb": lambda: XGBAdapter,
}


def get_model_adapter(name: str) -> type:
    """Return the adapter class for the given model name.

    Args:
        name: Model name string (must match a key in ADAPTER_REGISTRY).

    Returns:
        The adapter class (not an instance). MultiGNN is imported lazily, so an
        XGBoost-only install does not require torch / PyG.

    Raises:
        ValueError: If name is not in ADAPTER_REGISTRY.
    """
    if name not in ADAPTER_REGISTRY:
        raise ValueError(
            f"Unknown model adapter: '{name}'. Available: {list(ADAPTER_REGISTRY)}"
        )
    return ADAPTER_REGISTRY[name]()
