from fairness_detection.datasets.ibm_aml.ibm_aml import IbmAmlDataset

DATASET_REGISTRY = {
    "ibm_small_hi": IbmAmlDataset,
}


def get_dataset_class(name: str):
    if name not in DATASET_REGISTRY:
        raise ValueError(
            f"Unknown dataset: '{name}'. Available: {list(DATASET_REGISTRY)}"
        )
    return DATASET_REGISTRY[name]
