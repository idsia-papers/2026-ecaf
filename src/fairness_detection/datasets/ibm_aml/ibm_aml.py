"""
IbmAmlDataset — wraps the IBM AML (HI-Small) dataset.

Handles lazy preprocessing via IbmAmlPreprocessor and exposes the
formatted_transactions.csv path for consumption by MultiGNNAdapter.
"""

from pathlib import Path

import pandas as pd

from fairness_detection.datasets.ibm_aml.preprocessor import IbmAmlPreprocessor


class IbmAmlDataset:
    """Dataset class for the IBM HI-Small AML transaction dataset."""

    dataset_name: str = "ibm_small_hi"

    def __init__(self, config: dict):
        self.config = config
        self.raw_data_path = Path(config["raw_data_path"])
        self._preprocessor = IbmAmlPreprocessor(config)
        self.formatted_path = self._preprocessor.output_path
        self._df: pd.DataFrame | None = None

    @property
    def extended_data_path(self) -> Path:
        """Path to HI-Small_Trans_extended.csv (produced by the extended pipeline)."""
        return self.raw_data_path.parent.parent / "processed" / self._preprocessor.pipeline / "HI-Small_Trans_extended.csv"

    def load_raw_data(self) -> pd.DataFrame:
        """Read raw HI-Small_Trans.csv as-is."""
        return pd.read_csv(self.raw_data_path, dtype=str)

    def get_processed_data(self) -> Path:
        """Return path to formatted_transactions.csv, running preprocessing if needed."""
        if not self.formatted_path.exists():
            self._preprocessor.preprocess()
        return self.formatted_path

    def load_formatted(self) -> pd.DataFrame:
        """Load formatted_transactions.csv into a DataFrame (lazy, cached)."""
        if self._df is None:
            path = self.get_processed_data()
            self._df = pd.read_csv(path)
        return self._df

    def __len__(self) -> int:
        return len(self.load_formatted())

    def __repr__(self) -> str:
        return (
            f"IbmAmlDataset("
            f"raw={self.raw_data_path}, "
            f"formatted={self.formatted_path})"
        )
