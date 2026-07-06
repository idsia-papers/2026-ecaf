"""
IbmAmlPreprocessor — orchestrates the existing preprocessing pipeline.

Runs the 4-step pipeline (in order) that produces formatted_transactions.csv
for use with Multi-GNN. Steps 1-3 (extended attributes) require HI-Small_accounts.csv
and are skipped if that file is not present.

Steps:
    1. build_bank_country_lookup  → bank_id_lookup.csv
    2. build_extended_accounts    → HI-Small_accounts_extended.csv
    3. build_extended_transactions → HI-Small_Trans_extended.csv
    4a. format_extended_kaggle    → formatted_transactions_extended.csv  (if extended pipeline ran)
    4b. format_kaggle             → formatted_transactions.csv  (always run)
"""

from pathlib import Path

import pandas as pd

from fairness_detection.datasets.ibm_aml.preprocessing.build_bank_country_lookup import build_bank_country_lookup
from fairness_detection.datasets.ibm_aml.preprocessing.build_extended_accounts import (
    add_country_from_lookup,
    add_mediator_to_accounts,
)
from fairness_detection.datasets.ibm_aml.preprocessing.build_extended_transactions import build_extended_transactions
from fairness_detection.datasets.ibm_aml.preprocessing.format_kaggle import format_kaggle
from fairness_detection.datasets.ibm_aml.preprocessing.format_extended_kaggle import format_extended_kaggle


class IbmAmlPreprocessor:
    """Orchestrates the existing preprocessing scripts into a single pipeline.

    Pipeline selection is config-driven via the ``pipeline`` key:
    - ``"base"``     — only ``formatted_transactions.csv``
    - ``"extended"`` — full enrichment + ``formatted_transactions_extended.csv``

    New profiles can be added to ``PIPELINE_STEPS`` for future granular control.
    """

    PIPELINE_STEPS: dict[str, list[str]] = {
        "base": ["_run_format_kaggle"],
        "extended": [
            "_run_extended_pipeline",
            "_run_format_extended_kaggle",
        ],
    }

    PIPELINE_OUTPUT: dict[str, str] = {
        "base": "formatted_path",
        "extended": "formatted_path",
    }

    def __init__(self, config: dict):
        self.pipeline = config.get("pipeline", "extended")
        if self.pipeline not in self.PIPELINE_STEPS:
            raise ValueError(
                f"Unknown pipeline '{self.pipeline}'. "
                f"Valid options: {list(self.PIPELINE_STEPS)}"
            )

        self.raw_trans_path = Path(config["raw_data_path"])
        raw_dir = self.raw_trans_path.parent
        processed_dir = raw_dir.parent / "processed" / self.pipeline
        # Source files (stay in raw/)
        self.accounts_path = raw_dir / "HI-Small_accounts.csv"
        # Generated files (written to processed/)
        self.processed_dir = processed_dir
        self.lookup_path = processed_dir / "bank_id_lookup.csv"
        self.accounts_ext_path = processed_dir / "HI-Small_accounts_extended.csv"
        self.trans_ext_path = processed_dir / "HI-Small_Trans_extended.csv"
        self.formatted_path = processed_dir / "formatted_transactions.csv"

    @property
    def output_path(self) -> Path:
        """Primary output path for the selected pipeline."""
        return getattr(self, self.PIPELINE_OUTPUT[self.pipeline])

    def preprocess(self) -> Path:
        """Run the selected pipeline. Returns path to the primary output file."""
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        for step_name in self.PIPELINE_STEPS[self.pipeline]:
            getattr(self, step_name)()
        return self.output_path

    def _run_extended_pipeline(self) -> None:
        """Steps 1-3: build country lookup, extended accounts, extended transactions."""
        if not self.accounts_path.exists():
            raise FileNotFoundError(
                f"Extended pipeline requires {self.accounts_path}, but file not found. "
                "Set pipeline: 'base' in config to skip extended steps."
            )
        # Step 1: bank → country lookup
        if not self.lookup_path.exists():
            print(f"[IbmAmlPreprocessor] Step 1: building {self.lookup_path.name} ...")
            build_bank_country_lookup(
                str(self.accounts_path),
                str(self.lookup_path),
                str(self.raw_trans_path),
            )

        # Step 2: extend accounts with country + mediator
        if not self.accounts_ext_path.exists():
            print(f"[IbmAmlPreprocessor] Step 2: building {self.accounts_ext_path.name} ...")
            transactions = pd.read_csv(self.raw_trans_path, dtype=str)
            accounts = pd.read_csv(self.accounts_path, dtype=str)
            bank_lookup = pd.read_csv(self.lookup_path, dtype=str)

            accounts = add_country_from_lookup(accounts, bank_lookup)
            accounts = add_mediator_to_accounts(accounts, transactions)
            accounts.to_csv(self.accounts_ext_path, index=False)

        # Step 3: extend transactions with from/to country + mediator
        if not self.trans_ext_path.exists():
            print(f"[IbmAmlPreprocessor] Step 3: building {self.trans_ext_path.name} ...")
            transactions = pd.read_csv(self.raw_trans_path, dtype=str)
            accounts_ext = pd.read_csv(self.accounts_ext_path, dtype=str)
            transactions_ext = build_extended_transactions(transactions, accounts_ext)
            transactions_ext.to_csv(self.trans_ext_path, index=False)

    def _run_format_extended_kaggle(self) -> None:
        """Step 4a: produce formatted_transactions.csv (extended version)."""
        if self.formatted_path.exists():
            print(f"[IbmAmlPreprocessor] {self.formatted_path.name} already exists, skipping.")
            return
        print(f"[IbmAmlPreprocessor] Step 4a: formatting extended → {self.formatted_path.name} ...")
        format_extended_kaggle(self.trans_ext_path, self.formatted_path)

    def _run_format_kaggle(self) -> None:
        """Step 4b: produce formatted_transactions.csv."""
        if self.formatted_path.exists():
            print(f"[IbmAmlPreprocessor] {self.formatted_path.name} already exists, skipping.")
            return
        print(f"[IbmAmlPreprocessor] Step 4b: formatting transactions → {self.formatted_path.name} ...")
        format_kaggle(self.raw_trans_path, self.formatted_path)
