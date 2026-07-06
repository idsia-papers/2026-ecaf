import sys
from pathlib import Path
import numpy as np

import pandas as pd

from fairness_detection.datasets.ibm_aml.preprocessing.format_kaggle_utils import make_account_keys

def add_country_from_lookup(
    accounts: pd.DataFrame, bank_lookup: pd.DataFrame
) -> pd.DataFrame:
    """
    Add 'country_label' to accounts by joining with bank_id_lookup on 'Bank ID'.

    Expects bank_lookup to have at least:
        - 'Bank ID'
        - 'country_label'
    """
    if "Bank ID" not in accounts.columns:
        raise KeyError("Expected 'Bank ID' in accounts CSV")

    if "Bank ID" not in bank_lookup.columns:
        raise KeyError("Expected 'Bank ID' in bank_id_lookup CSV")

    if "country_label" not in bank_lookup.columns:
        raise KeyError("Expected 'country_label' in bank_id_lookup CSV")

    accounts = accounts.merge(
        bank_lookup[["Bank ID", "country_label"]],
        on="Bank ID",
        how="left",
    )
    return accounts

def compute_mediator_from_transactions(transactions: pd.DataFrame) -> pd.DataFrame:
    """
    Compute per-account mediator components from the transactions table.

    Returns a dataframe with:
        Account Number, mediator
    """
    transactions["from_key"] = make_account_keys(transactions["From Bank"], transactions.iloc[:, 2]).values
    transactions["to_key"] = make_account_keys(transactions["To Bank"], transactions.iloc[:, 4]).values

    # Approximate FX rates to USD as of 2022-09-01
    FX_TO_USD = {
        "US Dollar": 1.0,
        "Euro": 0.995,
        "Swiss Franc": 1.019,
        "UK Pound": 1.154,
        "Yen": 0.007,
        "Yuan": 0.144,
        "Rupee": 0.012,
        "Shekel": 0.283,
        "Ruble": 0.016,
        "Canadian Dollar": 0.760,
        "Australian Dollar": 0.678,
        "Mexican Peso": 0.05,
        "Saudi Riyal": 0.27,
        "Brazil Real": 0.2,
        "Bitcoin": 20000.0,
    }

    amount_col = "Amount Received"
    currency_col = "Receiving Currency"

    transactions[amount_col] = pd.to_numeric(
        transactions[amount_col], errors="coerce"
    ).fillna(0.0)

    transactions["fx_rate"] = transactions[currency_col].map(FX_TO_USD).fillna(1.0)
    transactions["amount_usd"] = transactions[amount_col] * transactions["fx_rate"]

    # Incoming counts and USD volume
    in_stats = (
        transactions
        .groupby("to_key", observed=True)
        .agg(
            n_receive=("to_key", "size"),
            vol_receive_usd=("amount_usd", "sum"),
        )
    )

    # Outgoing counts and USD volume
    out_stats = (
        transactions
        .groupby("from_key", observed=True)
        .agg(
            n_send=("from_key", "size"),
            vol_send_usd=("amount_usd", "sum"),
        )
    )

    # Combine, fill missing with 0
    flows = pd.concat([in_stats, out_stats], axis=1).fillna(0.0)

    flows["total_count"] = flows["n_receive"] + flows["n_send"]
    flows["total_volume_1000_usd"] = 1e-3*(flows["vol_receive_usd"] + flows["vol_send_usd"])

    # Scalar mediator
    flows["mediator"] = np.log1p(flows["total_count"]) + np.log1p(flows["total_volume_1000_usd"])

    flows = flows.reset_index().rename(columns={"index": "account_key"})

    return flows[["account_key", "mediator"]]

def add_mediator_to_accounts(
    accounts: pd.DataFrame, transactions: pd.DataFrame
) -> pd.DataFrame:
    """Compute mediator from transactions and merge into accounts on composite account key."""
    mediator_df = compute_mediator_from_transactions(transactions)
    accounts["account_key"] = make_account_keys(accounts["Bank ID"], accounts["Account Number"]).values
    accounts = accounts.merge(mediator_df, on="account_key", how="left")
    accounts = accounts.drop(columns=["account_key"])
    accounts["mediator"] = accounts["mediator"].fillna(0.0)
    return accounts

if __name__ == "__main__":

    argv = sys.argv[1:]

    if len(argv) != 3:
        print(
            "Usage: python -m fairness_detection.datasets.ibm_aml.preprocessing."
            "build_extended_accounts <transactions_csv> <accounts_csv> <bank_lookup_csv>"
        )
        sys.exit(1)

    transactions_path = Path(argv[0])
    accounts_path = Path(argv[1])
    bank_lookup_path = Path(argv[2])

    print(f"Loading transactions from {transactions_path} ...")
    transactions = pd.read_csv(transactions_path, dtype=str)

    print(f"\nLoading accounts from {accounts_path} ...")
    accounts = pd.read_csv(accounts_path, dtype=str)

    print(f"\nLoading bank_id_lookup from {bank_lookup_path} ...")
    bank_lookup = pd.read_csv(bank_lookup_path, dtype=str)

    accounts = add_country_from_lookup(accounts, bank_lookup)

    mediator_df = compute_mediator_from_transactions(transactions)

    # Merge mediator into accounts via composite account key
    accounts["account_key"] = make_account_keys(accounts["Bank ID"], accounts["Account Number"]).values
    accounts = accounts.merge(mediator_df, on="account_key", how="left")
    accounts = accounts.drop(columns=["account_key"])

    # Fill NaNs for accounts with no activity
    accounts["mediator"] = accounts["mediator"].fillna(0.0)

    # Save extended accounts CSV next to the original
    out_path = accounts_path.with_name(accounts_path.stem + "_extended.csv")
    print(f"\nWriting extended accounts to {out_path} ...")
    accounts.to_csv(out_path, index=False)

