import sys
from pathlib import Path

import pandas as pd

from fairness_detection.datasets.ibm_aml.preprocessing.format_kaggle_utils import make_account_keys

def build_extended_transactions(
    transactions: pd.DataFrame, accounts_ext: pd.DataFrame
) -> pd.DataFrame:
    """
    Returns a dataframe with the original transaction columns plus:
        - from_country, to_country
        - from_mediator, to_mediator
    """
    # Prepare a slim accounts table for merging
    acct = accounts_ext[["Bank ID", "Account Number", "country_label", "mediator"]].copy()
    acct["account_key"] = make_account_keys(acct["Bank ID"], acct["Account Number"]).values
    acct = acct[["account_key", "country_label", "mediator"]].rename(
        columns={"country_label": "country"}
    )

    # Rename duplicate Account columns
    tx = transactions.copy()
    cols = list(tx.columns)
    cols[2] = "From Account"
    cols[4] = "To Account"
    tx.columns = cols

    # Build account keys for both sides and merge
    tx["from_account_key"] = make_account_keys(tx["From Bank"], tx["From Account"]).values
    tx = tx.merge(
        acct.add_prefix("from_"),
        left_on="from_account_key",
        right_on="from_account_key",
        how="left",
    )
    tx = tx.drop(columns=["from_account_key"])

    tx["to_account_key"] = make_account_keys(tx["To Bank"], tx["To Account"]).values
    tx = tx.merge(
        acct.add_prefix("to_"),
        left_on="to_account_key",
        right_on="to_account_key",
        how="left",
    )
    tx = tx.drop(columns=["to_account_key"])

    return tx

if __name__ == "__main__":

    argv = sys.argv[1:]

    if len(argv) != 2:
        print(
            "Usage: python -m fairness_detection.datasets.ibm_aml.preprocessing."
            "build_extended_transactions <transactions_csv> <accounts_extended_csv>"
        )
        sys.exit(1)

    transactions_path = Path(argv[0])
    extended_accounts_path = Path(argv[1])

    print(f"Loading transactions from {transactions_path} ...")
    transactions = pd.read_csv(transactions_path, dtype=str)

    print(f"Loading accounts from {extended_accounts_path} ...")
    accounts_extended = pd.read_csv(extended_accounts_path, dtype=str)

    transactions_extended = build_extended_transactions(transactions, accounts_extended)

    # Save extended transactions CSV next to the original transactions file
    out_path = transactions_path.with_name(transactions_path.stem + "_extended.csv")
    print(f"Writing extended transactions to {out_path} ...")
    transactions_extended.to_csv(out_path, index=False)

