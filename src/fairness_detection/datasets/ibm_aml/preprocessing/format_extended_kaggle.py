"""
File inspired by format_kaggle_files.py from the IBM Multi-GNN repository, but using pandas
This file mimicks the format_kaggle.py file but deals with the extended transactions dataframe
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fairness_detection.datasets.ibm_aml.preprocessing.format_kaggle_utils import make_account_keys


def format_extended_kaggle(in_path: Path, out_path: Path | None = None) -> None:
    """Format extended (fairness-augmented) transactions into the Multi-GNN input CSV.

    Like :func:`format_kaggle` but preserves the from/to country and mediator
    columns. Defaults to ``formatted_transactions_extended.csv`` next to ``in_path``.
    """
    if out_path is None:
        out_path = in_path.parent / "formatted_transactions_extended.csv"

    raw = pd.read_csv(in_path, dtype=str)
    n = len(raw)

    # Timestamps — vectorized; relative to midnight of first row's date minus 10s
    timestamps = pd.to_datetime(raw["Timestamp"], format="%Y/%m/%d %H:%M")
    first_dt = timestamps.iloc[0]
    anchor = pd.Timestamp(first_dt.year, first_dt.month, first_dt.day) - pd.Timedelta(seconds=10)
    ts_rel = ((timestamps - anchor) / pd.Timedelta(seconds=1)).astype(int)

    # Currencies share one encoding dict; interleave Receiving/Payment column-wise
    # to preserve insertion order matching the original row-by-row get_dict_val calls.
    interleaved_cur = np.empty(2 * n, dtype=object)
    interleaved_cur[0::2] = raw["Receiving Currency"].values
    interleaved_cur[1::2] = raw["Payment Currency"].values
    cur_codes, _ = pd.factorize(interleaved_cur)
    cur1 = cur_codes[0::2]  # Receiving Currency
    cur2 = cur_codes[1::2]  # Payment Currency

    # Payment format — independent encoding
    fmt_codes, _ = pd.factorize(raw["Payment Format"].values)

    # Account keys — from and to share one encoding dict; interleave to preserve order.
    # Positional column access required: two columns named "Account" at positions 2 and 4.
    from_keys = make_account_keys(raw["From Bank"], raw["From Account"]).values
    to_keys = make_account_keys(raw["To Bank"], raw["To Account"]).values
    interleaved_acct = np.empty(2 * n, dtype=object)
    interleaved_acct[0::2] = from_keys
    interleaved_acct[1::2] = to_keys
    acct_codes, _ = pd.factorize(interleaved_acct)
    from_ids = acct_codes[0::2]
    to_ids = acct_codes[1::2]

    out = pd.DataFrame({
        "EdgeID": np.arange(n),
        "from_id": from_ids,
        "to_id": to_ids,
        "Timestamp": ts_rel,
        "Amount Sent": raw["Amount Paid"].astype(float),
        "Sent Currency": cur2,
        "Amount Received": raw["Amount Received"].astype(float),
        "Received Currency": cur1,
        "Payment Format": fmt_codes,
        "from_country": raw["from_country"].values,
        "to_country": raw["to_country"].values,
        "from_mediator": raw["from_mediator"].astype(float),
        "to_mediator": raw["to_mediator"].astype(float),
        "Is Laundering": raw["Is Laundering"].astype(int),
    })

    out.sort_values(by="Timestamp").reset_index(drop=True).to_csv(out_path, index=False)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python format_extended_kaggle.py <transactions_csv>")
        sys.exit(1)
    format_extended_kaggle(Path(sys.argv[1]))
