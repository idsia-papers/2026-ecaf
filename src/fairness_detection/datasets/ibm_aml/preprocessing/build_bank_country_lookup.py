import sys

import pandas as pd

from fairness_detection.datasets.ibm_aml.preprocessing.format_kaggle_utils import clean_bank_id

def infer_bank_country_label(bank_name: str) -> str:

    if not isinstance(bank_name, str):
        return "Unknown"

    tokens = bank_name.split()

    # Pattern 1) "<Country> Bank #..."
    if "Bank" in tokens:
        idx_bank = tokens.index("Bank")
        if idx_bank > 0 and idx_bank + 1 < len(tokens):
            if tokens[idx_bank + 1].startswith("#"):
                country_raw = " ".join(tokens[:idx_bank])
                return country_raw  # normalize later

    # Pattern 2) "Bank of <City/Region>" is likely US
    if len(tokens) >= 3 and tokens[0] == "Bank" and tokens[1] == "of":
        return "United States"

    # Pattern 3a) "National Bank of <City>" is likely US
    if len(tokens) >= 4 and tokens[0] == "National" and tokens[1] == "Bank" and tokens[2] == "of":
        return "United States"

    # Pattern 3b) "Savings Bank of <City>" is likely US
    if len(tokens) >= 4 and tokens[0] == "Savings" and tokens[1] == "Bank" and tokens[2] == "of":
        return "United States"

    # Pattern 3c) "First Bank of <City>" is likely US
    if len(tokens) >= 4 and tokens[0] == "First" and tokens[1] == "Bank" and tokens[2] == "of":
        return "United States"

    # Pattern 4: credit unions, community banks, "Bancorp", "Cooperative", "Crypto"
    # ("Crytpo" is an intentional misspelling present in the source bank names.)
    if "Crytpo" in tokens or "Crypto" in tokens:
        return "Crypto"

    return "Unknown"


CURRENCY_TO_COUNTRY = {
    "US Dollar": "United States",
    "Euro": "Europe",
    "Mexican Peso": "Mexico",
    "Swiss Franc": "Switzerland",
    "Yuan": "China",
    "Shekel": "Israel",
    "Rupee": "India",
    "UK Pound": "United Kingdom",
    "Ruble": "Russia",
    "Yen": "Japan",
    "Bitcoin": "Crypto",
    "Australian Dollar": "Australia",
    "Canadian Dollar": "Canada",
    "Saudi Riyal": "Saudi Arabia",
    "Real": "Brazil",
}


def resolve_unknown_by_currency(banks: pd.DataFrame, txns_csv: str) -> pd.DataFrame:
    """Resolve banks with country_label 'Unknown' using their most traded currency.

    Args:
        banks: DataFrame with columns Bank ID, country_label.
        txns_csv: Path to the raw transactions CSV.

    Returns:
        Updated banks DataFrame with resolved country labels.
    """
    unknown_mask = banks["country_label"] == "Unknown"
    if not unknown_mask.any():
        return banks

    unknown_ids = set(banks.loc[unknown_mask, "Bank ID"])

    txns = pd.read_csv(txns_csv, dtype=str, usecols=["From Bank", "Payment Currency"])
    txns["from_bank_clean"] = txns["From Bank"].apply(clean_bank_id)
    txns = txns[txns["from_bank_clean"].isin(unknown_ids)]

    if txns.empty:
        return banks

    top_currency = (
        txns.groupby("from_bank_clean")["Payment Currency"]
        .agg(lambda x: x.value_counts().index[0])
    )
    currency_country = top_currency.map(CURRENCY_TO_COUNTRY)

    id_to_country = currency_country.dropna().to_dict()
    resolved = banks.loc[unknown_mask, "Bank ID"].map(id_to_country)
    banks.loc[unknown_mask, "country_label"] = resolved.fillna("Unknown")

    n_resolved = (resolved.notna()).sum()
    print(f"[resolve_unknown_by_currency] resolved {n_resolved} / {unknown_mask.sum()} unknown banks")

    return banks


def normalize_country_name(country: str) -> str:
    mapping = {
        "UK": "United Kingdom",
        "Crytpo": "Crypto",
    }
    return mapping.get(country, country)

def build_bank_country_lookup(accounts_csv: str, out_csv: str, txns_csv: str | None = None) -> None:
    df = pd.read_csv(accounts_csv, dtype=str)

    # One row per (Bank Name, Bank ID)
    banks = df[["Bank Name", "Bank ID"]].drop_duplicates()

    banks["country_label"] = banks["Bank Name"].apply(infer_bank_country_label)
    banks["country_label"] = banks["country_label"].apply(normalize_country_name)

    if txns_csv is not None:
        banks = resolve_unknown_by_currency(banks, txns_csv)

    # --- sanity checks ---
    n_rows = len(banks)
    n_ids = banks["Bank ID"].nunique()
    print(f"[sanity] rows: {n_rows}, unique Bank IDs: {n_ids}")

    counts = banks["country_label"].value_counts().sort_values(ascending=False)
    print("[sanity] country_label counts:")
    print(counts)

    n_labels = banks["country_label"].nunique()
    print(f"[sanity] number of distinct country_labels: {n_labels}")
    # --- end sanity checks ---

    banks.to_csv(out_csv, index=False)
    print(f"Wrote bank-country lookup to {out_csv}")

if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        print("Usage: python bank_country_lookup.py <accounts_csv> <out_csv> [<txns_csv>]")
        sys.exit(1)

    accounts_csv = sys.argv[1]
    out_csv = sys.argv[2]
    txns_csv = sys.argv[3] if len(sys.argv) == 4 else None
    build_bank_country_lookup(accounts_csv, out_csv, txns_csv)
