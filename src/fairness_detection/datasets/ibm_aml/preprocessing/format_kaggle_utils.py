from datetime import datetime

def get_dict_val(name, collection):
    if name in collection:
        return collection[name]
    val = len(collection)
    collection[name] = val
    return val

def normalize_timestamp(ts_str, first_ts_holder):
    dt_obj = datetime.strptime(ts_str, "%Y/%m/%d %H:%M")
    ts = dt_obj.timestamp()
    if first_ts_holder["firstTs"] is None:
        start_time = datetime(dt_obj.year, dt_obj.month, dt_obj.day)
        first_ts_holder["firstTs"] = start_time.timestamp() - 10
    return int(ts - first_ts_holder["firstTs"])

def clean_bank_id(bank_id: str) -> str:
    return bank_id.lstrip("0")

def make_account_key(bank_id: str, account_number: str) -> str:
    return f"{clean_bank_id(bank_id)}{account_number}"

def make_account_keys(bank_ids, account_numbers):
    """Vectorized account key construction for pandas Series."""
    import pandas as pd
    return pd.Series(bank_ids).str.lstrip("0") + pd.Series(account_numbers).values
