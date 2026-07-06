#!/bin/bash
set -e

# ── Set your dataset slug here ──────────────────────────────
SLUG="ealtman2019/ibm-transactions-for-anti-money-laundering-aml"

GIT_ROOT=$(git rev-parse --show-toplevel 2>/dev/null) || { echo "Not a git repo"; exit 1; }
[ -f "$GIT_ROOT/.env" ] && source "$GIT_ROOT/.env"

export KAGGLE_USERNAME="${KAGGLE_USERNAME}"
export KAGGLE_KEY="${KAGGLE_KEY}"


command -v kaggle &>/dev/null || pip install kaggle --break-system-packages -q

kaggle datasets download -d "$SLUG" -f HI-Small_Trans.csv -p "$(dirname "$0")" --unzip
kaggle datasets download -d "$SLUG" -f HI-Small_accounts.csv -p "$(dirname "$0")" --unzip
kaggle datasets download -d "$SLUG" -f HI-Small_Patterns.txt -p "$(dirname "$0")" --unzip