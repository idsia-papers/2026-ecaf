# AML Fairness Analysis

Train money-laundering detectors on the IBM AML dataset, then measure whether they treat transactions fairly across **country of origin** using **counterfactual fairness analysis**. Code accompanying the ECAF'26 paper.

- **Models** — XGBoost (tabular) and Multi-GNN (GIN / PNA) graph classifiers.
- **Fairness attributes** — each transaction is enriched with sending/receiving country and an account "activity level" mediator.
- **Analysis** — path-specific counterfactual effects per country: flip rate, Total Effect (TE), Natural Direct Effect (NDE), Natural Indirect Effect (NIE).

## Contents

- [Quickstart](#quickstart)
- [Installation](#installation)
- [Data](#data)
- [Pipelines](#pipelines) — [`train`](#1-train-a-single-model) · [`experiment`](#2-run-an-experiment-sweep) · [`cf_analysis`](#3-counterfactual-fairness-analysis)
- [Reproducing the paper](#reproducing-the-paper-results)
- [Configuration](#configuration)
- [Project structure](#project-structure)

---

## Quickstart

Requirements: Python 3.11+, Git, a Kaggle account.

```bash
# 1. clone (with the Multi-GNN submodule) — copy the URL from GitHub's "Code" button
git clone --recurse-submodules <REPO_URL> && cd fairness_ibm

# 2. install (XGBoost only — see Installation for the GNN extras)
python -m venv venv && source venv/bin/activate
pip install -e .

# 3. get the dataset (needs Kaggle credentials in a .env file — see Data)
bash data/ibm/small_HI/raw/download_data.sh

# 4. train a model  (preprocessing runs automatically on first use)
train model_name=xgb

# 5. run the fairness analysis on that run
cf_analysis --model-results-dir runs/xgb/<timestamp>/
```

To reproduce the paper, jump to [Reproducing the paper](#reproducing-the-paper-results).

---

## Installation

### 1. Clone (with submodule)

```bash
git clone --recurse-submodules <REPO_URL>   # copy the URL from GitHub's "Code" button
cd fairness_ibm
```

`--recurse-submodules` pulls the Multi-GNN code into `external/Multi-GNN/`. Already cloned without it? Run `git submodule update --init --recursive`.

### 2. Virtual environment

```bash
python -m venv venv && source venv/bin/activate
```

### 3. Dependencies

**XGBoost only** (lighter):

```bash
pip install -e .
```

**XGBoost + Multi-GNN** (PyTorch + PyG). The torch/PyG wheels come from custom indexes configured for [uv](https://docs.astral.sh/uv/):

```bash
uv pip install -e ".[gin]"
```

With plain pip, pass the wheel indexes explicitly:

```bash
pip install -e ".[gin]" \
    --extra-index-url https://download.pytorch.org/whl/cu121 \
    -f https://data.pyg.org/whl/torch-2.4.0+cu121.html
```

Wheels target CUDA 12.1; for CPU-only use the `+cpu` variants (`.../whl/torch-2.4.0+cpu.html` and `.../whl/cpu`).

---

## Data

The project uses the [IBM AML dataset](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml) (HI-Small) from Kaggle.

> **Not redistributed in this repo** — download it yourself, under Kaggle's terms and the dataset's own license. If you use it, please cite Altman et al., *Realistic Synthetic Financial Transactions for Anti-Money Laundering Models* (arXiv:2306.16424).

**1. Kaggle credentials** — create a `.env` in the project root:

```bash
KAGGLE_USERNAME=your_kaggle_username
KAGGLE_KEY=your_kaggle_api_key
```

Get your key at kaggle.com → Settings → API → *Create New API Token*.

**2. Download:**

```bash
bash data/ibm/small_HI/raw/download_data.sh
```

Fetches `HI-Small_Trans.csv`, `HI-Small_accounts.csv`, and `HI-Small_Patterns.txt` into `data/ibm/small_HI/raw/`.

**Preprocessing** (country + mediator enrichment, then Multi-GNN formatting) **runs automatically** the first time you train — outputs go to `data/ibm/small_HI/processed/<pipeline>/`.

<details>
<summary>Run preprocessing manually (optional)</summary>

```bash
# 1. bank → country lookup
python -m fairness_detection.datasets.ibm_aml.preprocessing.build_bank_country_lookup \
    data/ibm/small_HI/raw/HI-Small_accounts.csv \
    data/ibm/small_HI/raw/bank_id_lookup.csv

# 2. extended accounts (adds country + activity mediator)
python -m fairness_detection.datasets.ibm_aml.preprocessing.build_extended_accounts \
    data/ibm/small_HI/raw/HI-Small_Trans.csv \
    data/ibm/small_HI/raw/HI-Small_accounts.csv \
    data/ibm/small_HI/raw/bank_id_lookup.csv

# 3. extended transactions (adds from/to country & mediator per transaction)
python -m fairness_detection.datasets.ibm_aml.preprocessing.build_extended_transactions \
    data/ibm/small_HI/raw/HI-Small_Trans.csv \
    data/ibm/small_HI/raw/HI-Small_accounts_extended.csv
```

Run this way, the `*_extended.csv` files land next to their inputs (the automatic pipeline writes them to `processed/<pipeline>/` and also runs the Multi-GNN formatting step).

</details>

---

## Pipelines

Three console commands are installed by `pip install -e .`: `train`, `experiment`, `cf_analysis`.

### 1. Train a single model

```bash
train [--config <path>] [--checkpoint <run-dir>] [KEY=VALUE ...]
```

- `--config` — config file (default `conf/base/parameters.yaml`)
- `--checkpoint` — reload a previous run's config and only re-evaluate (no retraining)
- `KEY=VALUE` — dot-notation override of any config value

```bash
train model_name=xgb                                # XGBoost on extended data
train model_name=multignn                           # Multi-GNN (GIN)
train --checkpoint runs/multignn/20250301T120000    # re-evaluate only
```

**Output:** `runs/<model>/<timestamp>/` with `config.yaml`, `model/`, and `results/{metrics.json, predictions.csv}` (the predictions feed the fairness analysis).

### 2. Run an experiment sweep

```bash
experiment [--names <name> ...]
```

Runs named experiments from `conf/base/experiments.yaml` (omit `--names` to run all):

| Name(s) | Model | Features / split |
|---------|-------|------------------|
| `base` / `extended` | Multi-GNN (GIN) | without / with fairness node features |
| `pna_base` / `pna_extended` | Multi-GNN (PNA) | without / with fairness node features |
| `xgb_base_temporal` / `xgb_extended_temporal` | XGBoost | base / fairness features (temporal split, paper configuration) |

```bash
experiment                       # all
experiment --names extended      # one
```

**Output:** `runs/<model>/<timestamp>/<experiment>/...` plus `runs/experiments_summary_<timestamp>.csv` (one row per experiment: `name, status, f1, precision, recall`).

### 3. Counterfactual fairness analysis

Asks: *would the model's prediction change if a transaction came from the reference country instead?* — revealing country bias.

```bash
cf_analysis --model-results-dir <run-dir> [--cf-config <path>] [KEY=VALUE ...]
```

Point it at a **trained run directory** (from `train` or `experiment`) containing `config.yaml`, `model/`, and `results/predictions.csv`. It auto-detects XGB vs GNN, fits the mediator (GridSearchCV on the temporal train split), and computes the metrics.

```bash
cf_analysis --model-results-dir runs/xgb/20260319T172548/xgb_extended_temporal
cf_analysis --model-results-dir runs/multignn/20260319T222930/pna_extended
cf_analysis --model-results-dir runs/xgb/.../xgb_extended_temporal \
    counterfactual.ref_country.from_country=Switzerland   # override the reference
```

Reference and target groups come from `conf/base/counterfactual.yaml` (single-sided `from_country` by default):

```yaml
ref_country:
  from_country: "United States"
target_groups:
  - name: "Saudi_Sending"
    from_country: "Saudi Arabia"
  # ... full default list in the file
```

**Output** (under `<run-dir>/counterfactual/<ref>/`): the factual + counterfactual world CSVs, `group_flip_rates_*.csv`, `te_nde_nie_*.csv`, `summary.csv`, and the fitted `model_M_random_forest.joblib`.

**Metrics:** *flip rate* = fraction of predictions that change when swapping country (higher = more bias) · *TE* = total country effect · *NDE* = direct (unfair) effect · *NIE* = effect mediated by legitimate activity.

---

## Reproducing the paper results

The paper reports six classifiers (Table 2) — XGBoost, GNN-GIN, and GNN-PNA, each on the base (`T_B`) and extended (`T_E`, with fairness features) datasets — plus a counterfactual fairness analysis on the three extended models. The hyperparameters in `conf/base/` are the ones used for the paper, and all splits are temporal day-boundary.

### 1. Train the six classifiers

```bash
experiment --names xgb_base_temporal xgb_extended_temporal base extended pna_base pna_extended
```

| Experiment | Paper (Table 2) |
|------------|-----------------|
| `xgb_base_temporal` | XGBoost · T_B |
| `xgb_extended_temporal` | XGBoost · T_E |
| `base` | GNN-GIN · T_B |
| `extended` | GNN-GIN · T_E |
| `pna_base` | GNN-PNA · T_B |
| `pna_extended` | GNN-PNA · T_E |

Each run writes `results/metrics.json`. Runs use a fixed seed and reproduce on the same setup; exact figures can vary slightly across hardware, thread counts, and library versions (floating-point and GPU non-determinism). XGBoost trains in minutes on CPU; the GNNs take a few hours each on a single GPU.

> Use the `_temporal` experiment names above — they are the paper configuration.

### 2. Counterfactual fairness analysis

Run on the three **extended** (`T_E`) models, using the run directories produced above:

```bash
cf_analysis --model-results-dir runs/xgb/<timestamp>/xgb_extended_temporal
cf_analysis --model-results-dir runs/multignn/<timestamp>/extended       # GNN-GIN
cf_analysis --model-results-dir runs/multignn/<timestamp>/pna_extended    # GNN-PNA
```

This produces the per-country flip rates and the TE / NDE / NIE fairness metrics.

---

## Configuration

All configuration lives in `conf/base/` (override any file by creating a same-named file in the git-ignored `conf/local/`):

| File | What it controls |
|------|-----------------|
| `parameters.yaml` | Seed, which dataset and model to use, output directory |
| `datasets.yaml` | Dataset paths and pipeline type (`base` or `extended`) |
| `models.yaml` | Model hyperparameters for XGBoost and Multi-GNN |
| `experiments.yaml` | Named experiment definitions for the sweep |
| `counterfactual.yaml` | Reference/target groups and options for the counterfactual analysis |

Two ways to override:

```bash
# 1. CLI (top-level keys, at runtime)
train seed=123 model_name=xgb

# 2. local file (persistent, git-ignored) — use this for model hyperparameters,
#    e.g. conf/local/models.yaml:
#    multignn:
#      n_epochs: 200
```

---

## Project structure

```
fairness_ibm/
├── src/fairness_detection/
│   ├── config.py                     # Configuration loading
│   ├── datasets/ibm_aml/             # Dataset loading + preprocessing
│   ├── models/
│   │   ├── adapters/                 # Model wrappers (XGB, Multi-GNN)
│   │   ├── data_loading_extended.py  # GNN data loader with fairness features
│   │   └── scm/                      # Counterfactual fairness (SCM) modules
│   └── pipelines/
│       ├── training/                 # `train`
│       ├── experiments/              # `experiment`
│       └── counterfactual_analysis/  # `cf_analysis`
├── conf/{base,local}/                # Default config + your local overrides
├── plots/                            # Paper figure/table scripts
├── external/Multi-GNN/               # IBM Multi-GNN submodule
├── data/                             # Downloaded data (git-ignored)
└── runs/                             # Training outputs (git-ignored)
```
