#%%
"""Flip-rate-by-country bar plot across classifiers (paper figure).

Inputs  (EDIT ``base`` below to your own run directory):
    runs/results_30k/{xgb,gin,pna}/counterfactual_summary.csv
Outputs:
    figures/flip_rates_by_country.pdf

Requires the package installed:  pip install -e .
"""
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# --------------------------------------------------------------------
# Load and combine data
# --------------------------------------------------------------------
base = Path("../runs/results_30k")

models = ["xgb", "gin", "pna"]
fname = "counterfactual_summary.csv"

dfs = []
for model in models:
    path = base / model / fname
    df = pd.read_csv(path, usecols=["from_country", "flip_rate"])
    df = df.set_index("from_country")
    df = df.rename(columns={"flip_rate": f"flip_rate_{model}"})
    dfs.append(df)

# Load N only once (identical across models)
n_df = (
    pd.read_csv(base / models[0] / fname, usecols=["from_country", "n"])
    .set_index("from_country")
)

wide_df = pd.concat(dfs + [n_df], axis=1)

# Drop the artificial "country" Crypto
wide_df = wide_df[wide_df.index != "Crypto"]

# --------------------------------------------------------------------
#%%
# Prepare data for plotting
# --------------------------------------------------------------------
# Convert flip rates to percentages
for model in models:
    wide_df[f"flip_rate_{model}"] = wide_df[f"flip_rate_{model}"] * 100.0

# Long format for seaborn
long_df = (
    wide_df
    .reset_index()
    .melt(
        id_vars=["from_country", "n"],
        value_vars=[f"flip_rate_{m}" for m in models],
        var_name="model",
        value_name="flip_rate_pct",
    )
)

# Clean model names for legend
model_name_map = {
    "flip_rate_xgb": "XGBoost",
    "flip_rate_gin": "GNN-GIN",
    "flip_rate_pna": "GNN-PNA",
}
long_df["model"] = long_df["model"].map(model_name_map)

# Order countries by number of transactions (descending)
country_order = (
    long_df[["from_country", "n"]]
    .drop_duplicates()
    .sort_values("n", ascending=False)["from_country"]
    .tolist()
)

# --------------------------------------------------------------------
#%%
# Plot: flip rate by country and model
# --------------------------------------------------------------------
sns.set_theme(
    context="paper",
    style="ticks",
    font_scale=0.8,
)
sns.set_style({"axes.grid.axis": "y", "axes.grid.which": "major"})

model_palette = {
    "XGBoost": "#348AA7",
    "GNN-GIN": "#5DD39E",
    "GNN-PNA": "#BCE784",
}

fig, ax = plt.subplots(figsize=(7.0, 3.5))

sns.barplot(
    data=long_df,
    x="from_country",
    y="flip_rate_pct",
    hue="model",
    order=country_order,
    palette=model_palette,
    ax=ax,
)

ax.set_xlabel("Sending country", fontsize=9)
ax.set_ylabel("Flip rate under $A \\leftarrow \\mathrm{US}$ [%]", fontsize=9)
ax.set_ylim(0, max(long_df["flip_rate_pct"]) * 1.15)

ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
ax.tick_params(axis="x", labelsize=8, pad=1)
ax.tick_params(axis="y", labelsize=8)

ax.legend(
    title="Model",
    fontsize=8,
    title_fontsize=9,
    frameon=True,              # turn frame on
    edgecolor="black",         # rectangle border color
    facecolor="white",         # legend background
)

sns.despine(ax=ax)
fig.tight_layout()

outdir = base / "figures"
outdir.mkdir(parents=True, exist_ok=True)
fig.savefig(outdir / "flip_rates_by_country.pdf", format="pdf", bbox_inches="tight")
# %%
