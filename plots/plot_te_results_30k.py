#%%
"""Total-effect (TE/NDE/NIE) plots across classifiers (paper figure/table).

Reads each model's counterfactual summary and produces a country-effects LaTeX
table and an effect-density figure.

Inputs  (EDIT ``base`` below to your own run directory):
    runs/results_30k/{xgb,gin,pna}/counterfactual_summary.csv
Outputs:
    country_effects_table.tex
    figures/effect_densities_by_model.pdf

Requires the package installed:  pip install -e .
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# --------------------------------------------------------------------
# Load and combine data
# --------------------------------------------------------------------
base = Path("../runs/results_30k")
folders = ["xgb", "gin", "pna"]
flag_rate_reference_US = [0.0024836831684338100, 0.00092648293883145, 0.00034893257547488400] # Per-model reference (US) overall flip rate, order [XGB, GIN, PNA]: read manually from each model's counterfactual output (not stored in the 30k summaries). Update if you re-run.
fname = "counterfactual_summary.csv"

# map folder -> flag rate
flag_rate_map = dict(zip(folders, flag_rate_reference_US))

all_rows = []

for folder in folders:
    path = base / folder / fname
    df = pd.read_csv(
        path,
        names=[
            "target_group",
            "ref_group",
            "model_type",
            "from_country",
            "flip_rate",
            "n",
            "TE_hat",
            "NDE_hat",
            "NIE_hat",
            "mediator_n_estimators",
            "mediator_max_depth",
            "mediator_min_samples_leaf",
            "overall_flip_rate"
        ],
    )

    # drop header row and clean group
    df = df[df["target_group"] != "target_group"].copy()
    df["target_group"] = df["target_group"].astype(str).str.strip()
    df["from_country"] = df["from_country"].astype(str).str.strip()

    for col in ["n","TE_hat", "NDE_hat", "NIE_hat"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.sort_values("n", ascending=False)

    df["algorithm"] = folder

    fr = flag_rate_map[folder]
    df["NIE_norm"] = df["NIE_hat"] / fr
    df["NDE_norm"] = df["NDE_hat"] / fr
    df["TE_norm"]  = df["TE_hat"]  / fr

    all_rows.append(df)

combined = pd.concat(all_rows, ignore_index=True)

# Drop the artificial "country" Crypto
combined = combined[combined["from_country"] != "Crypto"]

# --------------------------------------------------------------------
# Latex Table
# --------------------------------------------------------------------
table = combined.pivot_table(
    index="from_country",
    columns="algorithm",
    values=["NIE_norm", "NDE_norm", "TE_norm"],
    aggfunc="first",
)

table.columns = [f"{metric.replace('_hat', '').replace('_norm','_norm')}_{algo}"
                 for metric, algo in table.columns]
table = table.reset_index()

table = table[
    [
        "from_country",
        "TE_norm_xgb", "NDE_norm_xgb", "NIE_norm_xgb", 
        "TE_norm_gin", "NDE_norm_gin", "NIE_norm_gin", 
        "TE_norm_pna", "NDE_norm_pna", "NIE_norm_pna",
    ]
]

# compute median over all numeric columns except 'from_country'
median_row = table.drop(columns=["from_country"]).median()

# turn into a DataFrame so we can also set from_country label
median_row["from_country"] = "Median"

# reorder its columns to match `table`
median_row = median_row[table.columns]

# append to table
table_with_median = pd.concat([table, median_row.to_frame().T], ignore_index=True)

latex = table_with_median.to_latex(
    "country_effects_table.tex",
    index=False,
    escape=False,
    float_format="%.2f"
)

# --------------------------------------------------------------------
# Prepare data for density plots
# --------------------------------------------------------------------
df_kde = combined.copy()

# Map algorithm to nice model names (same as barplot)
algo_name_map = {
    "xgb": "XGBoost",
    "gin": "GNN-GIN",
    "pna": "GNN-PNA",
}
df_kde["model"] = df_kde["algorithm"].map(algo_name_map)
# --------------------------------------------------------------------
# Plot: effect densities by model (horizontal layout, flexible y, zoomed x)
# --------------------------------------------------------------------
sns.set_theme(context="paper", style="ticks")

model_palette = {
    "XGBoost": "#348AA7",
    "GNN-GIN": "#5DD39E",
    "GNN-PNA": "#BCE784",
}

def line_and_fill(color):
    line = color
    fill = sns.desaturate(color, 0.7)
    return line, fill

line_fill_palette = {m: line_and_fill(c) for m, c in model_palette.items()}

fig, axes = plt.subplots(
    nrows=1,
    ncols=3,
    figsize=(7.5, 2.5),
    sharey=False,
)

effects = [
    ("TE_norm",  "Relative total effect (RTE)"),
    ("NDE_norm", "Relative direct effect (RDE)"),
    ("NIE_norm", "Relative indirect effect (RIE)"),
]

# Trim tails for plotting only
df_plot = df_kde.copy()
for col, _ in effects:
    q_low, q_high = df_plot[col].quantile([0.01, 0.99])
    df_plot[col] = df_plot[col].clip(q_low, q_high)

# Fixed x-limits
x_min, x_max = -1.5, 1.5

models_order = ["XGBoost", "GNN-GIN", "GNN-PNA"]

for j, (ax, (eff, xlabel)) in enumerate(zip(axes, effects)):

    for model in models_order:
        sub = df_plot[df_plot["model"] == model]
        line_color, fill_color = line_fill_palette[model]

        sns.kdeplot(
            data=sub,
            x=eff,
            fill=True,
            color=fill_color,
            alpha=0.45,
            linewidth=0,
            common_norm=False,
            ax=ax,
            legend=False,
        )

        sns.kdeplot(
            data=sub,
            x=eff,
            fill=False,
            color=line_color,
            lw=1.4,
            common_norm=False,
            ax=ax,
            label=model if j == 0 else None,
        )

    ax.set_xlim(x_min, x_max)

    # Use former titles as x-labels
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel("")

    # Keep tick labels on all panels
    ax.tick_params(axis="x", labelsize=8)
    ax.tick_params(axis="y", labelsize=8)

# One shared y-axis label only
fig.supylabel("Density", fontsize=9)

# Put legend in upper right of the 3rd subplot
handles, labels = axes[0].get_legend_handles_labels()
leg = axes[2].legend(
    handles,
    labels,
    title="Model",
    fontsize=8,
    title_fontsize=9,
    frameon=True,
    edgecolor="black",
    facecolor="white",
    loc="upper right",
)
leg.get_frame().set_alpha(1.0)

for ax in axes:
    sns.despine(ax=ax, top=True, right=True, left=False, bottom=False)

fig.tight_layout()

outdir = base / "figures"
outdir.mkdir(parents=True, exist_ok=True)
fig.savefig(outdir / "effect_densities_by_model.pdf", format="pdf", bbox_inches="tight")
plt.show()