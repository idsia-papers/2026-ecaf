"""Extended data loading for Multi-GNN with configurable node/edge features.

Reimplements the data loading logic from ``external/Multi-GNN/data_loading.py``
so that extra columns from the extended CSV can be used as node or edge
features.  All Multi-GNN utilities (``GraphData``, ``z_norm``,
``create_hetero_obj``) are imported — not copied.
"""

import itertools
import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from data_util import GraphData, z_norm, create_hetero_obj

@dataclass
class ZNormStats:
    """Stores z-normalization statistics computed on training data."""
    edge_mean: torch.Tensor = field(default_factory=lambda: torch.tensor([]))
    edge_std: torch.Tensor = field(default_factory=lambda: torch.tensor([]))
    node_mean: torch.Tensor = field(default_factory=lambda: torch.tensor([]))
    node_std: torch.Tensor = field(default_factory=lambda: torch.tensor([]))
    continuous_col_indices: list[int] = field(default_factory=list)
    is_rgcn: bool = False


@dataclass
class FeatureMetadata:
    """Encoding metadata for mapping DataFrame changes back to tensor positions.

    Enables counterfactual perturbation: given a modified DataFrame (e.g. with
    swapped country columns), this metadata tells us exactly which tensor
    positions to update and how to re-encode the values.
    """

    # Node features
    node_feature_specs: list[dict] | None = None
    node_category_maps: dict[str, list[str]] = field(default_factory=dict)
    """col -> sorted list of dummy column names from pd.get_dummies (e.g.
    ``{"country": ["country_Crypto", "country_Saudi Arabia", ...]}``)."""
    node_continuous_indices: dict[str, int] = field(default_factory=dict)
    """col -> position in the x tensor (e.g. ``{"mediator": 5}``)."""

    # Edge features
    n_base_edge_features: int = 4
    extra_edge_feature_names: list[str] | None = None

    # Original DataFrame (fairness columns only, for change detection)
    original_df_fairness: pd.DataFrame | None = None

    # Raw tensors (pre-normalization, pre-ports/tds) for clean perturbation
    raw_edge_attr: torch.Tensor | None = None
    raw_node_x: torch.Tensor | None = None

    # Edge-to-node mapping (from_id / to_id per edge row)
    from_ids: np.ndarray | None = None
    to_ids: np.ndarray | None = None

    # Ports/time-delta columns from te_data (topology-dependent, invariant
    # under counterfactual perturbation).  Shape: (n_all_edges, n_ports_tds_cols).
    te_ports_tds_cols: torch.Tensor | None = None


def _compute_znorm_stats(data: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute mean and std from data, replacing zero std with 1."""
    mean = data.mean(0)
    std = data.std(0)
    std = torch.where(std == 0, torch.tensor(1.0), std)
    return mean, std


def _apply_znorm(data: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """Apply pre-computed z-norm statistics."""
    return (data - mean.unsqueeze(0)) / std.unsqueeze(0)


# The four edge features used by the original Multi-GNN get_data().
_BASE_EDGE_FEATURES = [
    "Timestamp",
    "Amount Received",
    "Received Currency",
    "Payment Format",
]


def _build_node_features(
    df_edges: pd.DataFrame,
    node_feature_specs: list[dict],
) -> tuple[torch.Tensor, list[int], dict[str, list[str]], dict[str, int]]:
    """Build per-account node features from extended CSV columns.

    Args:
        df_edges: The full transaction DataFrame (with from_id / to_id).
        node_feature_specs: List of dicts, each with keys:
            - ``col``: base column name without from_/to_ prefix (e.g. "country")
            - ``type``: ``"categorical"`` (one-hot) or ``"continuous"`` (float)

    Returns:
        A tuple of ``(feature_tensor, continuous_col_indices,
        category_maps, continuous_indices)`` where:

        - ``continuous_col_indices``: column positions that need z-norm.
        - ``category_maps``: ``{col: [dummy_col_name, ...]}`` for categoricals.
        - ``continuous_indices``: ``{col: position_in_x}`` for continuous features.
    """
    max_n_id = df_edges[["from_id", "to_id"]].to_numpy().max() + 1

    # --- collect per-account rows from both sides ----------------------------
    from_cols = ["from_id"] + [f"from_{s['col']}" for s in node_feature_specs]
    to_cols = ["to_id"] + [f"to_{s['col']}" for s in node_feature_specs]
    rename_from = {"from_id": "node_id"} | {
        f"from_{s['col']}": s["col"] for s in node_feature_specs
    }
    rename_to = {"to_id": "node_id"} | {
        f"to_{s['col']}": s["col"] for s in node_feature_specs
    }

    from_side = df_edges[from_cols].drop_duplicates("from_id").rename(columns=rename_from)
    to_side = df_edges[to_cols].drop_duplicates("to_id").rename(columns=rename_to)

    nodes = (
        pd.concat([from_side, to_side])
        .drop_duplicates("node_id", keep="first")
        .set_index("node_id")
        .reindex(range(max_n_id))
    )

    # --- encode each feature -------------------------------------------------
    parts: list[pd.DataFrame] = []
    continuous_col_indices: list[int] = []
    category_maps: dict[str, list[str]] = {}
    continuous_indices: dict[str, int] = {}
    col_offset = 0

    for spec in node_feature_specs:
        col, ftype = spec["col"], spec["type"]
        if ftype == "categorical":
            nodes[col] = nodes[col].fillna("Unknown")
            dummies = pd.get_dummies(nodes[col], prefix=col).astype(int)
            category_maps[col] = dummies.columns.tolist()
            parts.append(dummies)
            col_offset += dummies.shape[1]
        else:  # continuous
            nodes[col] = nodes[col].fillna(0.0).astype(float)
            parts.append(nodes[[col]])
            continuous_col_indices.append(col_offset)
            continuous_indices[col] = col_offset
            col_offset += 1

    df_node_features = pd.concat(parts, axis=1)
    logging.info(f"Node feature columns: {df_node_features.columns.tolist()}")

    x = torch.tensor(df_node_features.to_numpy(), dtype=torch.float)
    return x, continuous_col_indices, category_maps, continuous_indices


def get_data_extended(args, data_config, node_feature_specs=None,
                      extra_edge_features=None, norm_mode="per_split"):
    """Load AML transaction data with configurable node and edge features.

    Drop-in replacement for ``get_data`` from ``external/Multi-GNN/data_loading.py``.

    Args:
        args: argparse.Namespace with model/training flags.
        data_config: dict with ``paths.aml_data`` etc.
        node_feature_specs: List of ``{"col": ..., "type": "categorical"|"continuous"}``
            for building real node features. If ``None``, uses dummy all-ones.
        extra_edge_features: List of additional CSV column names to append to
            the base edge features. If ``None``, uses only the original four.
        norm_mode: ``"per_split"`` (default) normalizes each split independently,
            matching the original ``get_data()`` behavior.  ``"training_stats"``
            normalizes all splits using training-set statistics (no data leakage).
    """
    transaction_file = (
        f"{data_config['paths']['aml_data']}/{args.data}/formatted_transactions.csv"
    )
    df_edges = pd.read_csv(transaction_file)
    logging.info(f"Available columns: {df_edges.columns.tolist()}")

    # -- timestamps -----------------------------------------------------------
    df_edges["Timestamp"] = df_edges["Timestamp"] - df_edges["Timestamp"].min()
    timestamps = torch.Tensor(df_edges["Timestamp"].to_numpy())
    y = torch.LongTensor(df_edges["Is Laundering"].to_numpy())

    # -- node features --------------------------------------------------------
    continuous_col_indices: list[int] = []
    node_category_maps: dict[str, list[str]] = {}
    node_continuous_indices: dict[str, int] = {}
    if node_feature_specs:
        x, continuous_col_indices, node_category_maps, node_continuous_indices = (
            _build_node_features(df_edges, node_feature_specs)
        )
        node_feature_desc = (
            f"{x.shape[1]} features "
            f"({', '.join(s['col'] for s in node_feature_specs)})"
        )
    else:
        max_n_id = df_edges[["from_id", "to_id"]].to_numpy().max() + 1
        x = torch.ones(max_n_id, 1)
        node_feature_desc = "1 feature (placeholder all-ones)"

    logging.info(f"Illicit ratio = {sum(y)} / {len(y)} = {sum(y) / len(y) * 100:.2f}%")
    logging.info(f"Number of nodes = {x.shape[0]}")
    logging.info(f"Number of transactions = {df_edges.shape[0]}")
    logging.info(f"Node features: {node_feature_desc}")

    # -- edge features --------------------------------------------------------
    edge_features = list(_BASE_EDGE_FEATURES)
    if extra_edge_features:
        edge_features.extend(extra_edge_features)
    logging.info(f"Edge features being used: {edge_features}")

    edge_index = torch.LongTensor(df_edges[["from_id", "to_id"]].to_numpy().T)
    edge_attr = torch.tensor(df_edges[edge_features].to_numpy(), dtype=torch.float)

    # -- temporal train / val / test split ------------------------------------
    n_days = int(timestamps.max() / (3600 * 24) + 1)
    n_samples = y.shape[0]
    logging.info(
        f"number of days and transactions in the data: {n_days} days, "
        f"{n_samples} transactions"
    )

    daily_irs, weighted_daily_irs, daily_inds, daily_trans = [], [], [], []
    for day in range(n_days):
        l = day * 24 * 3600
        r = (day + 1) * 24 * 3600
        day_inds = torch.where((timestamps >= l) & (timestamps < r))[0]
        daily_irs.append(y[day_inds].float().mean())
        weighted_daily_irs.append(
            y[day_inds].float().mean() * day_inds.shape[0] / n_samples
        )
        daily_inds.append(day_inds)
        daily_trans.append(day_inds.shape[0])

    split_per = [0.6, 0.2, 0.2]
    daily_totals = np.array(daily_trans)
    d_ts = daily_totals
    I = list(range(len(d_ts)))
    split_scores = {}
    for i, j in itertools.combinations(I, 2):
        if j >= i:
            split_totals = [d_ts[:i].sum(), d_ts[i:j].sum(), d_ts[j:].sum()]
            split_totals_sum = np.sum(split_totals)
            split_props = [v / split_totals_sum for v in split_totals]
            split_error = [abs(v - t) / t for v, t in zip(split_props, split_per)]
            score = max(split_error)
            split_scores[(i, j)] = score

    i, j = min(split_scores, key=split_scores.get)
    split = [
        list(range(i)),
        list(range(i, j)),
        list(range(j, len(daily_totals))),
    ]
    logging.info(f"Calculate split: {split}")

    split_inds = {k: [] for k in range(3)}
    for idx in range(3):
        for day in split[idx]:
            split_inds[idx].append(daily_inds[day])

    tr_inds = torch.cat(split_inds[0])
    val_inds = torch.cat(split_inds[1])
    te_inds = torch.cat(split_inds[2])

    logging.info(
        f"Total train samples: {tr_inds.shape[0] / y.shape[0] * 100:.2f}% || "
        f"IR: {y[tr_inds].float().mean() * 100:.2f}% || "
        f"Train days: {split[0][:5]}"
    )
    logging.info(
        f"Total val samples: {val_inds.shape[0] / y.shape[0] * 100:.2f}% || "
        f"IR: {y[val_inds].float().mean() * 100:.2f}% || "
        f"Val days: {split[1][:5]}"
    )
    logging.info(
        f"Total test samples: {te_inds.shape[0] / y.shape[0] * 100:.2f}% || "
        f"IR: {y[te_inds].float().mean() * 100:.2f}% || "
        f"Test days: {split[2][:5]}"
    )

    # -- create GraphData objects ---------------------------------------------
    tr_x, val_x, te_x = x, x, x
    e_tr = tr_inds.numpy()
    e_val = np.concatenate([tr_inds, val_inds])

    tr_edge_index, tr_edge_attr, tr_y, tr_edge_times = (
        edge_index[:, e_tr], edge_attr[e_tr], y[e_tr], timestamps[e_tr],
    )
    val_edge_index, val_edge_attr, val_y, val_edge_times = (
        edge_index[:, e_val], edge_attr[e_val], y[e_val], timestamps[e_val],
    )
    te_edge_index, te_edge_attr, te_y, te_edge_times = (
        edge_index, edge_attr, y, timestamps,
    )

    tr_data = GraphData(
        x=tr_x, y=tr_y, edge_index=tr_edge_index,
        edge_attr=tr_edge_attr, timestamps=tr_edge_times,
    )
    val_data = GraphData(
        x=val_x, y=val_y, edge_index=val_edge_index,
        edge_attr=val_edge_attr, timestamps=val_edge_times,
    )
    te_data = GraphData(
        x=te_x, y=te_y, edge_index=te_edge_index,
        edge_attr=te_edge_attr, timestamps=te_edge_times,
    )

    # -- ports and time-deltas ------------------------------------------------
    if args.ports:
        logging.info("Start: adding ports")
        tr_data.add_ports()
        val_data.add_ports()
        te_data.add_ports()
        logging.info("Done: adding ports")
    if args.tds:
        logging.info("Start: adding time-deltas")
        tr_data.add_time_deltas()
        val_data.add_time_deltas()
        te_data.add_time_deltas()
        logging.info("Done: adding time-deltas")

    # -- capture raw tensors for counterfactual perturbation ------------------
    # raw_edge_attr: base + extra features, BEFORE ports/tds/normalization.
    # (edge_attr was not modified by add_ports/add_time_deltas — those only
    #  changed te_data.edge_attr via torch.cat → new object.)
    raw_node_x = x.clone()
    raw_edge_attr = edge_attr.clone()

    # Capture ports/tds columns from te_data (topology-dependent, won't change
    # during counterfactual perturbation).  These are the trailing columns
    # appended after the base + extra edge features.
    n_pre_ports_cols = edge_attr.shape[1]
    n_post_ports_cols = te_data.edge_attr.shape[1]
    te_ports_tds_cols = None
    if n_post_ports_cols > n_pre_ports_cols:
        te_ports_tds_cols = te_data.edge_attr[:, n_pre_ports_cols:].clone()

    # Collect fairness columns from original DataFrame for change detection
    _fairness_cols = []
    if node_feature_specs:
        for s in node_feature_specs:
            for prefix in ("from_", "to_"):
                c = f"{prefix}{s['col']}"
                if c in df_edges.columns:
                    _fairness_cols.append(c)
    if extra_edge_features:
        for c in extra_edge_features:
            if c in df_edges.columns and c not in _fairness_cols:
                _fairness_cols.append(c)
    original_df_fairness = df_edges[_fairness_cols].copy() if _fairness_cols else None

    feature_metadata = FeatureMetadata(
        node_feature_specs=node_feature_specs,
        node_category_maps=node_category_maps,
        node_continuous_indices=node_continuous_indices,
        n_base_edge_features=len(_BASE_EDGE_FEATURES),
        extra_edge_feature_names=extra_edge_features,
        original_df_fairness=original_df_fairness,
        raw_edge_attr=raw_edge_attr,
        raw_node_x=raw_node_x,
        from_ids=df_edges["from_id"].to_numpy(),
        to_ids=df_edges["to_id"].to_numpy(),
        te_ports_tds_cols=te_ports_tds_cols,
    )

    # -- normalize -------------------------------------------------------------
    logging.info(f"Normalization mode: {norm_mode}")
    znorm_stats = ZNormStats(
        continuous_col_indices=continuous_col_indices,
        is_rgcn=(args.model == "rgcn"),
    )

    if norm_mode == "per_split":
        # Each split normalized independently — matches original get_data().
        # Also store factual stats so ego_isolation can reuse them for CF
        # normalization (avoids z_norm mismatch when CF distribution differs).
        if continuous_col_indices:
            normed_x = tr_data.x.clone()
            node_means, node_stds = [], []
            for ci in continuous_col_indices:
                col_data = tr_data.x[:, ci : ci + 1]
                m, s = _compute_znorm_stats(col_data)
                normed_x[:, ci] = _apply_znorm(col_data, m, s).squeeze(1)
                node_means.append(m)
                node_stds.append(s)
            znorm_stats.node_mean = torch.cat(node_means)
            znorm_stats.node_std = torch.cat(node_stds)
            tr_data.x = val_data.x = te_data.x = normed_x
        else:
            m, s = _compute_znorm_stats(tr_data.x)
            znorm_stats.node_mean = m
            znorm_stats.node_std = s
            tr_data.x = val_data.x = te_data.x = z_norm(tr_data.x)

        if args.model != "rgcn":
            em, es = _compute_znorm_stats(te_data.edge_attr)
            znorm_stats.edge_mean = em
            znorm_stats.edge_std = es
            tr_data.edge_attr = z_norm(tr_data.edge_attr)
            val_data.edge_attr = z_norm(val_data.edge_attr)
            te_data.edge_attr = z_norm(te_data.edge_attr)
        else:
            em, es = _compute_znorm_stats(te_data.edge_attr[:, :-1])
            znorm_stats.edge_mean = em
            znorm_stats.edge_std = es
            tr_data.edge_attr[:, :-1] = z_norm(tr_data.edge_attr[:, :-1])
            val_data.edge_attr[:, :-1] = z_norm(val_data.edge_attr[:, :-1])
            te_data.edge_attr[:, :-1] = z_norm(te_data.edge_attr[:, :-1])
    else:
        # All splits normalized with training-set statistics (no data leakage).
        if continuous_col_indices:
            normed_x = tr_data.x.clone()
            node_means, node_stds = [], []
            for ci in continuous_col_indices:
                col_data = tr_data.x[:, ci : ci + 1]
                m, s = _compute_znorm_stats(col_data)
                normed_x[:, ci] = _apply_znorm(col_data, m, s).squeeze(1)
                node_means.append(m)
                node_stds.append(s)
            znorm_stats.node_mean = torch.cat(node_means)
            znorm_stats.node_std = torch.cat(node_stds)
            tr_data.x = val_data.x = te_data.x = normed_x
        else:
            m, s = _compute_znorm_stats(tr_data.x)
            znorm_stats.node_mean = m
            znorm_stats.node_std = s
            tr_data.x = val_data.x = te_data.x = _apply_znorm(tr_data.x, m, s)

        if args.model != "rgcn":
            em, es = _compute_znorm_stats(tr_data.edge_attr)
            znorm_stats.edge_mean = em
            znorm_stats.edge_std = es
            tr_data.edge_attr = _apply_znorm(tr_data.edge_attr, em, es)
            val_data.edge_attr = _apply_znorm(val_data.edge_attr, em, es)
            te_data.edge_attr = _apply_znorm(te_data.edge_attr, em, es)
        else:
            em, es = _compute_znorm_stats(tr_data.edge_attr[:, :-1])
            znorm_stats.edge_mean = em
            znorm_stats.edge_std = es
            tr_data.edge_attr[:, :-1] = _apply_znorm(tr_data.edge_attr[:, :-1], em, es)
            val_data.edge_attr[:, :-1] = _apply_znorm(val_data.edge_attr[:, :-1], em, es)
            te_data.edge_attr[:, :-1] = _apply_znorm(te_data.edge_attr[:, :-1], em, es)

    # -- heterogeneous graph --------------------------------------------------
    if args.reverse_mp:
        tr_data = create_hetero_obj(
            tr_data.x, tr_data.y, tr_data.edge_index,
            tr_data.edge_attr, tr_data.timestamps, args,
        )
        val_data = create_hetero_obj(
            val_data.x, val_data.y, val_data.edge_index,
            val_data.edge_attr, val_data.timestamps, args,
        )
        te_data = create_hetero_obj(
            te_data.x, te_data.y, te_data.edge_index,
            te_data.edge_attr, te_data.timestamps, args,
        )

    logging.info(f"train data object: {tr_data}")
    logging.info(f"validation data object: {val_data}")
    logging.info(f"test data object: {te_data}")

    return tr_data, val_data, te_data, tr_inds, val_inds, te_inds, znorm_stats, feature_metadata
