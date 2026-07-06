"""
MultiGNNAdapter — bridges Multi-GNN's imperative training API to the project's
standard adapter interface (fit / evaluate / save_model).
"""

import argparse
import contextlib
import json
import sys
from pathlib import Path
from typing import Any

from fairness_detection.models.adapters.base_model_adapter import (
    BaseModelAdapter,
    compute_metrics_at_threshold,
    find_best_threshold,
)

_multignn_path = str(Path(__file__).parents[4] / "external" / "Multi-GNN")
if _multignn_path not in sys.path:
    sys.path.insert(0, _multignn_path)

import logging  # noqa: E402
import tqdm as tqdm_mod  # noqa: E402
import torch  # noqa: E402
import wandb  # noqa: E402
from data_loading import get_data  # noqa: E402
from training import train_gnn, get_model  # noqa: E402
from train_util import (  # noqa: E402
    AddEgoIds, add_arange_ids, get_loaders, extract_param,
)
from util import create_parser  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import copy  # noqa: E402

from fairness_detection.models.data_loading_extended import (  # noqa: E402
    FeatureMetadata,
    ZNormStats,
    _apply_znorm,
    get_data_extended,
    z_norm,
)


class MultiGNNAdapter(BaseModelAdapter):
    """Wraps external/Multi-GNN training and inference."""

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self._config = config
        self._architecture = config.get("architecture", "gin")
        self._node_feature_specs = config.get("node_features")  # list[dict] or None
        self._extra_edge_features = config.get("extra_edge_features")  # list[str] or None
        self._args = self._build_args(config)
        self._data_config = self._load_data_config(config)
        # Populated after fit() / _load_data()
        self._tr_data = None
        self._val_data = None
        self._te_data = None
        self._tr_inds = None
        self._val_inds = None
        self._te_inds = None
        self._znorm_stats: ZNormStats | None = None
        self._feature_metadata: FeatureMetadata | None = None
        self._arange_ids_added = False
        # Per-split predictions from evaluate() — avoids a second forward pass
        self._split_results: dict[str, dict] | None = None
        self._best_thr: float = 0.5
        # Model + device persisted after _infer_gnn() for counterfactual re-scoring
        self._model: torch.nn.Module | None = None
        self._device: torch.device | None = None
        # Edge IDs from the most recent _perturb_and_predict call (for alignment)
        self._last_cf_edge_ids: np.ndarray | None = None
        # Perturbation mode for counterfactual re-scoring
        self._perturbation_mode: str = "full_graph"

    def _load_data(self) -> None:
        """Load data using the appropriate loader based on config."""
        if self._node_feature_specs or self._extra_edge_features:
            (
                self._tr_data, self._val_data, self._te_data,
                self._tr_inds, self._val_inds, self._te_inds,
                self._znorm_stats, self._feature_metadata,
            ) = get_data_extended(
                self._args, self._data_config,
                node_feature_specs=self._node_feature_specs,
                extra_edge_features=self._extra_edge_features,
                norm_mode=self._config.get("norm_mode", "per_split"),
            )
        else:
            (
                self._tr_data, self._val_data, self._te_data,
                self._tr_inds, self._val_inds, self._te_inds,
            ) = get_data(self._args, self._data_config)

    def fit(self) -> None:
        """Load data and delegate training to Multi-GNN's train_gnn()."""
        self._load_data()

        # chdir to Multi-GNN dir so extract_param() can find ./model_settings.json
        with self._patched_model_settings(), contextlib.chdir(Path(_multignn_path)):
            train_gnn(
                self._tr_data,
                self._val_data,
                self._te_data,
                self._tr_inds,
                self._val_inds,
                self._te_inds,
                self._args,
                self._data_config,
            )
            self._arange_ids_added = True

    def evaluate(self) -> dict[str, Any]:
        """Run inference on all splits. Returns metrics on test set.

        Requires fit() to have been called first (or a saved model available via
        unique_name when inference=true in config).
        """
        if self._te_data is None:
            self._load_data()

        with self._patched_model_settings(), contextlib.chdir(Path(_multignn_path)):
            return self._infer_gnn()

    def _init_model(self) -> tuple:
        """Init model architecture, load checkpoint. Returns loaders + transform.

        Must be called inside ``_patched_model_settings()`` / ``chdir(Multi-GNN)``.
        Sets ``self._model`` and ``self._device``.  Caller is responsible for
        calling ``wandb.finish()`` when done.
        """
        args = self._args
        data_config = self._data_config

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        wandb.init(
            mode="disabled",
            project="fairness_ibm",
            config={
                "epochs": args.n_epochs,
                "batch_size": args.batch_size,
                "model": args.model,
                "data": args.data,
                "num_neighbors": args.num_neighs,
                "lr": extract_param("lr", args),
                "n_hidden": extract_param("n_hidden", args),
                "n_gnn_layers": extract_param("n_gnn_layers", args),
                "loss": "ce",
                "w_ce1": extract_param("w_ce1", args),
                "w_ce2": extract_param("w_ce2", args),
                "dropout": extract_param("dropout", args),
                "final_dropout": extract_param("final_dropout", args),
                "n_heads": extract_param("n_heads", args) if args.model == "gat" else None,
            },
        )
        config = wandb.config

        transform = AddEgoIds() if args.ego else None
        if not self._arange_ids_added:
            add_arange_ids([self._tr_data, self._val_data, self._te_data])
            self._arange_ids_added = True

        tr_loader, val_loader, te_loader = get_loaders(
            self._tr_data, self._val_data, self._te_data,
            self._tr_inds, self._val_inds, self._te_inds,
            transform, args,
        )

        sample_batch = next(iter(tr_loader))
        model = get_model(sample_batch, config, args)

        if args.reverse_mp:
            from torch_geometric.nn import to_hetero
            model = to_hetero(model, self._te_data.metadata(), aggr="mean")

        logging.info("=> loading model checkpoint")
        ckpt_path = f'{data_config["paths"]["model_to_load"]}/checkpoint_{args.unique_name}.tar'
        checkpoint = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        logging.info("=> loaded checkpoint (epoch %d)", checkpoint["epoch"])

        self._model = model
        self._device = device

        return tr_loader, val_loader, te_loader, transform

    def _load_threshold_from_metrics(self) -> float:
        """Load best threshold from metrics.json saved during training.

        Falls back to 0.5 if the file is not found or lacks a ``threshold`` key.
        """
        output_dir = Path(self._config.get("output_dir", "models")).resolve()
        metrics_path = output_dir / "results" / "metrics.json"
        if metrics_path.exists():
            with open(metrics_path) as f:
                metrics = json.load(f)
            thr = metrics.get("threshold", 0.5)
            logging.info("Loaded threshold %.4f from %s", thr, metrics_path)
            return thr
        logging.warning(
            "metrics.json not found at %s, using default threshold 0.5",
            metrics_path,
        )
        return 0.5

    def _load_model_only(self) -> None:
        """Load data + model checkpoint + threshold without running inference.

        Sets everything ``_perturb_and_predict()`` needs but does NOT populate
        ``_split_results`` (no forward pass on any split).
        """
        if self._te_data is None:
            self._load_data()

        with self._patched_model_settings(), contextlib.chdir(Path(_multignn_path)):
            self._init_model()  # sets _model, _device
            wandb.finish()

        self._best_thr = self._load_threshold_from_metrics()
        logging.info("Model-only load complete (inference skipped)")

    def _infer_gnn(self) -> dict[str, Any]:
        """Run inference on train/val/test splits, compute unified metrics."""
        tr_loader, val_loader, te_loader, _transform = self._init_model()

        args = self._args
        model = self._model
        device = self._device

        # Run inference on all three splits
        predict_fn = self._predict_hetero if args.reverse_mp else self._predict_homo
        split_configs = [
            ("train", tr_loader, self._tr_inds, self._tr_data),
            ("val", val_loader, self._val_inds, self._val_data),
            ("test", te_loader, self._te_inds, self._te_data),
        ]

        self._split_results = {}
        for split_name, loader, inds, split_data in split_configs:
            logging.info("Running inference on %s split ...", split_name)
            y_pred, y_prob, edge_ids, y_true = predict_fn(
                loader, inds, model, split_data, device, args,
            )
            self._split_results[split_name] = {
                "y_pred": y_pred, "y_prob": y_prob,
                "edge_ids": edge_ids, "y_true": y_true,
            }

        # Best threshold from validation, metrics on test
        val_res = self._split_results["val"]
        te_res = self._split_results["test"]
        best_thr = find_best_threshold(val_res["y_true"], val_res["y_prob"])
        self._best_thr = best_thr
        logging.info("Best threshold on val: %.4f", best_thr)

        best_metrics = compute_metrics_at_threshold(
            te_res["y_true"], te_res["y_prob"], best_thr,
        )
        default_metrics = compute_metrics_at_threshold(
            te_res["y_true"], te_res["y_prob"], 0.5,
        )

        wandb.finish()
        return {
            "f1": best_metrics["f1"],
            "precision": best_metrics["precision"],
            "recall": best_metrics["recall"],
            "threshold": best_thr,
            "f1_default": default_metrics["f1"],
            "precision_default": default_metrics["precision"],
            "recall_default": default_metrics["recall"],
        }

    def predict(self, X: pd.DataFrame = None) -> tuple[np.ndarray, np.ndarray]:
        """Return per-edge (y_pred, y_prob) for ALL edges.

        Widens the ``BaseModelAdapter.predict`` signature: ``X`` is optional here.
        If *X* is ``None`` or matches the original data, returns cached
        predictions from ``evaluate()`` (combined across all splits).
        If *X* contains modified fairness columns (counterfactual world),
        the graph features are perturbed and the model is re-run on all
        edges to produce new predictions.

        When called with fairness changes before ``evaluate()`` has run
        (e.g. from the counterfactual pipeline), only the model checkpoint
        and threshold are loaded — full split inference is skipped.
        """
        if self._model is None and self._split_results is None:
            # Neither model nor cached results available yet.
            if X is not None and (self._node_feature_specs or self._extra_edge_features):
                # CF path: only need model + threshold, skip full inference
                self._load_model_only()
            else:
                self.evaluate()

        if X is None or not self._has_fairness_changes(X):
            if self._split_results is None:
                # _load_model_only was used but caller wants cached predictions
                self.evaluate()
            return self._get_all_predictions()

        return self._perturb_and_predict(X)

    def _get_all_predictions(self) -> tuple[np.ndarray, np.ndarray]:
        """Combine cached predictions from all splits into full-edge arrays."""
        n_edges = self._te_data.edge_index.shape[1]
        y_pred = np.full(n_edges, np.nan)
        y_prob = np.full(n_edges, np.nan)
        for res in self._split_results.values():
            eids = res["edge_ids"]
            y_pred[eids] = (res["y_prob"] >= self._best_thr).astype(int)
            y_prob[eids] = res["y_prob"]
        return y_pred, y_prob

    # ------------------------------------------------------------------
    # Counterfactual re-scoring
    # ------------------------------------------------------------------

    def set_perturbation_mode(self, mode: str) -> None:
        """Set perturbation mode for counterfactual re-scoring.

        Args:
            mode: ``"full_graph"`` (default) perturbs all nodes/edges
                globally before inference.  ``"ego_isolation"`` samples
                from the factual graph and swaps CF features only for
                seed-edge endpoints per batch (batch_size=1), eliminating
                graph interference.
        """
        valid = ("full_graph", "ego_isolation")
        if mode not in valid:
            raise ValueError(
                f"Unknown perturbation_mode '{mode}'. Must be one of {valid}."
            )
        self._perturbation_mode = mode

    def _has_fairness_changes(self, X: pd.DataFrame) -> bool:
        """Return True if *X* has different fairness column values vs. original."""
        fm = self._feature_metadata
        if fm is None or fm.original_df_fairness is None:
            return False
        orig = fm.original_df_fairness

        # X may be restricted to test-split rows — align original accordingly
        if len(X) != len(orig):
            te_inds = self._te_inds.numpy() if self._te_inds is not None else None
            if te_inds is not None and len(X) == len(te_inds):
                orig = orig.iloc[te_inds].reset_index(drop=True)
            else:
                # Unreconcilable length — conservatively assume changed
                return True

        for col in orig.columns:
            if col not in X.columns:
                continue
            if not np.array_equal(orig[col].values, X[col].values):
                return True
        return False

    def _perturb_and_predict(
        self, df_world: pd.DataFrame,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Perturb graph features according to *df_world* and run inference.

        Only fairness-related features (country, mediator) are changed;
        topology, ports, and time-deltas are kept from the original graph.

        Two modes (controlled by ``set_perturbation_mode``):

        * **full_graph** (default): perturb ALL nodes/edges globally, then
          sample neighborhoods from the perturbed graph.  Fast, but
          neighbors carry CF features → graph interference.
        * **ego_isolation**: compute CF tensors but sample from the
          **factual** graph.  Per batch, only the seed-edge endpoints
          and the seed edge itself receive CF features (batch_size=1).
          Eliminates interference at the cost of speed.
        """
        if self._perturbation_mode == "ego_isolation":
            return self._perturb_and_predict_ego(df_world)
        return self._perturb_and_predict_full(df_world)

    # --- full_graph mode (original behaviour) -----------------------------

    def _perturb_and_predict_full(
        self, df_world: pd.DataFrame,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Full-graph perturbation: perturb everything, then inference."""
        fm = self._feature_metadata
        args = self._args
        model = self._model
        device = self._device

        # --- deep-copy test graph (contains ALL edges) --------------------
        # After evaluate(), te_data.edge_attr already has arange IDs prepended.
        te_data = copy.deepcopy(self._te_data)
        edge_attr_replaced = False  # track if we replace edge_attr (without IDs)

        # --- perturb node features ----------------------------------------
        if fm.node_feature_specs:
            new_x = self._perturb_node_features(df_world, fm)
            new_x = self._normalize_node_features(new_x, fm)
            # Apply to te_data (all splits share the same x tensor)
            if args.reverse_mp:
                te_data["node"].x = new_x
            else:
                te_data.x = new_x

        # --- perturb edge features ----------------------------------------
        if fm.extra_edge_feature_names:
            new_edge_attr = self._perturb_edge_features(df_world, fm)
            # Append ports/tds from original (topology-invariant)
            if fm.te_ports_tds_cols is not None:
                new_edge_attr = torch.cat([new_edge_attr, fm.te_ports_tds_cols], dim=1)
            new_edge_attr = self._normalize_edge_features(new_edge_attr)
            edge_attr_replaced = True
            # Handle hetero conversion
            if args.reverse_mp:
                from data_util import create_hetero_obj
                te_data = create_hetero_obj(
                    new_x if fm.node_feature_specs else te_data["node"].x,
                    te_data["node", "to", "node"].y,
                    te_data["node", "to", "node"].edge_index,
                    new_edge_attr,
                    te_data["node", "to", "node"].timestamps,
                    args,
                )
            else:
                te_data.edge_attr = new_edge_attr
        elif fm.node_feature_specs and args.reverse_mp:
            # Node features changed but no edge features to rebuild — re-create
            # hetero object to propagate the new x.  The edge_attr here still
            # has arange IDs from the deep-copy, so strip them before rebuild.
            from data_util import create_hetero_obj
            fwd = te_data["node", "to", "node"]
            te_data = create_hetero_obj(
                new_x, fwd.y, fwd.edge_index,
                fwd.edge_attr[:, 1:],  # strip arange ID column
                fwd.timestamps, args,
            )
            edge_attr_replaced = True

        # --- add arange IDs (only if edge_attr was rebuilt without them) ---
        if edge_attr_replaced:
            if args.reverse_mp:
                ea = te_data["node", "to", "node"].edge_attr
                te_data["node", "to", "node"].edge_attr = torch.cat(
                    [torch.arange(ea.shape[0]).view(-1, 1), ea], dim=1,
                )
                offset = ea.shape[0]
                ra = te_data["node", "rev_to", "node"].edge_attr
                te_data["node", "rev_to", "node"].edge_attr = torch.cat(
                    [torch.arange(offset, ra.shape[0] + offset).view(-1, 1), ra], dim=1,
                )
            else:
                te_data.edge_attr = torch.cat(
                    [torch.arange(te_data.edge_attr.shape[0]).view(-1, 1), te_data.edge_attr],
                    dim=1,
                )
        # else: te_data already has arange IDs from the deep-copy

        transform = AddEgoIds() if args.ego else None

        # Score ALL edges (not just test) so CF predictions cover the full
        # graph, matching XGB behaviour and avoiding alignment complexity.
        all_inds = torch.cat([self._tr_inds, self._val_inds, self._te_inds])

        from torch_geometric.loader import LinkNeighborLoader
        if args.reverse_mp:
            edge_label_index = te_data["node", "to", "node"].edge_index[:, all_inds]
            edge_label = te_data["node", "to", "node"].y[all_inds]
            cf_loader = LinkNeighborLoader(
                te_data, num_neighbors=args.num_neighs,
                edge_label_index=(("node", "to", "node"), edge_label_index),
                edge_label=edge_label, batch_size=args.batch_size,
                shuffle=False, transform=transform,
            )
        else:
            cf_loader = LinkNeighborLoader(
                te_data, num_neighbors=args.num_neighs,
                edge_label_index=te_data.edge_index[:, all_inds],
                edge_label=te_data.y[all_inds],
                batch_size=args.batch_size, shuffle=False, transform=transform,
            )

        # --- run forward pass ---------------------------------------------
        predict_fn = self._predict_hetero if args.reverse_mp else self._predict_homo
        y_pred, y_prob, edge_ids, _y_true = predict_fn(
            cf_loader, all_inds, model, te_data, device, args,
        )

        # Apply best threshold from validation
        y_pred = (y_prob >= self._best_thr).astype(int)
        self._last_cf_edge_ids = edge_ids
        return y_pred, y_prob

    # --- ego_isolation mode -----------------------------------------------

    def _perturb_and_predict_ego(
        self, df_world: pd.DataFrame,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Ego-graph isolation: factual graph + per-batch CF swap.

        Computes CF node/edge tensors but does NOT apply them to the
        global graph.  Instead, a ``LinkNeighborLoader`` with
        ``batch_size=1`` samples from the factual graph, and only the
        seed-edge endpoints (+ the seed edge itself) receive CF features
        inside the prediction loop.  This eliminates graph interference.
        """
        fm = self._feature_metadata
        args = self._args
        model = self._model
        device = self._device
        te_data = self._te_data  # factual graph — no deep-copy

        # --- build CF node tensor (normalized) ----------------------------
        cf_node_x = None
        if fm.node_feature_specs:
            cf_node_x = self._perturb_node_features(df_world, fm)
            cf_node_x = self._normalize_node_features(
                cf_node_x, fm, use_stored_stats=True,
            )

        # --- build CF edge tensor (normalized, no arange IDs) -------------
        cf_edge_attr = None
        if fm.extra_edge_feature_names:
            cf_edge_attr = self._perturb_edge_features(df_world, fm)
            if fm.te_ports_tds_cols is not None:
                cf_edge_attr = torch.cat([cf_edge_attr, fm.te_ports_tds_cols], dim=1)
            cf_edge_attr = self._normalize_edge_features(
                cf_edge_attr, use_stored_stats=True,
            )

        transform = AddEgoIds() if args.ego else None

        all_inds = torch.cat([self._tr_inds, self._val_inds, self._te_inds])

        from torch_geometric.loader import LinkNeighborLoader
        if args.reverse_mp:
            edge_label_index = te_data["node", "to", "node"].edge_index[:, all_inds]
            edge_label = te_data["node", "to", "node"].y[all_inds]
            cf_loader = LinkNeighborLoader(
                te_data, num_neighbors=args.num_neighs,
                edge_label_index=(("node", "to", "node"), edge_label_index),
                edge_label=edge_label, batch_size=1,
                shuffle=False, transform=transform,
            )
        else:
            cf_loader = LinkNeighborLoader(
                te_data, num_neighbors=args.num_neighs,
                edge_label_index=te_data.edge_index[:, all_inds],
                edge_label=te_data.y[all_inds],
                batch_size=1, shuffle=False, transform=transform,
            )

        logging.info(
            "ego_isolation: %d batches (batch_size=1), cf_node_x=%s, cf_edge_attr=%s",
            len(all_inds),
            cf_node_x.shape if cf_node_x is not None else None,
            cf_edge_attr.shape if cf_edge_attr is not None else None,
        )

        # --- run forward pass with per-batch CF swap ----------------------
        # ego_isolation uses batch_size=1 → single-node subgraphs break
        # BatchNorm in training mode; switch to eval for this path only.
        was_training = model.training
        model.eval()

        predict_fn = self._predict_hetero if args.reverse_mp else self._predict_homo
        y_pred, y_prob, edge_ids, _y_true = predict_fn(
            cf_loader, all_inds, model, te_data, device, args,
            cf_node_x=cf_node_x, cf_edge_attr=cf_edge_attr,
        )

        if was_training:
            model.train()

        y_pred = (y_prob >= self._best_thr).astype(int)
        self._last_cf_edge_ids = edge_ids
        return y_pred, y_prob

    # --- shared normalization helpers -------------------------------------

    def _normalize_node_features(
        self, new_x: torch.Tensor, fm: FeatureMetadata,
        *, use_stored_stats: bool = False,
    ) -> torch.Tensor:
        """Normalize node feature tensor according to config norm_mode."""
        norm_mode = self._config.get("norm_mode", "per_split")
        if use_stored_stats and norm_mode == "per_split":
            # Use factual graph stats for ego_isolation CF normalization
            if fm.node_continuous_indices:
                idx = 0
                for ci in self._znorm_stats.continuous_col_indices:
                    m = self._znorm_stats.node_mean[idx : idx + 1]
                    s = self._znorm_stats.node_std[idx : idx + 1]
                    new_x[:, ci] = _apply_znorm(new_x[:, ci : ci + 1], m, s).squeeze(1)
                    idx += 1
            else:
                new_x = _apply_znorm(
                    new_x, self._znorm_stats.node_mean, self._znorm_stats.node_std,
                )
            return new_x
        if norm_mode == "per_split":
            if fm.node_continuous_indices:
                for ci in self._znorm_stats.continuous_col_indices:
                    new_x[:, ci] = z_norm(new_x[:, ci : ci + 1]).squeeze(1)
            else:
                new_x = z_norm(new_x)
        else:
            if fm.node_continuous_indices:
                idx = 0
                for ci in self._znorm_stats.continuous_col_indices:
                    m = self._znorm_stats.node_mean[idx : idx + 1]
                    s = self._znorm_stats.node_std[idx : idx + 1]
                    new_x[:, ci] = _apply_znorm(new_x[:, ci : ci + 1], m, s).squeeze(1)
                    idx += 1
            else:
                new_x = _apply_znorm(
                    new_x, self._znorm_stats.node_mean, self._znorm_stats.node_std,
                )
        return new_x

    def _normalize_edge_features(
        self, new_edge_attr: torch.Tensor,
        *, use_stored_stats: bool = False,
    ) -> torch.Tensor:
        """Normalize edge feature tensor according to config norm_mode."""
        norm_mode = self._config.get("norm_mode", "per_split")
        is_rgcn = self._znorm_stats.is_rgcn if self._znorm_stats else False
        if use_stored_stats and norm_mode == "per_split":
            # Use factual graph stats for ego_isolation CF normalization
            if is_rgcn:
                new_edge_attr[:, :-1] = _apply_znorm(
                    new_edge_attr[:, :-1],
                    self._znorm_stats.edge_mean, self._znorm_stats.edge_std,
                )
            else:
                new_edge_attr = _apply_znorm(
                    new_edge_attr, self._znorm_stats.edge_mean, self._znorm_stats.edge_std,
                )
            return new_edge_attr
        if norm_mode == "per_split":
            if is_rgcn:
                new_edge_attr[:, :-1] = z_norm(new_edge_attr[:, :-1])
            else:
                new_edge_attr = z_norm(new_edge_attr)
        else:
            if is_rgcn:
                new_edge_attr[:, :-1] = _apply_znorm(
                    new_edge_attr[:, :-1],
                    self._znorm_stats.edge_mean, self._znorm_stats.edge_std,
                )
            else:
                new_edge_attr = _apply_znorm(
                    new_edge_attr, self._znorm_stats.edge_mean, self._znorm_stats.edge_std,
                )
        return new_edge_attr

    def _perturb_node_features(
        self, df_world: pd.DataFrame, fm: FeatureMetadata,
    ) -> torch.Tensor:
        """Rebuild the node feature tensor *x* from *df_world*'s fairness columns.

        Per the counterfactual design, ALL nodes in the graph are updated (not
        just test-set nodes), so the GNN's message-passing sees a fully
        consistent counterfactual world.

        When the counterfactual column is uniform (same value for all rows —
        the common case for CF-ref/TE/SE worlds), every node gets that value.
        Otherwise, nodes are updated per-edge using from_id/to_id.
        """
        raw_x = fm.raw_node_x.clone()
        max_n_id = raw_x.shape[0]

        for spec in fm.node_feature_specs:
            col = spec["col"]
            ftype = spec["type"]
            from_col = f"from_{col}"
            to_col = f"to_{col}"

            # Detect if the counterfactual column is uniform (common case).
            from_uniform_val = None
            to_uniform_val = None
            if from_col in df_world.columns:
                uniq = df_world[from_col].unique()
                if len(uniq) == 1:
                    from_uniform_val = uniq[0]
            if to_col in df_world.columns:
                uniq = df_world[to_col].unique()
                if len(uniq) == 1:
                    to_uniform_val = uniq[0]

            if ftype == "categorical":
                dummy_cols = fm.node_category_maps.get(col, [])
                if not dummy_cols:
                    continue
                # Find start position of this feature's one-hot block in x
                start_idx = self._find_feature_start(col, fm)
                if start_idx is None:
                    continue
                n_cats = len(dummy_cols)

                if from_uniform_val is not None and to_uniform_val is not None:
                    # Uniform counterfactual — update ALL nodes at once
                    # from_ and to_ may differ (e.g. CF ref: US→US, but target
                    # Saudi→Saudi). Each node is either a sender or receiver;
                    # since country is a node property, use a single value.
                    # If from==to (the usual case), all nodes get the same value.
                    # If from!=to, we assign per-node below.
                    if from_uniform_val == to_uniform_val:
                        raw_x[:, start_idx : start_idx + n_cats] = 0.0
                        self._set_categorical(
                            raw_x, range(max_n_id), col, from_uniform_val,
                            dummy_cols, start_idx,
                        )
                        continue
                    # from != to: assign per-node using full edge set
                    # (fall through to per-node path)

                # Per-node path: collect node→value mapping from df_world
                node_vals = self._collect_node_values(
                    df_world, from_col, to_col, fm,
                )
                for nid, val in node_vals.items():
                    if nid >= max_n_id:
                        continue
                    raw_x[nid, start_idx : start_idx + n_cats] = 0.0
                    self._set_categorical(
                        raw_x, [nid], col, val, dummy_cols, start_idx,
                    )

            else:  # continuous
                pos = fm.node_continuous_indices.get(col)
                if pos is None:
                    continue

                if from_uniform_val is not None and to_uniform_val is not None:
                    if from_uniform_val == to_uniform_val:
                        fval = float(from_uniform_val) if from_uniform_val is not None else 0.0
                        raw_x[:, pos] = fval
                        continue

                # Per-node path
                node_vals = self._collect_node_values(
                    df_world, from_col, to_col, fm,
                )
                for nid, val in node_vals.items():
                    if nid >= max_n_id:
                        continue
                    raw_x[nid, pos] = float(val) if val is not None else 0.0

        return raw_x

    @staticmethod
    def _find_feature_start(col: str, fm: FeatureMetadata) -> int | None:
        """Return the start column index in the x tensor for a given feature."""
        offset = 0
        for s in fm.node_feature_specs:
            if s["col"] == col:
                return offset
            if s["type"] == "categorical":
                offset += len(fm.node_category_maps.get(s["col"], []))
            else:
                offset += 1
        return None

    @staticmethod
    def _set_categorical(
        x: torch.Tensor,
        node_ids,
        col: str,
        val,
        dummy_cols: list[str],
        start_idx: int,
    ) -> None:
        """Set one-hot encoding for *val* at *start_idx* for given nodes."""
        target_dummy = f"{col}_{val}"
        if target_dummy in dummy_cols:
            cat_idx = dummy_cols.index(target_dummy)
            for nid in node_ids:
                x[nid, start_idx + cat_idx] = 1.0
        else:
            unknown_dummy = f"{col}_Unknown"
            if unknown_dummy in dummy_cols:
                cat_idx = dummy_cols.index(unknown_dummy)
                for nid in node_ids:
                    x[nid, start_idx + cat_idx] = 1.0
            logging.warning(
                "Category '%s' for feature '%s' not in training vocab", val, col,
            )

    @staticmethod
    def _collect_node_values(
        df_world: pd.DataFrame,
        from_col: str,
        to_col: str,
        fm: FeatureMetadata,
    ) -> dict[int, Any]:
        """Build node_id → value mapping from edge-level DataFrame columns.

        ``from_col`` has priority: if a node appears as both sender and
        receiver, its value comes from ``from_col``.  This matches the
        training-time behaviour in ``_build_node_features`` which uses
        ``keep="first"`` after concatenating from_side before to_side.
        """
        node_vals: dict[int, Any] = {}
        if from_col in df_world.columns:
            from_ids = (
                df_world["from_id"].to_numpy()
                if "from_id" in df_world.columns
                else fm.from_ids
            )
            seen = set()
            for idx in range(len(df_world)):
                nid = int(from_ids[idx])
                if nid not in seen:
                    node_vals[nid] = df_world[from_col].iat[idx]
                    seen.add(nid)
        if to_col in df_world.columns:
            to_ids = (
                df_world["to_id"].to_numpy()
                if "to_id" in df_world.columns
                else fm.to_ids
            )
            seen_to = set()
            for idx in range(len(df_world)):
                nid = int(to_ids[idx])
                if nid not in seen_to:
                    # Only set from to_col if not already set by from_col,
                    # preserving the from-side intervention for dual-role nodes.
                    if nid not in node_vals:
                        node_vals[nid] = df_world[to_col].iat[idx]
                    seen_to.add(nid)
        return node_vals

    def _perturb_edge_features(
        self, df_world: pd.DataFrame, fm: FeatureMetadata,
    ) -> torch.Tensor:
        """Rebuild edge_attr with modified extra edge feature columns.

        When *df_world* is a test-subset (fewer rows than the full edge set),
        ``te_inds`` is used to map subset rows to positions in the full tensor.
        """
        raw_ea = fm.raw_edge_attr.clone()
        n_base = fm.n_base_edge_features
        n_full = raw_ea.shape[0]

        # Determine row mapping: df_world rows → full-tensor rows
        te_inds = self._te_inds.numpy() if self._te_inds is not None else None
        is_subset = len(df_world) != n_full

        for i, col_name in enumerate(fm.extra_edge_feature_names):
            if col_name not in df_world.columns:
                continue
            new_vals = pd.to_numeric(df_world[col_name], errors="coerce").fillna(0.0).to_numpy()
            col_idx = n_base + i

            if not is_subset:
                raw_ea[:, col_idx] = torch.tensor(new_vals, dtype=torch.float)
            elif te_inds is not None and len(new_vals) == len(te_inds):
                raw_ea[te_inds, col_idx] = torch.tensor(new_vals, dtype=torch.float)
            else:
                logging.warning(
                    "Edge feature '%s': cannot map %d values to %d edges, skipping",
                    col_name, len(new_vals), n_full,
                )

        return raw_ea

    def get_test_edge_ids(self) -> np.ndarray:
        """Return original CSV row indices for test-split edges."""
        if self._te_inds is None:
            self._load_data()
        return self._te_inds.numpy()

    def get_last_cf_edge_ids(self) -> np.ndarray | None:
        """Return edge_ids from the most recent _perturb_and_predict call."""
        return self._last_cf_edge_ids

    def get_predictions_df(self) -> pd.DataFrame:
        """Return full DataFrame with split, y_true, y_pred, y_prob, y_pred_best columns.

        Uses predictions cached by evaluate(). Calls evaluate() if needed.
        """
        if self._split_results is None:
            self.evaluate()

        # Read the source CSV (same file used by get_data / get_data_extended)
        csv_path = (
            f"{self._data_config['paths']['aml_data']}"
            f"/{self._args.data}/formatted_transactions.csv"
        )
        df_full = pd.read_csv(csv_path)

        # Prepare prediction columns (NaN by default for rows not in any split)
        n_rows = len(df_full)
        split_col = np.full(n_rows, "", dtype=object)
        y_true_col = np.full(n_rows, np.nan)
        y_pred_col = np.full(n_rows, np.nan)
        y_prob_col = np.full(n_rows, np.nan)
        y_pred_best_col = np.full(n_rows, np.nan)

        for split_name, res in self._split_results.items():
            edge_ids = res["edge_ids"]
            split_col[edge_ids] = split_name
            y_true_col[edge_ids] = res["y_true"]
            y_pred_col[edge_ids] = (res["y_prob"] >= 0.5).astype(int)
            y_prob_col[edge_ids] = res["y_prob"]
            y_pred_best_col[edge_ids] = (res["y_prob"] >= self._best_thr).astype(int)

        df_full["split"] = split_col
        df_full["y_true"] = y_true_col
        df_full["y_pred"] = y_pred_col
        df_full["y_prob"] = y_prob_col
        df_full["y_pred_best"] = y_pred_best_col

        return df_full

    # ------------------------------------------------------------------
    # Prediction helpers (mirrors evaluate_homo / evaluate_hetero but
    # returns predictions + probabilities alongside F1)
    # ------------------------------------------------------------------

    @staticmethod
    @torch.no_grad()
    def _predict_homo(
        loader, inds, model, data, device, args,
        *, cf_node_x=None, cf_edge_attr=None,
    ):
        """Like evaluate_homo but returns (y_pred, y_prob, edge_ids, y_true).

        When *cf_node_x* / *cf_edge_attr* are provided (ego_isolation
        mode), the batch is loaded from the **factual** graph and only
        seed-edge endpoints + seed edges receive CF features before the
        forward pass.
        """
        all_preds = []
        all_probs = []
        all_edge_ids = []
        ground_truths = []
        recover = getattr(args, 'recover_missing_edges', False)
        for batch in tqdm_mod.tqdm(loader, disable=not args.tqdm):
            # Identify seed edges in this batch (mirrors evaluate_homo)
            inds_cpu = inds.detach().cpu()
            batch_edge_inds = inds_cpu[batch.input_id.detach().cpu()]
            batch_edge_ids = loader.data.edge_attr.detach().cpu()[batch_edge_inds, 0]
            mask = torch.isin(batch.edge_attr[:, 0].detach().cpu(), batch_edge_ids)

            # Re-inject seed edges missing from the sampled subgraph
            missing = ~torch.isin(batch_edge_ids, batch.edge_attr[:, 0].detach().cpu())
            if missing.sum() != 0 and recover:
                missing_ids = batch_edge_ids[missing].int()
                n_ids = batch.n_id
                add_edge_index = data.edge_index[:, missing_ids].detach().clone()
                node_mapping = {v.item(): i for i, v in enumerate(n_ids)}
                add_edge_index = torch.tensor(
                    [[node_mapping[v.item()] for v in row] for row in add_edge_index]
                )
                add_edge_attr = data.edge_attr[missing_ids, :].detach().clone()
                add_y = data.y[missing_ids].detach().clone()

                batch.edge_index = torch.cat((batch.edge_index, add_edge_index), 1)
                batch.edge_attr = torch.cat((batch.edge_attr, add_edge_attr), 0)
                batch.y = torch.cat((batch.y, add_y), 0)
                mask = torch.cat((mask, torch.ones(add_y.shape[0], dtype=torch.bool)))

            # --- ego_isolation: swap CF features for seed-edge only -------
            if cf_node_x is not None:
                seed_src = batch.edge_index[0, mask]
                seed_dst = batch.edge_index[1, mask]
                seed_nodes_local = torch.unique(torch.cat([seed_src, seed_dst]))
                seed_nodes_global = batch.n_id[seed_nodes_local]
                if args.ego:
                    # AddEgoIds appended a column — preserve it
                    batch.x[seed_nodes_local, :-1] = cf_node_x[seed_nodes_global]
                else:
                    batch.x[seed_nodes_local] = cf_node_x[seed_nodes_global]

            if cf_edge_attr is not None:
                seed_global_ids = batch.edge_attr[:, 0][mask].long()
                batch.edge_attr[mask, 1:] = cf_edge_attr[seed_global_ids]

            # Collect edge IDs before stripping the arange column
            all_edge_ids.append(batch.edge_attr[:, 0][mask].long().cpu())

            # Strip arange ID column
            batch.edge_attr = batch.edge_attr[:, 1:]

            batch.to(device)
            out = model(batch.x, batch.edge_index, batch.edge_attr)
            out = out[mask]

            all_preds.append(out.argmax(dim=-1).cpu())
            all_probs.append(torch.softmax(out, dim=1)[:, 1].cpu())
            ground_truths.append(batch.y[mask].cpu())

        y_pred = torch.cat(all_preds).numpy()
        y_prob = torch.cat(all_probs).numpy()
        edge_ids = torch.cat(all_edge_ids).numpy()
        y_true = torch.cat(ground_truths).numpy()
        return y_pred, y_prob, edge_ids, y_true

    @staticmethod
    @torch.no_grad()
    def _predict_hetero(
        loader, inds, model, data, device, args,
        *, cf_node_x=None, cf_edge_attr=None,
    ):
        """Like evaluate_hetero but returns (y_pred, y_prob, edge_ids, y_true).

        See ``_predict_homo`` for ego_isolation CF swap semantics.
        """
        all_preds = []
        all_probs = []
        all_edge_ids = []
        ground_truths = []
        recover = getattr(args, 'recover_missing_edges', False)
        for batch in tqdm_mod.tqdm(loader, disable=not args.tqdm):
            # Identify seed edges in this batch (mirrors evaluate_hetero)
            inds_cpu = inds.detach().cpu()
            batch_edge_inds = inds_cpu[batch['node', 'to', 'node'].input_id.detach().cpu()]
            batch_edge_ids = loader.data['node', 'to', 'node'].edge_attr.detach().cpu()[batch_edge_inds, 0]
            mask = torch.isin(
                batch['node', 'to', 'node'].edge_attr[:, 0].detach().cpu(),
                batch_edge_ids,
            )

            # Re-inject seed edges missing from the sampled subgraph
            missing = ~torch.isin(
                batch_edge_ids,
                batch['node', 'to', 'node'].edge_attr[:, 0].detach().cpu(),
            )
            if missing.sum() != 0 and recover:
                missing_ids = batch_edge_ids[missing].int()
                n_ids = batch['node'].n_id
                add_edge_index = data['node', 'to', 'node'].edge_index[:, missing_ids].detach().clone()
                node_mapping = {v.item(): i for i, v in enumerate(n_ids)}
                add_edge_index = torch.tensor(
                    [[node_mapping[v.item()] for v in row] for row in add_edge_index]
                )
                add_edge_attr = data['node', 'to', 'node'].edge_attr[missing_ids, :].detach().clone()
                add_y = data['node', 'to', 'node'].y[missing_ids].detach().clone()

                batch['node', 'to', 'node'].edge_index = torch.cat(
                    (batch['node', 'to', 'node'].edge_index, add_edge_index), 1,
                )
                batch['node', 'to', 'node'].edge_attr = torch.cat(
                    (batch['node', 'to', 'node'].edge_attr, add_edge_attr), 0,
                )
                batch['node', 'to', 'node'].y = torch.cat(
                    (batch['node', 'to', 'node'].y, add_y), 0,
                )
                mask = torch.cat((mask, torch.ones(add_y.shape[0], dtype=torch.bool)))

            # --- ego_isolation: swap CF features for seed-edge only -------
            if cf_node_x is not None:
                fwd = batch['node', 'to', 'node']
                seed_src = fwd.edge_index[0, mask]
                seed_dst = fwd.edge_index[1, mask]
                seed_nodes_local = torch.unique(torch.cat([seed_src, seed_dst]))
                seed_nodes_global = batch['node'].n_id[seed_nodes_local]
                if args.ego:
                    batch['node'].x[seed_nodes_local, :-1] = cf_node_x[seed_nodes_global]
                else:
                    batch['node'].x[seed_nodes_local] = cf_node_x[seed_nodes_global]

            if cf_edge_attr is not None:
                fwd = batch['node', 'to', 'node']
                seed_global_ids = fwd.edge_attr[:, 0][mask].long()
                fwd.edge_attr[mask, 1:] = cf_edge_attr[seed_global_ids]

            # Collect edge IDs before stripping the arange column
            all_edge_ids.append(
                batch['node', 'to', 'node'].edge_attr[:, 0][mask].long().cpu()
            )

            # Strip arange ID column
            batch['node', 'to', 'node'].edge_attr = batch['node', 'to', 'node'].edge_attr[:, 1:]
            batch['node', 'rev_to', 'node'].edge_attr = batch['node', 'rev_to', 'node'].edge_attr[:, 1:]

            batch.to(device)
            out = model(batch.x_dict, batch.edge_index_dict, batch.edge_attr_dict)
            out = out[('node', 'to', 'node')]
            out = out[mask]

            all_preds.append(out.argmax(dim=-1).cpu())
            all_probs.append(torch.softmax(out, dim=1)[:, 1].cpu())
            ground_truths.append(batch['node', 'to', 'node'].y[mask].cpu())

        y_pred = torch.cat(all_preds).numpy()
        y_prob = torch.cat(all_probs).numpy()
        edge_ids = torch.cat(all_edge_ids).numpy()
        y_true = torch.cat(ground_truths).numpy()
        return y_pred, y_prob, edge_ids, y_true

    def save_model(self, path: str) -> None:
        """No-op: train_gnn() saves the model when config save_model=true.

        Set save_model: true and unique_name in conf/base/models.yaml (or via
        CLI override) to control checkpointing through Multi-GNN.
        """

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _deep_merge(base: dict, overrides: dict) -> dict:
        """Recursively merge overrides into base dict."""
        for key, val in overrides.items():
            if isinstance(val, dict) and isinstance(base.get(key), dict):
                MultiGNNAdapter._deep_merge(base[key], val)
            else:
                base[key] = val
        return base

    @contextlib.contextmanager
    def _patched_model_settings(self):
        """Temporarily patch model_settings.json with overrides from config.

        Reads config["model_settings"] (mirrors the full model_settings.json
        structure) and deep-merges into the root of the JSON. The original
        file is always restored on exit.
        """
        settings_path = Path(_multignn_path) / "model_settings.json"
        original = settings_path.read_text()
        try:
            overrides = self._config.get("model_settings", {})
            if overrides:
                settings = json.loads(original)
                self._deep_merge(settings, overrides)
                settings_path.write_text(json.dumps(settings, indent=2))
            yield
        finally:
            settings_path.write_text(original)

    def _build_args(self, config: dict) -> argparse.Namespace:
        """Build an argparse.Namespace using Multi-GNN's own parser for defaults,
        then override with values from our config dict."""
        parser = create_parser()
        # Parse with only the required args to get all defaults
        args = parser.parse_args([
            "--data", config.get("pipeline", "extended"),
            "--model", self._architecture,
        ])
        # Override from config
        config_to_arg = {
            "n_epochs": "n_epochs",
            "batch_size": "batch_size",
            "num_neighs": "num_neighs",
            "seed": "seed",
            "emlps": "emlps",
            "reverse_mp": "reverse_mp",
            "ego": "ego",
            "ports": "ports",
            "tds": "tds",
            "tqdm": "tqdm",
            "testing": "testing",
            "save_model": "save_model",
            "unique_name": "unique_name",
            "finetune": "finetune",
            "inference": "inference",
            "recover_missing_edges": "recover_missing_edges",
        }
        for cfg_key, arg_key in config_to_arg.items():
            if cfg_key in config:
                setattr(args, arg_key, config[cfg_key])
        # avg_tps is accessed in inference.py but missing from Multi-GNN's parser
        args.avg_tps = config.get("avg_tps", False)
        return args

    def _load_data_config(self, config: dict) -> dict:
        with open(Path(_multignn_path) / "data_config.json") as f:
            data_config = json.load(f)
        # Resolve all paths to absolute so they survive chdir into external/Multi-GNN/
        data_config["paths"]["aml_data"] = str(
            Path(config.get("processed_base_dir", "data/ibm/small_HI/processed")).resolve()
        )
        output_dir = Path(config.get("output_dir", "models")).resolve()
        data_config["paths"]["model_to_save"] = str(output_dir / "model")
        data_config["paths"]["model_to_load"] = str(output_dir / "model")
        return data_config
