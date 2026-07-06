"""Temporal day-boundary split matching MultiGNN's algorithm (torch-free)."""

import itertools
import logging

import numpy as np

log = logging.getLogger(__name__)


def temporal_split(
    timestamps_sec: np.ndarray,
    y: np.ndarray | None = None,
    split_ratios: tuple[float, float, float] = (0.6, 0.2, 0.2),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute temporal train/val/test indices using MultiGNN's day-boundary algorithm.

    Groups transactions into 24-hour buckets, then grid-searches all pairs of
    day boundaries ``(i, j)`` to find the split closest to ``split_ratios``.

    Args:
        timestamps_sec: Integer array of seconds since epoch-start (same as
            ``Timestamp_sec`` produced by ``add_timestamp_sec``).
        y: Optional label array — used only for logging illicit-rate stats.
        split_ratios: Target proportions for train / val / test.

    Returns:
        Tuple of ``(train_indices, val_indices, test_indices)`` as integer
        numpy arrays indexing into the original data.
    """
    timestamps_sec = np.asarray(timestamps_sec)
    n_days = int(timestamps_sec.max() / (3600 * 24) + 1)
    n_samples = len(timestamps_sec)

    daily_inds: list[np.ndarray] = []
    daily_trans: list[int] = []
    for day in range(n_days):
        lo = day * 24 * 3600
        hi = (day + 1) * 24 * 3600
        day_idx = np.where((timestamps_sec >= lo) & (timestamps_sec < hi))[0]
        daily_inds.append(day_idx)
        daily_trans.append(len(day_idx))

    d_ts = np.array(daily_trans)
    I = list(range(len(d_ts)))

    split_scores: dict[tuple[int, int], float] = {}
    for i, j in itertools.combinations(I, 2):
        split_totals = [d_ts[:i].sum(), d_ts[i:j].sum(), d_ts[j:].sum()]
        total = np.sum(split_totals)
        if total == 0:
            continue
        split_props = [v / total for v in split_totals]
        split_error = [abs(v - t) / t for v, t in zip(split_props, split_ratios)]
        split_scores[(i, j)] = max(split_error)

    best_i, best_j = min(split_scores, key=split_scores.get)
    split_days = [
        list(range(best_i)),
        list(range(best_i, best_j)),
        list(range(best_j, len(d_ts))),
    ]

    tr_inds = np.concatenate([daily_inds[d] for d in split_days[0]]) if split_days[0] else np.array([], dtype=int)
    val_inds = np.concatenate([daily_inds[d] for d in split_days[1]]) if split_days[1] else np.array([], dtype=int)
    te_inds = np.concatenate([daily_inds[d] for d in split_days[2]]) if split_days[2] else np.array([], dtype=int)

    log.info(
        "Temporal split — train: %.2f%% (%d), val: %.2f%% (%d), test: %.2f%% (%d)",
        len(tr_inds) / n_samples * 100, len(tr_inds),
        len(val_inds) / n_samples * 100, len(val_inds),
        len(te_inds) / n_samples * 100, len(te_inds),
    )
    if y is not None:
        y = np.asarray(y)
        for name, idx in [("train", tr_inds), ("val", val_inds), ("test", te_inds)]:
            if len(idx) > 0:
                ir = y[idx].astype(float).mean() * 100
                log.info("  %s IR: %.2f%%", name, ir)

    return tr_inds, val_inds, te_inds
