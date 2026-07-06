"""Base class for all model adapters in this project."""

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)


def find_best_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Find the threshold that maximises F1 via the precision-recall curve."""
    prec, rec, thr = precision_recall_curve(y_true, y_prob)
    f1_scores = 2 * prec * rec / (prec + rec + 1e-8)
    return float(thr[f1_scores[:-1].argmax()])


def compute_metrics_at_threshold(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float,
) -> dict[str, float]:
    """Compute f1 / precision / recall at a given decision threshold."""
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    return {
        "f1": float(f1_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred)),
    }


class BaseModelAdapter(ABC):
    """Abstract base class for model adapters.

    Each adapter wraps a specific model/library and exposes a uniform
    fit / evaluate / predict / save_model interface. Data loading is the
    adapter's own responsibility — fit() takes no DataLoader arguments because
    models like Multi-GNN manage their own data pipeline internally.
    """

    model_name: str = "base_adapter"

    def __init__(self, config: dict) -> None:
        self.config = config
        self.model = None

    @abstractmethod
    def fit(self) -> None:
        """Train the model. Data loading is handled internally by the adapter."""
        ...

    @abstractmethod
    def evaluate(self) -> dict[str, Any]:
        """Evaluate on the test split.

        Returns:
            Metric dict with at least {"f1": float, "precision": float, "recall": float}.
        """
        ...

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Score a DataFrame and return predictions.

        Args:
            X: DataFrame containing the required feature columns.

        Returns:
            Tuple of (y_pred, y_prob) where y_pred is binary labels and
            y_prob is class-1 probabilities.
        """
        ...

    @abstractmethod
    def save_model(self, path: str) -> None:
        """Persist the trained model to path.

        May be a no-op when the underlying library manages checkpointing itself.
        """
        ...
