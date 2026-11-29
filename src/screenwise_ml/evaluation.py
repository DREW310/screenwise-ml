"""Metrics for a screening queue with limited review capacity."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)

from screenwise_ml.constants import SUBGROUP_LABELS


def select_at_capacity(scores: np.ndarray, capacity: float) -> np.ndarray:
    """Select exactly the highest-scoring share of a batch.

    For example, a 20% capacity selects the highest-scoring 20% of rows. A stable
    sort keeps the original row order when two scores are equal.
    """
    if not 0 < capacity <= 1:
        raise ValueError("Capacity must be in the interval (0, 1].")
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or len(scores) == 0:
        raise ValueError("Scores must be a non-empty one-dimensional array.")
    if not np.isfinite(scores).all():
        raise ValueError("Scores must be finite.")

    selected_count = max(1, math.ceil(len(scores) * capacity))
    selected_indices = np.argsort(-scores, kind="stable")[:selected_count]
    selected = np.zeros(len(scores), dtype=bool)
    selected[selected_indices] = True
    return selected


def classification_metrics(
    y_true: np.ndarray | pd.Series,
    scores: np.ndarray,
    *,
    capacity: float,
    selected: np.ndarray | None = None,
) -> dict[str, float]:
    """Calculate ranking and capacity-aware decision metrics."""
    y = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    chosen = select_at_capacity(scores, capacity) if selected is None else np.asarray(selected)
    predicted = chosen.astype(int)

    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    prevalence = float(y.mean())
    precision = float(precision_score(y, predicted, zero_division=0))
    metrics = {
        "prevalence": prevalence,
        "selection_rate": float(chosen.mean()),
        "recall_at_capacity": float(recall_score(y, predicted, zero_division=0)),
        "precision_at_capacity": precision,
        "lift_at_capacity": precision / prevalence if prevalence > 0 else float("nan"),
        "average_precision": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
    }
    return metrics


def capacity_curve(
    y_true: np.ndarray | pd.Series,
    scores: np.ndarray,
    capacities: np.ndarray | None = None,
) -> pd.DataFrame:
    """Show the recall/precision trade-off as review capacity changes."""
    if capacities is None:
        capacities = np.arange(0.05, 0.51, 0.05)
    rows = []
    for capacity in capacities:
        metrics = classification_metrics(y_true, scores, capacity=float(capacity))
        rows.append(
            {
                "capacity": float(capacity),
                "recall": metrics["recall_at_capacity"],
                "precision": metrics["precision_at_capacity"],
                "lift": metrics["lift_at_capacity"],
            }
        )
    return pd.DataFrame(rows)


def _age_band(age_code: pd.Series) -> pd.Series:
    """Convert BRFSS five-year age codes into readable groups."""
    return pd.cut(
        age_code,
        bins=[0, 3, 7, 10, 13],
        labels=["18-34", "35-54", "55-69", "70+"],
    )


def subgroup_metrics(
    frame: pd.DataFrame,
    y_true: np.ndarray | pd.Series,
    scores: np.ndarray,
    *,
    capacity: float,
) -> pd.DataFrame:
    """Report one queue decision across sex, education, income, and age subgroups."""
    y = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    selected = select_at_capacity(scores, capacity)
    group_frame = frame.reset_index(drop=True).copy()
    group_frame["AgeBand"] = _age_band(group_frame["Age"])

    rows: list[dict[str, object]] = []
    for attribute in ["Sex", "Education", "Income", "AgeBand"]:
        labels = SUBGROUP_LABELS.get(attribute, {})
        for raw_group in group_frame[attribute].dropna().unique():
            mask = group_frame[attribute].to_numpy() == raw_group
            group_y = y[mask]
            group_selected = selected[mask]
            predicted = group_selected.astype(int)
            tn, fp, fn, tp = confusion_matrix(group_y, predicted, labels=[0, 1]).ravel()
            positive_count = int(group_y.sum())
            selected_count = int(group_selected.sum())
            rows.append(
                {
                    "attribute": attribute,
                    "group": labels.get(raw_group, str(raw_group)),
                    "rows": int(mask.sum()),
                    "positive_rows": positive_count,
                    "prevalence": float(group_y.mean()),
                    "selection_rate": float(group_selected.mean()),
                    "recall": float(tp / positive_count) if positive_count else float("nan"),
                    "precision": float(tp / selected_count) if selected_count else float("nan"),
                    "false_positive_rate": float(fp / (fp + tn)) if fp + tn else float("nan"),
                    "false_negatives": int(fn),
                    "small_group_warning": bool(mask.sum() < 200 or positive_count < 50),
                }
            )
    return pd.DataFrame(rows).sort_values(["attribute", "group"]).reset_index(drop=True)


def bootstrap_confidence_intervals(
    y_true: np.ndarray | pd.Series,
    scores: np.ndarray,
    *,
    capacity: float,
    samples: int,
    confidence_level: float,
    random_seed: int,
) -> dict[str, dict[str, float]]:
    """Estimate uncertainty for the four headline metrics by bootstrap sampling."""
    y = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    rng = np.random.default_rng(random_seed)
    tracked = ["recall_at_capacity", "precision_at_capacity", "average_precision", "roc_auc"]
    draws = {metric: [] for metric in tracked}

    for _ in range(samples):
        indices = rng.integers(0, len(y), size=len(y))
        sampled_y = y[indices]
        if len(np.unique(sampled_y)) < 2:
            continue
        metrics = classification_metrics(sampled_y, scores[indices], capacity=capacity)
        for metric in tracked:
            draws[metric].append(metrics[metric])

    alpha = (1 - confidence_level) / 2
    point_estimates = classification_metrics(y, scores, capacity=capacity)
    return {
        metric: {
            "estimate": float(point_estimates[metric]),
            "lower": float(np.quantile(values, alpha)),
            "upper": float(np.quantile(values, 1 - alpha)),
        }
        for metric, values in draws.items()
    }
