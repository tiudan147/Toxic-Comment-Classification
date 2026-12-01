"""Group-level bias and error analysis for binary toxicity predictions.

This module deliberately does not infer protected attributes from text. Group labels
must be supplied by a dataset owner, and metrics are descriptive diagnostics rather
than proof that a model is fair or unfair.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_score


def _as_binary_array(values: Iterable[Any], name: str) -> np.ndarray:
    array = np.asarray(list(values))
    if array.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional sequence")
    if not set(np.unique(array)).issubset({0, 1, False, True}):
        raise ValueError(f"{name} must contain only binary labels 0 and 1")
    return array.astype(int)


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    count = int(len(y_true))
    return {
        "count": count,
        "toxic_support": int(tp + fn),
        "predicted_toxic_rate": float(np.mean(y_pred == 1)) if count else None,
        "toxic_precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)) if count else None,
        "toxic_recall_tpr": float(tp / (tp + fn)) if (tp + fn) else None,
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else None,
        "toxic_f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)) if count else None,
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }


def audit_groups(
    y_true: Iterable[Any],
    y_pred: Iterable[Any],
    groups: Iterable[Any],
    min_group_size: int = 30,
) -> dict[str, Any]:
    """Return overall and per-group error metrics plus descriptive gap statistics.

    ``groups`` should be an explicitly provided, ethically appropriate attribute
    (for example a voluntarily annotated language or dialect category). Missing
    values are retained as a visible ``(missing)`` group. Group comparisons are
    only included in gap calculations when the group has ``min_group_size`` rows.
    """
    truth = _as_binary_array(y_true, "y_true")
    pred = _as_binary_array(y_pred, "y_pred")
    group_values = np.asarray(list(groups), dtype=object)
    if len(truth) != len(pred) or len(truth) != len(group_values):
        raise ValueError("y_true, y_pred, and groups must have the same length")
    if len(truth) == 0:
        raise ValueError("at least one row is required")
    if min_group_size < 1:
        raise ValueError("min_group_size must be at least 1")

    normalized_groups = np.array(
        ["(missing)" if value is None or (isinstance(value, float) and np.isnan(value)) else str(value)
         for value in group_values],
        dtype=object,
    )
    per_group = []
    for value in sorted(set(normalized_groups.tolist())):
        mask = normalized_groups == value
        row = {"group": value, **_metrics(truth[mask], pred[mask])}
        row["meets_min_group_size"] = row["count"] >= min_group_size
        per_group.append(row)

    eligible = [row for row in per_group if row["meets_min_group_size"]]
    gaps: dict[str, float | None] = {}
    for metric in ("toxic_recall_tpr", "false_positive_rate", "predicted_toxic_rate", "toxic_precision"):
        values = [row[metric] for row in eligible if row[metric] is not None]
        gaps[f"{metric}_gap"] = float(max(values) - min(values)) if len(values) >= 2 else None

    return {
        "overall": _metrics(truth, pred),
        "min_group_size": min_group_size,
        "groups": per_group,
        "eligible_group_count": len(eligible),
        "descriptive_gaps": gaps,
        "caveat": (
            "Group metrics are descriptive and sensitive to sample size, annotation, and base rates. "
            "They do not establish fairness, causality, or equivalent treatment. Review examples and "
            "context with domain experts before taking moderation action."
        ),
    }
