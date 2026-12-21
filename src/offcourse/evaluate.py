"""Metrics for window-level anomaly detection and classification."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

from .config import ANOMALY_KINDS, NORMAL


def _safe_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=bool)
    if y_true.size == 0 or y_true.all() or not y_true.any():
        return 0.0
    try:
        return float(roc_auc_score(y_true, scores))
    except ValueError:
        return 0.0


def _safe_ap(y_true: np.ndarray, scores: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=bool)
    if y_true.size == 0 or y_true.all() or not y_true.any():
        return 0.0
    try:
        return float(average_precision_score(y_true, scores))
    except ValueError:
        return 0.0


def binary_metrics(
    y_true: Sequence[bool] | np.ndarray,
    y_pred: Sequence[bool] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
) -> dict[str, object]:
    y_true_a = np.asarray(y_true, dtype=bool)
    y_pred_a = np.asarray(y_pred, dtype=bool)
    scores_a = np.asarray(scores, dtype=float)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true_a, y_pred_a, labels=[True], zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(
        y_true_a.astype(int), y_pred_a.astype(int), labels=[0, 1]
    ).ravel()
    return {
        "n": int(y_true_a.size),
        "positive": int(y_true_a.sum()),
        "accuracy": float(accuracy_score(y_true_a, y_pred_a)) if y_true_a.size else 0.0,
        "precision": float(precision[0]) if len(precision) else 0.0,
        "recall": float(recall[0]) if len(recall) else 0.0,
        "f1": float(f1[0]) if len(f1) else 0.0,
        "roc_auc": _safe_auc(y_true_a, scores_a),
        "average_precision": _safe_ap(y_true_a, scores_a),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "false_negative_rate": float(fn / (fn + tp)) if (fn + tp) else 0.0,
    }


def multiclass_metrics(
    y_true: Sequence[str] | np.ndarray,
    y_pred: Sequence[str] | np.ndarray,
    labels: Sequence[str],
) -> dict[str, object]:
    y_true_a = np.asarray(y_true, dtype=object)
    y_pred_a = np.asarray(y_pred, dtype=object)
    label_list = list(labels)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true_a, y_pred_a, labels=label_list, zero_division=0
    )
    per_class = {}
    for index, label in enumerate(label_list):
        per_class[label] = {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
    matrix = confusion_matrix(y_true_a, y_pred_a, labels=label_list)
    present_labels = [
        label
        for label in label_list
        if label in set(y_true_a.tolist()) or label in set(y_pred_a.tolist())
    ]
    active_labels = present_labels or label_list
    return {
        "n": int(y_true_a.size),
        "accuracy": float(accuracy_score(y_true_a, y_pred_a)) if y_true_a.size else 0.0,
        "macro_f1": float(
            f1_score(y_true_a, y_pred_a, labels=active_labels, average="macro", zero_division=0)
        )
        if y_true_a.size
        else 0.0,
        "weighted_f1": float(
            f1_score(y_true_a, y_pred_a, labels=active_labels, average="weighted", zero_division=0)
        )
        if y_true_a.size
        else 0.0,
        "per_class": per_class,
        "confusion_matrix": {
            "labels": label_list,
            "matrix": [[int(value) for value in row] for row in matrix.tolist()],
        },
    }


def unsupervised_metrics(
    y_true: Sequence[str] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    threshold: float,
    labels: Sequence[str] = (NORMAL, *ANOMALY_KINDS),
) -> dict[str, object]:
    y_true_a = np.asarray(y_true, dtype=object)
    scores_a = np.asarray(scores, dtype=float)
    binary_true = y_true_a != NORMAL
    binary_pred = scores_a >= float(threshold)
    base = binary_metrics(binary_true, binary_pred, scores_a)
    per_class_recall: dict[str, float] = {}
    per_class_support: dict[str, int] = {}
    for label in labels:
        if label == NORMAL:
            continue
        mask = y_true_a == label
        per_class_support[label] = int(mask.sum())
        per_class_recall[label] = float(np.mean(binary_pred[mask])) if mask.any() else 0.0
    return {
        **base,
        "threshold": float(threshold),
        "normal_false_positive_rate": float(np.mean(binary_pred[y_true_a == NORMAL]))
        if np.any(y_true_a == NORMAL)
        else 0.0,
        "per_class_recall": per_class_recall,
        "per_class_support": per_class_support,
    }


def format_metrics_line(metrics: dict[str, object]) -> str:
    """Compact one-line summary used by the CLI."""
    return (
        f"acc={metrics.get('accuracy', 0.0):.3f} "
        f"precision={metrics.get('precision', 0.0):.3f} "
        f"recall={metrics.get('recall', 0.0):.3f} "
        f"f1={metrics.get('f1', 0.0):.3f} "
        f"auc={metrics.get('roc_auc', 0.0):.3f}"
    )
