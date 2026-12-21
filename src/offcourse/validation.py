"""Scientific validation: multiple seeds and unseen mission families.

Two checks complement the default train/test split:

* **Multi-seed repetition** — regenerate the dataset and retrain from scratch with
  several independent seeds, then report mean and standard deviation for every
  headline metric.
* **Leave-one-family-out** — train on four mission families and test on the
  fifth family, which the model has never seen. This measures generalisation to
  an unknown trajectory geometry rather than to new missions of the same shapes.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .alt_source import (
    ALT_SHAPES,
    ALT_SOURCE_NAME,
    generate_alternate_dataset,
)
from .config import (
    ALL_LABELS,
    ANOMALY_KINDS,
    DEFAULT_ANOMALY_PER_CLASS,
    DEFAULT_NORMAL_PER_KIND,
    DEFAULT_SEED,
    MISSION_KINDS,
    NORMAL,
)
from .dataset import Dataset, generate_in_memory
from .models import evaluate_bundle, fit_bundle, train_and_evaluate

DEFAULT_VALIDATION_SEEDS: tuple[int, ...] = (
    DEFAULT_SEED,
    7,
    42,
    1234,
    2026,
)
DEFAULT_MULTISEED_COUNT = 5


def _mean_std(values: Sequence[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=float)
    values_list = [float(value) for value in array.tolist()]
    if array.size == 0:
        return {"mean": 0.0, "std": 0.0, "n": 0, "values": []}
    return {
        "mean": float(array.mean()),
        "std": float(array.std(ddof=0)),
        "n": int(array.size),
        "values": values_list,
    }


def flatten_metrics(results: dict[str, Any]) -> dict[str, Any]:
    """Turn one benchmark result into a flat dictionary of scalar metrics."""
    supervised = results["models"]["supervised"]
    binary = supervised["binary"]
    multi = supervised["multiclass"]
    flat: dict[str, Any] = {
        "supervised": {
            "accuracy": float(multi["accuracy"]),
            "macro_f1": float(multi["macro_f1"]),
            "anomaly_precision": float(binary["precision"]),
            "anomaly_recall": float(binary["recall"]),
            "anomaly_f1": float(binary["f1"]),
            "roc_auc": float(binary["roc_auc"]),
            "false_positive_rate": float(binary["false_positive_rate"]),
            "per_class_f1": {
                label: float(metrics["f1"])
                for label, metrics in multi["per_class"].items()
            },
        },
        "unsupervised": {},
    }
    for key, info in results["models"].get("unsupervised", {}).items():
        metrics = info["metrics"]
        flat["unsupervised"][key] = {
            "precision": float(metrics["precision"]),
            "recall": float(metrics["recall"]),
            "f1": float(metrics["f1"]),
            "roc_auc": float(metrics["roc_auc"]),
            "false_positive_rate": float(metrics["false_positive_rate"]),
            "per_class_recall": {
                label: float(value)
                for label, value in metrics.get("per_class_recall", {}).items()
            },
        }
    return flat


def summarize_flat_runs(runs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate repeated runs into mean/std for every scalar metric."""
    summary: dict[str, Any] = {"supervised": {}, "unsupervised": {}, "per_class_f1": {}}
    if not runs:
        return summary

    def collect(getter):
        values = []
        for run in runs:
            value = getter(run["metrics"])
            if value is not None:
                values.append(float(value))
        return _mean_std(values)

    for metric in (
        "accuracy",
        "macro_f1",
        "anomaly_precision",
        "anomaly_recall",
        "anomaly_f1",
        "roc_auc",
        "false_positive_rate",
    ):
        summary["supervised"][metric] = collect(
            lambda metrics, m=metric: metrics["supervised"][m]
        )
    for label in ALL_LABELS:
        summary["per_class_f1"][label] = collect(
            lambda metrics, lab=label: metrics["supervised"]["per_class_f1"].get(lab)
        )
    unsup_keys = sorted(
        {key for run in runs for key in run["metrics"]["unsupervised"].keys()}
    )
    for key in unsup_keys:
        summary["unsupervised"][key] = {}
        for metric in (
            "precision",
            "recall",
            "f1",
            "roc_auc",
            "false_positive_rate",
        ):
            summary["unsupervised"][key][metric] = collect(
                lambda metrics, k=key, m=metric: metrics["unsupervised"]
                .get(k, {})
                .get(m)
            )
        summary["unsupervised"][key]["per_class_recall"] = {}
        for label in ANOMALY_KINDS:
            summary["unsupervised"][key]["per_class_recall"][label] = collect(
                lambda metrics, k=key, lab=label: metrics["unsupervised"]
                .get(k, {})
                .get("per_class_recall", {})
                .get(lab)
            )
    return summary


def run_multiseed_validation(
    seeds: Sequence[int] = DEFAULT_VALIDATION_SEEDS,
    normal_per_kind: int = DEFAULT_NORMAL_PER_KIND,
    anomaly_per_class: int = DEFAULT_ANOMALY_PER_CLASS,
    include_autoencoder: bool = True,
    include_temporal: bool = True,
    temporal_epochs: int | None = None,
    progress=None,
) -> dict[str, Any]:
    """Train and evaluate the full benchmark independently for each seed."""
    seed_list = [int(seed) for seed in seeds]
    if not seed_list:
        raise ValueError("at least one seed is required")
    runs: list[dict[str, Any]] = []
    for index, seed in enumerate(seed_list, start=1):
        dataset = generate_in_memory(
            seed=seed,
            normal_per_kind=normal_per_kind,
            anomaly_per_class=anomaly_per_class,
        )
        window_dataset = dataset.window_dataset()
        kwargs: dict[str, Any] = {
            "include_autoencoder": include_autoencoder,
            "include_temporal": include_temporal,
            "compute_importance": False,
        }
        if temporal_epochs is not None:
            kwargs["temporal_epochs"] = temporal_epochs
        result = train_and_evaluate(window_dataset, seed=seed, **kwargs)
        metrics = flatten_metrics(result.results)
        runs.append(
            {
                "seed": seed,
                "dataset": dataset.summary(),
                "metrics": metrics,
            }
        )
        if progress is not None:
            progress(index, len(seed_list), seed, metrics)
    return {
        "seeds": seed_list,
        "config": {
            "normal_per_kind": normal_per_kind,
            "anomaly_per_class": anomaly_per_class,
            "include_autoencoder": include_autoencoder,
            "include_temporal": include_temporal,
        },
        "runs": runs,
        "summary": summarize_flat_runs(runs),
    }


def run_family_holdout_validation(
    dataset: Dataset,
    seed: int = DEFAULT_SEED,
    include_autoencoder: bool = True,
    include_temporal: bool = True,
    temporal_epochs: int | None = None,
) -> dict[str, Any]:
    """Leave one mission family out entirely (unseen trajectory geometry)."""
    window_dataset = dataset.window_dataset()
    families = list(MISSION_KINDS)
    records: list[dict[str, Any]] = []
    for family in families:
        train_mask = (window_dataset.mission_kind != family) & (
            window_dataset.split == "train"
        )
        test_mask = window_dataset.mission_kind == family
        train = window_dataset.where(train_mask)
        test = window_dataset.where(test_mask)
        if len(train) == 0 or len(test) == 0:
            records.append(
                {
                    "family": family,
                    "skipped": True,
                    "reason": "not enough windows for this family",
                }
            )
            continue
        kwargs: dict[str, Any] = {
            "include_autoencoder": include_autoencoder,
            "X_seq_train": train.X_seq,
            "include_temporal": include_temporal,
            "temporal_epochs": temporal_epochs or 30,
        }
        bundle = fit_bundle(train.X, train.y, seed=seed, **kwargs)
        metrics = evaluate_bundle(bundle, test, seed, compute_importance=False)
        flat = flatten_metrics({"models": metrics})
        records.append(
            {
                "family": family,
                "train_windows": int(len(train)),
                "test_windows": int(len(test)),
                "metrics": flat,
            }
        )
    completed = [record for record in records if not record.get("skipped")]
    summary = summarize_flat_runs(completed)
    return {
        "seed": int(seed),
        "families": families,
        "records": records,
        "summary": summary,
    }


def run_cross_source_validation(
    primary_dataset: Dataset,
    seed: int = DEFAULT_SEED,
    normal_per_shape: int = 4,
    anomaly_per_class: int = 4,
    include_autoencoder: bool = True,
    include_temporal: bool = True,
    temporal_epochs: int | None = None,
) -> dict[str, Any]:
    """Train on the primary simulator and test on the independent second source.

    The alternate source uses unseen trajectory geometries, a pure-pursuit
    controller with different dynamics and its own sensor/anomaly code. This is
    a domain-shift check, not a substitute for real PX4/Gazebo logs.
    """
    primary_windows = primary_dataset.window_dataset()
    train = primary_windows.subset("train")
    alternate = generate_alternate_dataset(
        seed=seed,
        normal_per_shape=normal_per_shape,
        anomaly_per_class=anomaly_per_class,
    )
    alternate_windows = alternate.window_dataset()
    kwargs: dict[str, Any] = {
        "include_autoencoder": include_autoencoder,
        "X_seq_train": train.X_seq,
        "include_temporal": include_temporal,
        "temporal_epochs": temporal_epochs or 30,
    }
    bundle = fit_bundle(train.X, train.y, seed=seed, **kwargs)
    metrics = evaluate_bundle(bundle, alternate_windows, seed, compute_importance=False)
    return {
        "training_source": "offcourse primary behavioural simulator",
        "test_source": ALT_SOURCE_NAME,
        "unseen_shapes": list(ALT_SHAPES),
        "seed": int(seed),
        "alternate": {
            "missions": len(alternate.missions),
            "windows": len(alternate_windows),
            "label_counts": alternate_windows.label_counts(),
            "metrics": flatten_metrics({"models": metrics}),
        },
    }


def run_validation(
    seeds: Sequence[int] = DEFAULT_VALIDATION_SEEDS,
    normal_per_kind: int = DEFAULT_NORMAL_PER_KIND,
    anomaly_per_class: int = DEFAULT_ANOMALY_PER_CLASS,
    include_autoencoder: bool = True,
    include_temporal: bool = True,
    temporal_epochs: int | None = None,
    multiseed: bool = True,
    family_holdout: bool = True,
    cross_source: bool = True,
    cross_source_normal_per_shape: int = 4,
    cross_source_anomaly_per_class: int = 4,
    progress=None,
) -> dict[str, Any]:
    """Run the complete scientific validation suite."""
    payload: dict[str, Any] = {
        "format": "offcourse-validation-v1",
        "config": {
            "seeds": [int(seed) for seed in seeds],
            "normal_per_kind": normal_per_kind,
            "anomaly_per_class": anomaly_per_class,
            "include_autoencoder": include_autoencoder,
            "include_temporal": include_temporal,
        },
    }
    if multiseed:
        payload["multiseed"] = run_multiseed_validation(
            seeds=seeds,
            normal_per_kind=normal_per_kind,
            anomaly_per_class=anomaly_per_class,
            include_autoencoder=include_autoencoder,
            include_temporal=include_temporal,
            temporal_epochs=temporal_epochs,
            progress=progress,
        )
    primary_dataset: Dataset | None = None
    primary_seed = int(seeds[0]) if seeds else DEFAULT_SEED
    if family_holdout or cross_source:
        primary_dataset = generate_in_memory(
            seed=primary_seed,
            normal_per_kind=normal_per_kind,
            anomaly_per_class=anomaly_per_class,
        )
    if family_holdout and primary_dataset is not None:
        payload["family_holdout"] = run_family_holdout_validation(
            primary_dataset,
            seed=primary_seed,
            include_autoencoder=include_autoencoder,
            include_temporal=include_temporal,
            temporal_epochs=temporal_epochs,
        )
    if cross_source and primary_dataset is not None:
        payload["cross_source"] = run_cross_source_validation(
            primary_dataset,
            seed=primary_seed,
            normal_per_shape=cross_source_normal_per_shape,
            anomaly_per_class=cross_source_anomaly_per_class,
            include_autoencoder=include_autoencoder,
            include_temporal=include_temporal,
            temporal_epochs=temporal_epochs,
        )
    return payload


def format_validation_summary(payload: dict[str, Any]) -> str:
    lines: list[str] = []
    if "multiseed" in payload:
        multi = payload["multiseed"]
        summary = multi["summary"]
        lines.append(
            f"multi-seed ({len(multi['seeds'])} seeds: {', '.join(str(s) for s in multi['seeds'])})"
        )
        lines.append("  supervised")
        for metric in (
            "accuracy",
            "macro_f1",
            "anomaly_precision",
            "anomaly_recall",
            "anomaly_f1",
            "roc_auc",
            "false_positive_rate",
        ):
            entry = summary["supervised"][metric]
            lines.append(
                f"    {metric:<21s} {entry['mean']:.3f} +/- {entry['std']:.3f}"
            )
        lines.append("  unsupervised")
        for key, metrics in summary["unsupervised"].items():
            lines.append(
                f"    {key:<21s} AUC {metrics['roc_auc']['mean']:.3f} +/- {metrics['roc_auc']['std']:.3f} | "
                f"recall {metrics['recall']['mean']:.3f} +/- {metrics['recall']['std']:.3f} | "
                f"F1 {metrics['f1']['mean']:.3f} +/- {metrics['f1']['std']:.3f}"
            )
    if "family_holdout" in payload:
        holdout = payload["family_holdout"]
        lines.append("leave-one-family-out (unseen trajectory geometry)")
        for record in holdout["records"]:
            if record.get("skipped"):
                lines.append(f"  {record['family']:<10s} skipped ({record.get('reason', '')})")
                continue
            metrics = record["metrics"]["supervised"]
            unsup = record["metrics"]["unsupervised"]
            unsup_part = " | ".join(
                f"{key} AUC {values['roc_auc']:.3f}" for key, values in unsup.items()
            )
            lines.append(
                f"  {record['family']:<10s} windows {record['train_windows']}->{record['test_windows']} | "
                f"macro-F1 {metrics['macro_f1']:.3f} | anomaly F1 {metrics['anomaly_f1']:.3f}"
                + (f" | {unsup_part}" if unsup_part else "")
            )
        summary = holdout["summary"]["supervised"]
        lines.append(
            "  mean            macro-F1 "
            f"{summary['macro_f1']['mean']:.3f} +/- {summary['macro_f1']['std']:.3f} | "
            f"anomaly F1 {summary['anomaly_f1']['mean']:.3f} +/- {summary['anomaly_f1']['std']:.3f}"
        )
    if "cross_source" in payload:
        cross = payload["cross_source"]
        alt = cross["alternate"]
        metrics = alt["metrics"]
        sup = metrics["supervised"]
        lines.append(
            f"cross-source (train primary simulator -> test {cross['test_source']}, "
            f"{alt['missions']} missions / {alt['windows']} windows)"
        )
        lines.append(
            f"  supervised      acc {sup['accuracy']:.3f} | macro-F1 {sup['macro_f1']:.3f} | "
            f"anomaly F1 {sup['anomaly_f1']:.3f} | recall {sup['anomaly_recall']:.3f} | "
            f"AUC {sup['roc_auc']:.3f} | FPR {sup['false_positive_rate']:.3f}"
        )
        per_class = " | ".join(
            f"{label} {sup['per_class_f1'].get(label, 0.0):.2f}" for label in ANOMALY_KINDS
        )
        lines.append(f"  per-class F1    {per_class}")
        for key, values in metrics["unsupervised"].items():
            lines.append(
                f"  {key:<15s} AUC {values['roc_auc']:.3f} | F1 {values['f1']:.3f} | "
                f"recall {values['recall']:.3f} | FPR {values['false_positive_rate']:.3f}"
            )
    return "\n".join(lines)
