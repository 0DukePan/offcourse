"""Models, training and model bundles.

Three detectors are compared on the same windowed features:

* **Isolation Forest** — unsupervised, trained only on normal training windows.
* **MLP autoencoder** — unsupervised, learns to reconstruct normal windows; the
  reconstruction error is the anomaly score.
* **HistGradientBoostingClassifier** — supervised, trained on all labelled
  training windows and evaluated for anomaly detection and class attribution.

The supervised model is the one shipped in ``offcourse detect``; the
unsupervised baselines answer the important question of how much a novel fault
could be caught without labels for it.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from .config import ALL_LABELS, NORMAL, WINDOW_STRIDE, WINDOW_TICKS
from .dataset import WindowDataset
from .evaluate import binary_metrics, multiclass_metrics, unsupervised_metrics
from .features import FEATURE_NAMES, WindowInfo, extract_windows
from .lstm import NumpyLSTMAutoencoder
from .sequences import (
    SEQUENCE_CHANNELS,
    SEQUENCE_LENGTH,
    extract_sequences,
    validate_sequence_shape,
)

MODEL_FORMAT = "offcourse-model-v2"
IFOREST_QUANTILE = 0.99
AUTOENCODER_QUANTILE = 0.99
TEMPORAL_QUANTILE = 0.99
TEMPORAL_EPOCHS = 30


@dataclass
class ModelBundle:
    format: str
    feature_names: tuple[str, ...]
    window_ticks: int
    window_stride: int
    classes: list[str]
    scaler: StandardScaler
    classifier: HistGradientBoostingClassifier
    iforest: IsolationForest
    iforest_threshold: float
    autoencoder: MLPRegressor | None = None
    autoencoder_threshold: float | None = None
    temporal: NumpyLSTMAutoencoder | None = None
    temporal_threshold: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrainingResult:
    bundle: ModelBundle
    results: dict[str, Any]


def _normal_feature_stats(normal_features: np.ndarray) -> dict[str, dict[str, float | int]]:
    """Per-feature descriptive statistics computed from normal training rows only.

    These baselines are used to explain per-window deviations in the web platform.
    They are intentionally computed only from ``normal_features`` so anomaly rows
    cannot influence baseline ranges.
    """
    stats: dict[str, dict[str, float | int]] = {}
    for index, name in enumerate(FEATURE_NAMES):
        column = np.asarray(normal_features[:, index], dtype=float)
        quantiles = np.quantile(column, [0.01, 0.05, 0.5, 0.95, 0.99])
        stats[name] = {
            "mean": round(float(np.mean(column)), 6),
            "std": round(float(np.std(column)), 6),
            "min": round(float(np.min(column)), 6),
            "p01": round(float(quantiles[0]), 6),
            "p05": round(float(quantiles[1]), 6),
            "p50": round(float(quantiles[2]), 6),
            "p95": round(float(quantiles[3]), 6),
            "p99": round(float(quantiles[4]), 6),
            "max": round(float(np.max(column)), 6),
            "count": int(len(column)),
        }
    return stats


def _class_weights(y: np.ndarray) -> np.ndarray:
    labels, counts = np.unique(y, return_counts=True)
    total = len(y)
    weights = {
        label: total / (len(labels) * count) for label, count in zip(labels, counts)
    }
    return np.asarray([weights[value] for value in y], dtype=float)


def _autoencoder(seed: int) -> MLPRegressor:
    return MLPRegressor(
        hidden_layer_sizes=(24, 12, 24),
        activation="relu",
        solver="adam",
        alpha=1e-3,
        learning_rate_init=6e-3,
        max_iter=220,
        early_stopping=True,
        n_iter_no_change=12,
        validation_fraction=0.15,
        random_state=seed,
    )


def fit_bundle(
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int,
    include_autoencoder: bool = True,
    X_seq_train: np.ndarray | None = None,
    include_temporal: bool = True,
    temporal_epochs: int = TEMPORAL_EPOCHS,
) -> ModelBundle:
    if X_train.ndim != 2 or X_train.shape[0] == 0:
        raise ValueError("training features are empty")
    if X_train.shape[1] != len(FEATURE_NAMES):
        raise ValueError(
            f"expected {len(FEATURE_NAMES)} features, got {X_train.shape[1]}"
        )
    y_train = np.asarray(y_train, dtype=object)
    normal_mask = y_train == NORMAL
    if not np.any(normal_mask):
        raise ValueError("the training split has no normal windows")

    # Unsupervised detectors only ever see normal training windows. The scaler
    # must follow the same rule: fitting it on the mixed split would let
    # anomaly statistics leak into the normal-only comparison.
    normal_features = X_train[normal_mask]
    scaler = StandardScaler().fit(normal_features)
    X_train_scaled = scaler.transform(X_train)
    X_normal_scaled = scaler.transform(normal_features)

    # --- unsupervised 1: Isolation Forest on normal windows only -----------
    iforest = IsolationForest(
        n_estimators=300,
        contamination="auto",
        random_state=seed,
        n_jobs=1,
    )
    iforest.fit(X_normal_scaled)
    normal_if_scores = -iforest.score_samples(X_normal_scaled)
    iforest_threshold = float(np.quantile(normal_if_scores, IFOREST_QUANTILE))

    # --- unsupervised 2: autoencoder on normal windows only -----------------
    autoencoder = None
    autoencoder_threshold = None
    if include_autoencoder:
        autoencoder = _autoencoder(seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            autoencoder.fit(X_normal_scaled, X_normal_scaled)
        train_recon = autoencoder.predict(X_normal_scaled)
        normal_ae = np.mean((X_normal_scaled - train_recon) ** 2, axis=1)
        autoencoder_threshold = float(np.quantile(normal_ae, AUTOENCODER_QUANTILE))

    # --- unsupervised 3: LSTM autoencoder on normal windows only ------------
    temporal = None
    temporal_threshold = None
    if include_temporal and X_seq_train is not None:
        X_seq_train = np.asarray(X_seq_train, dtype=float)
        validate_sequence_shape(X_seq_train, SEQUENCE_LENGTH)
        if X_seq_train.shape[0] != len(y_train):
            raise ValueError("sequence training tensor and labels disagree in length")
        normal_sequences = X_seq_train[normal_mask]
        temporal = NumpyLSTMAutoencoder(
            input_channels=len(SEQUENCE_CHANNELS),
            sequence_length=SEQUENCE_LENGTH,
            hidden=16,
            seed=seed,
        )
        temporal.fit(
            normal_sequences,
            epochs=temporal_epochs,
            batch_size=64,
            learning_rate=0.01,
            seed=seed,
        )
        normal_temporal = temporal.reconstruction_error(normal_sequences)
        temporal_threshold = float(np.quantile(normal_temporal, TEMPORAL_QUANTILE))

    # --- supervised: gradient-boosted trees ----------------------------------
    classifier = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.06,
        max_leaf_nodes=31,
        l2_regularization=0.5,
        min_samples_leaf=8,
        early_stopping=False,
        random_state=seed,
    )
    classifier.fit(X_train, y_train, sample_weight=_class_weights(y_train))

    classes = [str(value) for value in classifier.classes_]
    return ModelBundle(
        format=MODEL_FORMAT,
        feature_names=FEATURE_NAMES,
        window_ticks=WINDOW_TICKS,
        window_stride=WINDOW_STRIDE,
        classes=classes,
        scaler=scaler,
        classifier=classifier,
        iforest=iforest,
        iforest_threshold=iforest_threshold,
        autoencoder=autoencoder,
        autoencoder_threshold=autoencoder_threshold,
        temporal=temporal,
        temporal_threshold=temporal_threshold,
        metadata={
            "seed": int(seed),
            "train_windows": int(X_train.shape[0]),
            "normal_train_windows": int(len(normal_features)),
            "scaler_scope": "normal_train_only",
            "normal_feature_stats": _normal_feature_stats(normal_features),
        },
    )


def predict_windows(
    bundle: ModelBundle,
    X: np.ndarray,
    X_seq: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    if X.ndim != 2 or X.shape[1] != len(bundle.feature_names):
        raise ValueError(
            f"feature matrix has {X.shape[1] if X.ndim == 2 else '?'} columns; "
            f"the model expects {len(bundle.feature_names)}"
        )
    X = np.asarray(X, dtype=float)
    X_scaled = bundle.scaler.transform(X)
    proba = bundle.classifier.predict_proba(X)
    class_index = {label: index for index, label in enumerate(bundle.classes)}
    predicted_idx = np.argmax(proba, axis=1)
    predicted = np.asarray([bundle.classes[int(i)] for i in predicted_idx], dtype=object)
    normal_idx = class_index.get(NORMAL)
    if normal_idx is None:
        anomaly_prob = np.ones(len(X), dtype=float)
    else:
        anomaly_prob = 1.0 - proba[:, normal_idx]
    if_score = -bundle.iforest.score_samples(X_scaled)
    result = {
        "predicted": predicted,
        "proba": proba,
        "confidence": np.max(proba, axis=1),
        "anomaly_prob": anomaly_prob,
        "iforest_score": if_score,
        "iforest_anomaly": if_score >= bundle.iforest_threshold,
    }
    if bundle.autoencoder is not None and bundle.autoencoder_threshold is not None:
        recon = bundle.autoencoder.predict(X_scaled)
        ae_score = np.mean((X_scaled - recon) ** 2, axis=1)
        result["autoencoder_score"] = ae_score
        result["autoencoder_anomaly"] = ae_score >= bundle.autoencoder_threshold
    if bundle.temporal is not None:
        if X_seq is None:
            raise ValueError(
                "this model bundle includes a temporal branch; pass sequence windows as X_seq"
            )
        X_seq = np.asarray(X_seq, dtype=float)
        validate_sequence_shape(X_seq, bundle.temporal.sequence_length)
        if X_seq.shape[0] != len(X):
            raise ValueError("sequence windows and feature windows disagree in length")
        temporal_score = bundle.temporal.reconstruction_error(X_seq)
        result["temporal_score"] = temporal_score
        if bundle.temporal_threshold is not None:
            result["temporal_anomaly"] = temporal_score >= bundle.temporal_threshold
    return result


def evaluate_bundle(
    bundle: ModelBundle,
    test: WindowDataset,
    seed: int,
    compute_importance: bool = True,
) -> dict[str, Any]:
    X_test = test.X
    y_test = np.asarray(test.y, dtype=object)
    labels = list(ALL_LABELS)
    pred = predict_windows(bundle, X_test, test.X_seq)
    y_pred = pred["predicted"]
    binary_true = y_test != NORMAL
    binary_pred = y_pred != NORMAL

    supervised_binary = binary_metrics(binary_true, binary_pred, pred["anomaly_prob"])
    supervised_multi = multiclass_metrics(y_test, y_pred, labels)

    # Permutation importance is measured on the held-out missions with the
    # supervised model's macro-F1. Validation loops can skip it for speed.
    feature_importance: list[dict[str, Any]] = []
    if compute_importance:
        importance = permutation_importance(
            bundle.classifier,
            X_test,
            y_test,
            scoring="f1_macro",
            n_repeats=3,
            random_state=seed,
            n_jobs=1,
            max_samples=0.4,
        )
        order = np.argsort(importance.importances_mean)[::-1]
        feature_importance = [
            {
                "feature": FEATURE_NAMES[index],
                "mean": float(importance.importances_mean[index]),
                "std": float(importance.importances_std[index]),
            }
            for index in order[:20]
        ]

    unsupervised: dict[str, Any] = {
        "isolation_forest": {
            "name": "Isolation Forest (normal-only training)",
            "metrics": unsupervised_metrics(
                y_test, pred["iforest_score"], bundle.iforest_threshold, labels
            ),
        }
    }
    if "autoencoder_score" in pred and bundle.autoencoder_threshold is not None:
        unsupervised["autoencoder"] = {
            "name": "MLP autoencoder reconstruction error (normal-only training)",
            "metrics": unsupervised_metrics(
                y_test, pred["autoencoder_score"], bundle.autoencoder_threshold, labels
            ),
        }
    if "temporal_score" in pred and bundle.temporal_threshold is not None:
        unsupervised["temporal"] = {
            "name": "LSTM autoencoder reconstruction error (normal-only training)",
            "metrics": unsupervised_metrics(
                y_test, pred["temporal_score"], bundle.temporal_threshold, labels
            ),
        }

    return {
        "supervised": {
            "name": "HistGradientBoostingClassifier",
            "binary": supervised_binary,
            "multiclass": supervised_multi,
            "feature_importance": feature_importance,
        },
        "unsupervised": unsupervised,
        "labels": labels,
        "test_n": int(len(y_test)),
    }


def train_and_evaluate(
    window_dataset: WindowDataset,
    seed: int,
    include_autoencoder: bool = True,
    include_temporal: bool = True,
    temporal_epochs: int = TEMPORAL_EPOCHS,
    compute_importance: bool = True,
) -> TrainingResult:
    train = window_dataset.subset("train")
    test = window_dataset.subset("test")
    if len(train) == 0 or len(test) == 0:
        raise ValueError(
            "both train and test splits need at least one window; "
            "generate a larger dataset (normal_per_kind>=2, anomaly_per_class>=2)"
        )

    bundle = fit_bundle(
        train.X,
        train.y,
        seed=seed,
        include_autoencoder=include_autoencoder,
        X_seq_train=train.X_seq,
        include_temporal=include_temporal,
        temporal_epochs=temporal_epochs,
    )
    metrics = evaluate_bundle(bundle, test, seed, compute_importance=compute_importance)

    results: dict[str, Any] = {
        "format": "offcourse-results-v1",
        "seed": int(seed),
        "feature_count": len(FEATURE_NAMES),
        "feature_names": list(FEATURE_NAMES),
        "window": {"ticks": bundle.window_ticks, "stride": bundle.window_stride},
        "data": {
            "train_windows": int(len(train)),
            "test_windows": int(len(test)),
            "train_labels": train.label_counts(),
            "test_labels": test.label_counts(),
            "test_missions": int(len(set(test.mission_id.tolist()))),
        },
        "models": metrics,
    }
    bundle.metadata["results_summary"] = {
        "supervised_macro_f1": metrics["supervised"]["multiclass"]["macro_f1"],
        "supervised_binary_f1": metrics["supervised"]["binary"]["f1"],
    }
    return TrainingResult(bundle=bundle, results=results)


def score_recording(
    bundle: ModelBundle, columns: dict[str, np.ndarray]
) -> tuple[list[WindowInfo], dict[str, np.ndarray]]:
    """Extract windows and score one telemetry recording with a saved bundle."""
    X, windows = extract_windows(
        columns, bundle.window_ticks, bundle.window_stride
    )
    X_seq = None
    if bundle.temporal is not None:
        X_seq = extract_sequences(columns, windows, bundle.temporal.sequence_length)
    return windows, predict_windows(bundle, X, X_seq)


def save_bundle(path: str | Path, bundle: ModelBundle) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)


def load_bundle(path: str | Path) -> ModelBundle:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"model bundle not found: {path}")
    bundle = joblib.load(path)
    if not isinstance(bundle, ModelBundle):
        raise ValueError(f"{path} is not an offcourse model bundle")
    if bundle.format != MODEL_FORMAT:
        raise ValueError(f"unsupported model format {bundle.format!r}")
    if tuple(bundle.feature_names) != FEATURE_NAMES:
        raise ValueError(
            "model bundle was trained with a different feature set; retrain it with this version"
        )
    return bundle
