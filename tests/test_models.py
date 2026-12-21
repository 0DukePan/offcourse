from __future__ import annotations

import numpy as np
import pytest

from offcourse.config import ALL_LABELS, NORMAL
from offcourse.evaluate import (
    binary_metrics,
    multiclass_metrics,
    unsupervised_metrics,
)
from offcourse.models import (
    fit_bundle,
    load_bundle,
    predict_windows,
    save_bundle,
    score_recording,
)


def test_binary_metrics_known_values() -> None:
    y_true = np.array([False, False, True, True])
    y_pred = np.array([False, True, True, False])
    scores = np.array([0.1, 0.6, 0.8, 0.4])
    metrics = binary_metrics(y_true, y_pred, scores)
    assert metrics["true_positives"] == 1
    assert metrics["false_positives"] == 1
    assert metrics["false_negatives"] == 1
    assert metrics["true_negatives"] == 1
    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["f1"] == pytest.approx(0.5)
    assert metrics["false_positive_rate"] == pytest.approx(0.5)
    assert 0.0 < metrics["roc_auc"] < 1.0


def test_multiclass_metrics_perfect_and_confusion() -> None:
    labels = list(ALL_LABELS)
    y_true = np.array(["normal", "normal", "wind_gust", "gps_jamming"], dtype=object)
    metrics = multiclass_metrics(y_true, y_true, labels)
    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["macro_f1"] == pytest.approx(1.0)
    assert metrics["per_class"]["wind_gust"]["recall"] == pytest.approx(1.0)
    assert metrics["per_class"]["gps_spoofing"]["support"] == 0

    y_pred = np.array(["normal", "wind_gust", "wind_gust", "gps_jamming"], dtype=object)
    mixed = multiclass_metrics(y_true, y_pred, labels)
    matrix = mixed["confusion_matrix"]["matrix"]
    assert matrix[labels.index("normal")][labels.index("wind_gust")] == 1
    assert mixed["per_class"]["normal"]["recall"] == pytest.approx(0.5)


def test_unsupervised_metrics_threshold_and_per_class_recall() -> None:
    y_true = np.array(
        ["normal", "normal", "wind_gust", "wind_gust", "gps_jamming"], dtype=object
    )
    scores = np.array([0.1, 0.2, 0.8, 0.4, 0.9])
    metrics = unsupervised_metrics(y_true, scores, threshold=0.5)
    assert metrics["true_positives"] == 2
    assert metrics["false_positives"] == 0
    assert metrics["false_negatives"] == 1
    assert metrics["per_class_recall"]["wind_gust"] == pytest.approx(0.5)
    assert metrics["per_class_recall"]["gps_jamming"] == pytest.approx(1.0)
    assert metrics["normal_false_positive_rate"] == pytest.approx(0.0)


def test_training_results_are_structured_and_learned(trained, tiny_dataset) -> None:
    results = trained.results
    assert results["format"] == "offcourse-results-v1"
    assert results["feature_count"] == len(trained.bundle.feature_names)
    assert results["data"]["train_windows"] > 0
    assert results["data"]["test_windows"] > 0
    assert results["models"]["supervised"]["multiclass"]["accuracy"] > 0.65
    assert results["models"]["supervised"]["binary"]["f1"] > 0.45
    assert results["models"]["supervised"]["feature_importance"]
    assert "isolation_forest" in results["models"]["unsupervised"]
    assert "autoencoder" in results["models"]["unsupervised"]
    assert "temporal" in results["models"]["unsupervised"]

    metrics = results["models"]["supervised"]["multiclass"]
    assert set(metrics["per_class"]) == set(ALL_LABELS)
    assert metrics["confusion_matrix"]["labels"] == list(ALL_LABELS)
    for unsup in results["models"]["unsupervised"].values():
        assert 0.0 <= unsup["metrics"]["roc_auc"] <= 1.0
        assert 0.0 <= unsup["metrics"]["recall"] <= 1.0

    # The model bundle has window geometry for reproducible scoring.
    assert trained.bundle.window_ticks == 24
    assert trained.bundle.window_stride == 6
    assert NORMAL in trained.bundle.classes
    assert tiny_dataset.missions


def test_bundle_round_trip_and_score_recording(trained, tiny_dataset, tmp_path) -> None:
    path = tmp_path / "model.joblib"
    save_bundle(path, trained.bundle)
    loaded = load_bundle(path)

    window_dataset = tiny_dataset.window_dataset()
    sample = window_dataset.X[:25]
    sample_seq = window_dataset.X_seq[:25]
    original = predict_windows(trained.bundle, sample, sample_seq)
    restored = predict_windows(loaded, sample, sample_seq)
    assert np.array_equal(original["predicted"], restored["predicted"])
    assert np.allclose(original["anomaly_prob"], restored["anomaly_prob"])
    assert np.allclose(original["temporal_score"], restored["temporal_score"])

    record = tiny_dataset.missions[0]
    windows, predictions = score_recording(loaded, record.columns())
    assert len(windows) == len(predictions["predicted"])
    assert len(windows) > 0
    assert np.all((predictions["anomaly_prob"] >= 0.0) & (predictions["anomaly_prob"] <= 1.0))
    assert "temporal_score" in predictions


def test_bundle_rejects_wrong_feature_shape(trained) -> None:
    with pytest.raises(ValueError, match="columns|expects"):
        predict_windows(trained.bundle, np.zeros((5, 3)))
    with pytest.raises(ValueError, match="X_seq|sequence"):
        predict_windows(trained.bundle, np.zeros((5, len(trained.bundle.feature_names))))


def test_unsupervised_scaler_uses_normal_training_windows_only(tiny_windows) -> None:
    train = tiny_windows.subset("train")
    bundle = fit_bundle(
        train.X,
        train.y,
        seed=5,
        include_autoencoder=False,
        include_temporal=False,
    )
    normal = train.X[np.asarray(train.y) == NORMAL]
    normal_std = normal.std(axis=0)
    expected_scale = np.where(normal_std < 1e-12, 1.0, normal_std)
    assert np.allclose(bundle.scaler.mean_, normal.mean(axis=0))
    assert np.allclose(bundle.scaler.scale_, expected_scale)
    # And the mixed training split (with anomalies) has different statistics.
    assert not np.allclose(bundle.scaler.mean_, train.X.mean(axis=0))
    assert bundle.metadata["scaler_scope"] == "normal_train_only"


def test_load_bundle_reports_missing_file(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        load_bundle(tmp_path / "missing.joblib")


def test_fit_bundle_without_autoencoder(tiny_windows) -> None:
    train = tiny_windows.subset("train")
    bundle = fit_bundle(
        train.X,
        train.y,
        seed=3,
        include_autoencoder=False,
        include_temporal=False,
    )
    assert bundle.autoencoder is None
    assert bundle.autoencoder_threshold is None
    assert bundle.temporal is None
    predictions = predict_windows(bundle, tiny_windows.subset("test").X[:10])
    assert "autoencoder_score" not in predictions
    assert "temporal_score" not in predictions
