from __future__ import annotations

import math

import numpy as np

from offcourse.explanations import (
    FEATURE_SIGNAL_INFO,
    SCORE_DEFINITIONS,
    SEVERITY_BASIS,
    build_explanation,
    operational_severity,
)
from offcourse.features import FEATURE_NAMES
from offcourse.missions import create_mission
from offcourse.simulator import simulate_mission


def _window_rows(count: int = 24):
    result = simulate_mission(create_mission("survey", seed=123))
    return result.rows[:count], result.mission


def test_installed_signal_info_references_real_features() -> None:
    for name, info in FEATURE_SIGNAL_INFO.items():
        assert name in FEATURE_NAMES
        assert info["signal"] and info["unit"]
    assert "not a calibrated probability" in SCORE_DEFINITIONS["confidence"].lower() or "uncalibrated" in SCORE_DEFINITIONS["confidence"].lower()
    assert "uncalibrated" in SCORE_DEFINITIONS["anomaly_prob"].lower()
    assert "rpm" in SCORE_DEFINITIONS["motor_output"].lower()


def test_severity_is_heuristic_banded_and_persistence_aware() -> None:
    assert operational_severity(None)["level"] == "none"
    assert operational_severity(0.4)["level"] == "none"
    assert operational_severity(0.55)["level"] == "low"
    assert operational_severity(0.75)["level"] == "medium"
    assert operational_severity(0.95)["level"] == "high"
    assert operational_severity(0.55, persistence_windows=5)["level"] == "medium"
    assert operational_severity(0.75, persistence_windows=5)["level"] == "high"
    assert operational_severity(0.95, is_detection=False)["level"] == "none"
    assert "Not a calibrated probability" in SEVERITY_BASIS
    assert "heuristic" in operational_severity(0.8)["basis"].lower()


def test_explanation_with_normal_baseline_and_actual_observed_values() -> None:
    rows, _plan = _window_rows()
    baseline = {
        name: {
            "mean": 0.0,
            "std": 1.0,
            "min": -5.0,
            "p01": -2.0,
            "p05": -1.5,
            "p50": 0.0,
            "p95": 1.5,
            "p99": 2.0,
            "max": 5.0,
            "count": 100,
        }
        for name in FEATURE_NAMES
    }
    metadata = {
        "normal_train_windows": 100,
        "scaler_scope": "normal_train_only",
        "normal_feature_stats": baseline,
    }
    explanation = build_explanation(
        label="gps_spoofing",
        window_rows=rows,
        bundle_metadata=metadata,
        plan_waypoints=None,
        anomaly_score=0.93,
        confidence=0.88,
        persistence_windows=2,
        class_probabilities={"normal": 0.07, "gps_spoofing": 0.88, "wind_gust": 0.05},
    )
    assert explanation["baseline_available"] is True
    assert explanation["baseline_scope"] == "normal training windows only"
    assert explanation["predicted"]["label"] == "gps_spoofing"
    assert explanation["predicted"]["confidence"] == 0.88
    assert explanation["predicted"]["anomaly_score"] == 0.93
    assert explanation["predicted"]["class_uncertainty"]["available"] is True
    assert 0.0 <= explanation["predicted"]["class_uncertainty"]["normalized_entropy"] <= 1.0
    assert explanation["severity"]["level"] == "high"
    assert explanation["severity"]["basis"] == SEVERITY_BASIS
    assert len(explanation["affected_signals"]) >= 1
    assert len(explanation["affected_signals"]) <= 6
    for signal in explanation["affected_signals"]:
        assert signal["feature"] in FEATURE_NAMES
        assert math.isfinite(signal["value"])
        assert signal["baseline_available"] is True
        assert signal["status"] in {
            "above_normal_p99",
            "below_normal_p01",
            "above_normal_p95",
            "below_normal_p05",
            "within_normal_p05_p95",
        }
        assert math.isfinite(signal["z_score"])
    observed = explanation["observed"]
    assert observed["window_start_s"] == round(rows[0]["t_s"], 3)
    assert observed["window_end_s"] == round(rows[-1]["t_s"], 3)
    assert observed["position"]["x_m"] == round(rows[-1]["x_m"], 3)
    assert math.isfinite(observed["route_spatial_deviation_m"])
    assert math.isfinite(observed["altitude_error_m"])
    assert math.isfinite(observed["heading_error_deg"])
    assert observed["plan_available"] is False


def test_explanation_fallback_without_baseline_uses_only_actual_values() -> None:
    rows, _plan = _window_rows()
    explanation = build_explanation(
        label="wind_gust",
        window_rows=rows,
        bundle_metadata={"normal_train_windows": 10},
        plan_waypoints=None,
        anomaly_score=0.72,
        confidence=0.8,
    )
    assert explanation["baseline_available"] is False
    assert "unavailable" in explanation["baseline_scope"]
    assert explanation["feature_deviations"] == []
    assert explanation["affected_signals"]
    for signal in explanation["affected_signals"]:
        assert signal["baseline_available"] is False
        assert signal["z_score"] is None
        assert signal["status"] == "baseline_unavailable"
        assert math.isfinite(signal["value"])
    assert explanation["predicted"]["class_uncertainty"]["available"] is False
    assert explanation["severity"]["level"] == "medium"


def test_explanation_normal_label_has_no_detection_severity() -> None:
    rows, _plan = _window_rows()
    explanation = build_explanation(
        label="normal",
        window_rows=rows,
        bundle_metadata=None,
        plan_waypoints=None,
        anomaly_score=0.12,
        confidence=0.95,
        is_detection=False,
    )
    assert explanation["severity"]["level"] == "none"
    assert explanation["affected_signals"] == []


def test_normal_feature_stats_only_use_normal_training_windows(tiny_windows) -> None:
    from offcourse.config import NORMAL
    from offcourse.models import fit_bundle

    train = tiny_windows.subset("train")
    bundle = fit_bundle(
        train.X,
        train.y,
        seed=5,
        include_autoencoder=False,
        include_temporal=False,
    )
    stats = bundle.metadata["normal_feature_stats"]
    normal = train.X[np.asarray(train.y) == NORMAL]
    for index, name in enumerate(FEATURE_NAMES):
        column = normal[:, index]
        assert stats[name]["mean"] == round(float(column.mean()), 6)
        assert stats[name]["std"] == round(float(column.std()), 6)
        assert stats[name]["min"] == round(float(column.min()), 6)
        assert stats[name]["p99"] == round(float(np.quantile(column, 0.99)), 6)
        assert stats[name]["count"] == len(normal)
        mixed_p99 = float(np.quantile(train.X[:, index], 0.99))
        assert stats[name]["p99"] == round(float(np.quantile(column, 0.99)), 6)
    assert bundle.metadata["normal_train_windows"] == len(normal)
    assert bundle.metadata["scaler_scope"] == "normal_train_only"
    # Mixed training data must not define the baseline quantiles; spot check a
    # displacement-prone feature where anomalies shift the mixed distribution.
    for name in ("gps_imu_residual_mean", "motor_spread_max", "wp_index_jump_max"):
        index = FEATURE_NAMES.index(name)
        mixed_p99 = float(np.quantile(train.X[:, index], 0.99))
        normal_p99 = float(np.quantile(normal[:, index], 0.99))
        assert stats[name]["p99"] == round(normal_p99, 6)
        assert stats[name]["p99"] == round(normal_p99, 6)
        # Not asserting mixed != normal on tiny random data; the equality above is
        # the actual no-leak regression check.
        _ = mixed_p99
