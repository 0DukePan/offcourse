"""Telemetry-derived anomaly explanations and honest score terminology.

Explanations use only the causal telemetry window passed in plus optional
normal-training feature statistics stored in the model bundle metadata. Nothing
here reads future rows or ground truth. Operational severity is an explicit
display heuristic derived from the uncalibrated supervised anomaly score and
span persistence; it is not a calibrated probability or certified risk level.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from .config import ALL_LABELS, NORMAL
from .features import FEATURE_DESCRIPTIONS, FEATURE_NAMES, window_feature_vector
from .navigation import compute_navigation_metrics
from .telemetry import rows_to_arrays

FEATURE_SIGNAL_INFO: dict[str, dict[str, str]] = {
    "gps_imu_residual_mean": {
        "signal": "GPS–IMU acceleration residual (mean)",
        "unit": "m/s²",
    },
    "gps_imu_residual_rms": {
        "signal": "GPS–IMU acceleration residual (RMS)",
        "unit": "m/s²",
    },
    "gps_imu_slope_residual": {
        "signal": "GPS–IMU net velocity-slope residual",
        "unit": "m/s²",
    },
    "gps_baro_residual_mean": {
        "signal": "GPS altitude − barometric altitude (mean)",
        "unit": "m",
    },
    "gps_baro_residual_max": {
        "signal": "GPS altitude − barometric altitude (peak)",
        "unit": "m",
    },
    "gps_sats_mean": {"signal": "GPS satellites in use (mean)", "unit": "count"},
    "gps_sats_min": {"signal": "GPS satellites in use (minimum)", "unit": "count"},
    "gps_hdop_mean": {"signal": "GPS HDOP (mean)", "unit": "ratio"},
    "gps_hdop_max": {"signal": "GPS HDOP (peak)", "unit": "ratio"},
    "course_heading_diff_mean": {
        "signal": "Ground course vs compass heading / crab angle (mean)",
        "unit": "deg",
    },
    "course_heading_diff_max": {
        "signal": "Ground course vs compass heading / crab angle (peak)",
        "unit": "deg",
    },
    "heading_rate_mean": {"signal": "Compass turn rate (mean |rate|)", "unit": "deg/s"},
    "heading_rate_max": {"signal": "Compass turn rate (peak |rate|)", "unit": "deg/s"},
    "compass_gyro_residual_mean": {
        "signal": "Compass turn rate vs yaw gyro (mean residual)",
        "unit": "deg/s",
    },
    "compass_gyro_residual_max": {
        "signal": "Compass turn rate vs yaw gyro (peak residual)",
        "unit": "deg/s",
    },
    "airspeed_ground_diff_mean": {
        "signal": "Ground speed vs airspeed gap (mean)",
        "unit": "m/s",
    },
    "speed_delta_rate": {"signal": "Net speed change rate", "unit": "m/s²"},
    "speed_max": {"signal": "Peak ground speed", "unit": "m/s"},
    "accel_h_max": {"signal": "Peak horizontal acceleration", "unit": "m/s²"},
    "accel_jerk_max": {"signal": "Peak horizontal acceleration jerk", "unit": "m/s³"},
    "motor_spread_mean": {
        "signal": "Motor output spread (mean; normalized 0–1 output)",
        "unit": "normalized 0–1",
    },
    "motor_spread_max": {
        "signal": "Motor output spread (peak; normalized 0–1 output)",
        "unit": "normalized 0–1",
    },
    "motor_min_mean": {
        "signal": "Lowest motor output (mean; normalized 0–1 output)",
        "unit": "normalized 0–1",
    },
    "motor_min_p10": {
        "signal": "Lowest motor output (10th percentile; normalized 0–1 output)",
        "unit": "normalized 0–1",
    },
    "motor_saturation_frac": {
        "signal": "Fraction of window with saturated/near-zero motor output",
        "unit": "fraction",
    },
    "vz_mean": {"signal": "Vertical speed (mean)", "unit": "m/s"},
    "vz_std": {"signal": "Vertical speed variability", "unit": "m/s"},
    "alt_change_rate": {"signal": "Net altitude change rate", "unit": "m/s"},
    "roll_mean_abs": {"signal": "Mean absolute roll angle", "unit": "deg"},
    "roll_max_abs": {"signal": "Peak absolute roll angle", "unit": "deg"},
    "pitch_mean_abs": {"signal": "Mean absolute pitch angle", "unit": "deg"},
    "wp_distance_mean": {"signal": "Distance to active waypoint (mean)", "unit": "m"},
    "wp_distance_end": {"signal": "Distance to active waypoint (window end)", "unit": "m"},
    "wp_distance_jump_max": {"signal": "Largest single-step waypoint distance jump", "unit": "m"},
    "wp_index_jump_max": {"signal": "Largest waypoint index jump", "unit": "steps"},
    "wp_progress_rate": {"signal": "Waypoint index progress rate", "unit": "steps/s"},
    "wp_bearing_course_error_mean": {
        "signal": "Bearing to waypoint vs ground course (mean error)",
        "unit": "deg",
    },
    "wp_bearing_course_error_max": {
        "signal": "Bearing to waypoint vs ground course (peak error)",
        "unit": "deg",
    },
    "wp_bearing_heading_error_mean": {
        "signal": "Bearing to waypoint vs compass heading (mean error)",
        "unit": "deg",
    },
    "wp_bearing_heading_error_max": {
        "signal": "Bearing to waypoint vs compass heading (peak error)",
        "unit": "deg",
    },
    "wp_alt_tracking_error_mean": {"signal": "Altitude error vs waypoint target (mean)", "unit": "m"},
    "wp_alt_tracking_error_max": {"signal": "Altitude error vs waypoint target (peak)", "unit": "m"},
    "position_accel_h_max": {
        "signal": "Peak horizontal acceleration from position differences",
        "unit": "m/s²",
    },
    "battery_drop": {"signal": "Battery percentage lost in window", "unit": "percentage points"},
}

CATEGORY_SIGNAL_FEATURES: dict[str, tuple[str, ...]] = {
    "gps_spoofing": (
        "gps_imu_residual_mean",
        "gps_imu_slope_residual",
        "gps_baro_residual_max",
        "gps_baro_residual_mean",
        "wp_bearing_course_error_max",
    ),
    "gps_jamming": (
        "gps_sats_min",
        "gps_sats_mean",
        "gps_hdop_max",
        "gps_hdop_mean",
        "gps_imu_residual_rms",
        "gps_imu_residual_mean",
    ),
    "wind_gust": (
        "course_heading_diff_max",
        "airspeed_ground_diff_mean",
        "accel_h_max",
        "speed_delta_rate",
        "speed_max",
    ),
    "motor_fault": (
        "motor_spread_max",
        "motor_min_p10",
        "motor_saturation_frac",
        "vz_std",
        "wp_alt_tracking_error_max",
        "roll_mean_abs",
    ),
    "compass_fault": (
        "compass_gyro_residual_max",
        "compass_gyro_residual_mean",
        "course_heading_diff_mean",
        "wp_bearing_course_error_mean",
        "heading_rate_max",
    ),
    "waypoint_skip": (
        "wp_index_jump_max",
        "wp_distance_jump_max",
        "wp_progress_rate",
        "wp_bearing_course_error_max",
        "accel_h_max",
    ),
}

CATEGORY_EXPECTED_SIGNATURE: dict[str, str] = {
    "gps_spoofing": "GPS position/altitude bias diverging from IMU and barometric truth; GPS–IMU residual and GPS–baro difference elevated.",
    "gps_jamming": "GPS satellites drop and HDOP rises; measured position/velocity become jittery while inertial sensors stay smoother.",
    "wind_gust": "Ground velocity pushed away from heading; crab angle and ground-speed/airspeed gap grow with acceleration disturbance.",
    "motor_fault": "One normalized motor output drops below the others; motor spread, yaw/attitude and vertical-speed disturbance appear.",
    "compass_fault": "Reported compass heading diverges from yaw gyro and ground course; bearing/heading tracking error grows.",
    "waypoint_skip": "Active waypoint index and distance-to-target jump abruptly; guidance target and requested turn change.",
    NORMAL: "No behavioural anomaly signature expected.",
}

SEVERITY_BASIS = (
    "display heuristic only: supervised anomaly score bands high >= 0.90, medium >= 0.70, "
    "low >= 0.50; spans of >= 5 windows bump low/medium up one level. "
    "Not a calibrated probability or certified operational risk."
)

SCORE_DEFINITIONS: dict[str, str] = {
    "confidence": "Maximum class probability of the supervised classifier; uncalibrated model confidence, not probability of correctness.",
    "anomaly_prob": "Supervised anomaly score 1 - P(normal), kept under this API field name for compatibility; uncalibrated, not a calibrated probability.",
    "unsupervised_score": "Raw Isolation Forest path/score or autoencoder reconstruction MSE; threshold is the 99th percentile of normal training scores.",
    "score_threshold_ratio": "anomaly_score / decision_threshold for unsupervised branches; not a probability.",
    "severity": SEVERITY_BASIS,
    "motor_output": "motor_1..motor_4 are normalized effective motor output in 0..1, not RPM. Propeller animation speed is proportional to normalized output for visualization.",
    "detection_latency": "seconds between injected anomaly start and the end of the first causal window that opened the matching span (signed).",
    "gps_vs_physical": "Simulation-only difference between measured GPS and physical simulator truth; never used by inference.",
}


def _feature_signal_info(name: str) -> dict[str, str]:
    if name in FEATURE_SIGNAL_INFO:
        return FEATURE_SIGNAL_INFO[name]
    return {"signal": FEATURE_DESCRIPTIONS.get(name, name), "unit": "feature units"}


def _class_entropy(probabilities: Mapping[str, float] | None) -> dict[str, Any]:
    if not probabilities:
        return {
            "available": False,
            "entropy_nats": None,
            "normalized_entropy": None,
            "note": "class probabilities unavailable",
        }
    clean = [float(value) for value in probabilities.values() if math.isfinite(float(value)) and float(value) > 0.0]
    total = sum(clean)
    if total <= 0:
        return {
            "available": False,
            "entropy_nats": None,
            "normalized_entropy": None,
            "note": "class probabilities unavailable",
        }
    normalized = [value / total for value in clean]
    entropy = -sum(p * math.log(p) for p in normalized)
    max_entropy = math.log(max(2, len(clean)))
    return {
        "available": True,
        "entropy_nats": round(float(entropy), 5),
        "normalized_entropy": round(float(entropy / max_entropy), 5),
        "note": "Shannon entropy of uncalibrated class probability outputs; not a calibrated predictive uncertainty.",
    }


def operational_severity(
    anomaly_score: float | None,
    persistence_windows: int = 1,
    is_detection: bool = True,
) -> dict[str, Any]:
    """Heuristic display severity derived from score band and persistence."""
    if not is_detection or anomaly_score is None or not math.isfinite(float(anomaly_score)):
        return {
            "level": "none",
            "base_level": "none",
            "persistence_windows": int(max(1, persistence_windows)),
            "persistence_bumped": False,
            "basis": SEVERITY_BASIS,
        }
    score = float(anomaly_score)
    if score >= 0.90:
        base = "high"
    elif score >= 0.70:
        base = "medium"
    elif score >= 0.50:
        base = "low"
    else:
        base = "none"
    level = base
    bumped = False
    if persistence_windows >= 5 and base == "low":
        level = "medium"
        bumped = True
    elif persistence_windows >= 5 and base == "medium":
        level = "high"
        bumped = True
    return {
        "level": level,
        "base_level": base,
        "persistence_windows": int(max(1, persistence_windows)),
        "persistence_bumped": bumped,
        "basis": SEVERITY_BASIS,
    }


def _deviation_entry(
    name: str,
    value: float,
    baseline: Mapping[str, Mapping[str, float]] | None,
) -> dict[str, Any]:
    info = _feature_signal_info(name)
    entry: dict[str, Any] = {
        "feature": name,
        "signal": info["signal"],
        "description": FEATURE_DESCRIPTIONS.get(name, info["signal"]),
        "unit": info["unit"],
        "value": round(float(value), 5),
    }
    if baseline is not None and name in baseline:
        stats = baseline[name]
        mean = float(stats.get("mean", 0.0))
        std = float(stats.get("std", 0.0))
        p01 = float(stats.get("p01", 0.0))
        p05 = float(stats.get("p05", 0.0))
        p95 = float(stats.get("p95", 0.0))
        p99 = float(stats.get("p99", 0.0))
        z = (float(value) - mean) / std if std > 1e-12 else 0.0
        if value > p99:
            status = "above_normal_p99"
        elif value < p01:
            status = "below_normal_p01"
        elif value > p95:
            status = "above_normal_p95"
        elif value < p05:
            status = "below_normal_p05"
        else:
            status = "within_normal_p05_p95"
        entry.update(
            {
                "baseline_available": True,
                "normal_mean": round(mean, 5),
                "normal_std": round(std, 5),
                "normal_p01": round(p01, 5),
                "normal_p05": round(p05, 5),
                "normal_p95": round(p95, 5),
                "normal_p99": round(p99, 5),
                "z_score": round(float(z), 3),
                "status": status,
                "outside_normal_p99_p01": status in ("above_normal_p99", "below_normal_p01"),
            }
        )
        priority = 0 if status in ("above_normal_p99", "below_normal_p01") else (
            1 if status in ("above_normal_p95", "below_normal_p05") else 2
        )
        entry["_priority"] = priority
        entry["_abs_z"] = abs(float(z))
    else:
        entry.update(
            {
                "baseline_available": False,
                "normal_mean": None,
                "normal_std": None,
                "normal_p01": None,
                "normal_p05": None,
                "normal_p95": None,
                "normal_p99": None,
                "z_score": None,
                "status": "baseline_unavailable",
                "outside_normal_p99_p01": None,
            }
        )
        entry["_priority"] = 3
        entry["_abs_z"] = 0.0
    return entry


def _finish_entry(entry: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in entry.items() if not key.startswith("_")}


def build_explanation(
    *,
    label: str,
    window_rows: Sequence[Mapping[str, float]],
    bundle_metadata: Mapping[str, Any] | None,
    plan_waypoints: Sequence[Sequence[float]] | None,
    anomaly_score: float | None,
    confidence: float | None,
    persistence_windows: int = 1,
    class_probabilities: Mapping[str, float] | None = None,
    is_detection: bool | None = None,
) -> dict[str, Any]:
    """Build an explanation from one causal window and optional normal baselines."""
    if not window_rows:
        raise ValueError("explanation needs at least one telemetry row")
    metadata = dict(bundle_metadata or {})
    baseline_raw = metadata.get("normal_feature_stats")
    baseline: dict[str, Mapping[str, float]] | None = (
        {str(k): dict(v) for k, v in baseline_raw.items()}
        if isinstance(baseline_raw, Mapping) and baseline_raw
        else None
    )
    columns = rows_to_arrays(window_rows)
    feature_vector = window_feature_vector(columns)
    values = {
        name: float(feature_vector[index]) for index, name in enumerate(FEATURE_NAMES)
    }
    normalized_label = str(label)
    if is_detection is None:
        is_detection = normalized_label != NORMAL

    deviations = {
        name: _deviation_entry(name, value, baseline)
        for name, value in values.items()
        if math.isfinite(value)
    }
    category_features = list(CATEGORY_SIGNAL_FEATURES.get(normalized_label, ()))
    selected_names: list[str] = []
    if normalized_label in CATEGORY_SIGNAL_FEATURES:
        ranked_category = sorted(
            category_features,
            key=lambda name: (
                deviations[name]["_priority"],
                -float(deviations[name]["_abs_z"]),
                category_features.index(name),
            ),
        )
        if baseline is None:
            ranked_category = category_features[:]
        for name in ranked_category:
            if name not in selected_names and name in deviations:
                selected_names.append(name)
            if len(selected_names) >= 4:
                break
        if baseline is not None:
            generic = sorted(
                (
                    entry
                    for name, entry in deviations.items()
                    if name not in selected_names and entry["outside_normal_p99_p01"]
                ),
                key=lambda entry: -float(entry["_abs_z"]),
            )
            for entry in generic:
                if len(selected_names) >= 6:
                    break
                selected_names.append(entry["feature"])
    else:
        ranked_all = sorted(
            deviations.items(),
            key=lambda item: (item[1]["_priority"], -float(item[1]["_abs_z"])),
        )
        for name, entry in ranked_all:
            if baseline is None:
                break
            if entry["outside_normal_p99_p01"] or entry["_priority"] == 1:
                selected_names.append(name)
            if len(selected_names) >= 4:
                break
    affected_signals = [_finish_entry(deviations[name]) for name in selected_names]
    feature_deviations = [
        _finish_entry(entry)
        for _name, entry in sorted(
            deviations.items(),
            key=lambda item: (item[1]["_priority"], -float(item[1]["_abs_z"])),
        )[:6]
    ] if baseline is not None else []

    latest = window_rows[-1]
    previous = window_rows[-2] if len(window_rows) >= 2 else None
    nav = compute_navigation_metrics(latest, plan_waypoints, previous_row=previous)
    observed = {
        "window_start_s": round(float(window_rows[0]["t_s"]), 3),
        "window_end_s": round(float(latest["t_s"]), 3),
        "position": {
            "x_m": round(float(latest["x_m"]), 3),
            "y_m": round(float(latest["y_m"]), 3),
            "alt_m": round(float(latest["alt_m"]), 3),
        },
        "route_spatial_deviation_m": nav["spatial_deviation_m"],
        "route_deviation_source": nav["spatial_deviation_source"],
        "cross_track_error_m": nav["cross_track_error_m"],
        "distance_to_active_waypoint_m": nav["distance_to_active_waypoint_m"],
        "altitude_error_m": nav["altitude_error_m"],
        "heading_error_deg": nav["heading_error_deg"],
        "ground_speed_mps": nav["ground_speed_mps"],
        "airspeed_mps": nav["airspeed_mps"],
        "airspeed_ground_diff_mps": nav["airspeed_ground_diff_mps"],
        "gps_satellites": round(float(latest["gps_sats"]), 3),
        "gps_hdop": round(float(latest["gps_hdop"]), 3),
        "gps_imu_residual_mean_mps2": round(values["gps_imu_residual_mean"], 5),
        "gps_baro_residual_max_m": round(values["gps_baro_residual_max"], 5),
        "compass_gyro_residual_max_dps": round(values["compass_gyro_residual_max"], 5),
        "course_heading_diff_max_deg": round(values["course_heading_diff_max"], 5),
        "motor_spread_max_normalized": round(values["motor_spread_max"], 5),
        "motor_min_p10_normalized": round(values["motor_min_p10"], 5),
        "motor_saturation_fraction": round(values["motor_saturation_frac"], 5),
        "max_waypoint_index_jump_steps": round(values["wp_index_jump_max"], 5),
        "max_waypoint_distance_jump_m": round(values["wp_distance_jump_max"], 5),
        "peak_horizontal_accel_mps2": round(values["accel_h_max"], 5),
        "plan_available": bool(nav["plan_available"]),
    }
    entropy = _class_entropy(class_probabilities)
    confidence_value = None if confidence is None else round(float(confidence), 5)
    score_value = None if anomaly_score is None else round(float(anomaly_score), 5)
    return {
        "label": normalized_label,
        "baseline_available": baseline is not None,
        "baseline_scope": "normal training windows only"
        if baseline is not None
        else "unavailable (older model bundle without normal_feature_stats)",
        "baseline_normal_windows": int(metadata.get("normal_train_windows", 0))
        if baseline is not None
        else None,
        "affected_signals": affected_signals,
        "feature_deviations": feature_deviations,
        "observed": observed,
        "predicted": {
            "label": normalized_label,
            "expected_behavior": CATEGORY_EXPECTED_SIGNATURE.get(
                normalized_label, "No anomaly signature expected."
            ),
            "confidence": confidence_value,
            "confidence_meaning": SCORE_DEFINITIONS["confidence"],
            "anomaly_score": score_value,
            "anomaly_score_meaning": SCORE_DEFINITIONS["anomaly_prob"],
            "class_probabilities": (
                {str(k): round(float(v), 5) for k, v in class_probabilities.items()}
                if class_probabilities
                else None
            ),
            "class_uncertainty": entropy,
        },
        "severity": operational_severity(
            score_value,
            persistence_windows=persistence_windows,
            is_detection=bool(is_detection),
        ),
        "notes": [
            "Affected signals and observed values come only from the causal telemetry window and optional normal-training baseline.",
            "Severity is a display heuristic, not a calibrated operational risk.",
            "Ground truth is not used to build explanations.",
        ],
    }
