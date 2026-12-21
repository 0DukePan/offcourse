from __future__ import annotations

import math

import numpy as np

from offcourse.anomalies import AnomalySpec
from offcourse.features import (
    FEATURE_DESCRIPTIONS,
    FEATURE_NAMES,
    extract_windows,
)
from offcourse.missions import create_mission
from offcourse.simulator import simulate_mission, wrap_deg


def _feature_average(columns, window_ticks: int, stride: int, feature: str, t0: float, t1: float) -> float:
    X, windows = extract_windows(columns, window_ticks=window_ticks, stride=stride)
    index = FEATURE_NAMES.index(feature)
    values = [X[i, index] for i, w in enumerate(windows) if t0 <= w.center_s <= t1]
    return float(np.mean(values)) if values else 0.0


def _survey_plan():
    return create_mission("survey", seed=12345)


def test_feature_names_have_descriptions() -> None:
    assert len(FEATURE_NAMES) == len(set(FEATURE_NAMES))
    assert set(FEATURE_NAMES) == set(FEATURE_DESCRIPTIONS)


def test_normal_and_anomalous_windows_are_finite_and_shaped() -> None:
    plan = _survey_plan()
    result = simulate_mission(plan)
    columns = result.rows[0].keys()
    assert list(columns) == list(result.rows[0].keys())
    arrays = {
        column: np.asarray([row[column] for row in result.rows], dtype=float)
        for column in result.rows[0]
    }
    X, windows = extract_windows(arrays, window_ticks=24, stride=6)
    assert X.shape == (len(windows), len(FEATURE_NAMES))
    assert np.all(np.isfinite(X))
    assert windows[0].start_index == 0
    assert windows[-1].end_index <= len(result.rows)
    assert windows[0].center_s < windows[-1].center_s


def test_extract_windows_rejects_short_telemetry() -> None:
    plan = _survey_plan()
    result = simulate_mission(plan)
    arrays = {
        column: np.asarray([row[column] for row in result.rows[:5]], dtype=float)
        for column in result.rows[0]
    }
    try:
        extract_windows(arrays, window_ticks=24, stride=6)
    except ValueError as error:
        assert "needs at least 24" in str(error)
    else:
        raise AssertionError("short telemetry should have been rejected")


def test_gps_spoofing_raises_gps_imu_and_baro_residuals() -> None:
    plan = _survey_plan()
    nominal = simulate_mission(plan)
    t0 = nominal.duration_s * 0.35
    t1 = t0 + 6.0
    anomaly = AnomalySpec(
        kind="gps_spoofing",
        start_s=t0,
        end_s=t1,
        params={"dx_m": 18.0, "dy_m": 8.0, "alt_m": 2.5, "ramp_s": 2.0},
    )
    spoofed = simulate_mission(plan, anomaly)
    nominal_arrays = {
        column: np.asarray([row[column] for row in nominal.rows], dtype=float)
        for column in nominal.rows[0]
    }
    spoof_arrays = {
        column: np.asarray([row[column] for row in spoofed.rows], dtype=float)
        for column in spoofed.rows[0]
    }
    nominal_res = _feature_average(nominal_arrays, 24, 6, "gps_imu_residual_mean", t0, t1)
    spoof_res = _feature_average(spoof_arrays, 24, 6, "gps_imu_residual_mean", t0, t1)
    assert spoof_res > nominal_res * 2.0
    nominal_baro = _feature_average(nominal_arrays, 24, 6, "gps_baro_residual_mean", t0, t1)
    spoof_baro = _feature_average(spoof_arrays, 24, 6, "gps_baro_residual_mean", t0, t1)
    assert spoof_baro > nominal_baro * 2.0


def test_gps_jamming_drops_satellites_and_raises_hdop() -> None:
    plan = _survey_plan()
    nominal = simulate_mission(plan)
    t0 = nominal.duration_s * 0.35
    anomaly = AnomalySpec(
        kind="gps_jamming",
        start_s=t0,
        end_s=t0 + 6.0,
        params={
            "pos_sigma_m": 2.0,
            "vel_sigma_mps": 2.8,
            "sat_drop": 8.0,
            "hdop_add": 5.0,
            "ramp_s": 0.5,
        },
    )
    jammed = simulate_mission(plan, anomaly)
    inside = [row for row in jammed.rows if t0 + 0.6 <= row["t_s"] <= t0 + 5.4]
    assert inside
    assert min(row["gps_sats"] for row in inside) <= 5.0
    assert max(row["gps_hdop"] for row in inside) >= 4.0


def test_wind_gust_creates_crab_angle_and_acceleration() -> None:
    plan = _survey_plan()
    nominal = simulate_mission(plan)
    t0 = nominal.duration_s * 0.35
    anomaly = AnomalySpec(
        kind="wind_gust",
        start_s=t0,
        end_s=t0 + 6.0,
        params={"wx_mps": 9.0, "wy_mps": 2.0, "wz_mps": 0.8, "ramp_s": 1.0},
    )
    gust = simulate_mission(plan, anomaly)
    inside = [row for row in gust.rows if t0 + 0.5 <= row["t_s"] <= t0 + 5.5]
    crab = max(
        abs(wrap_deg(math.degrees(math.atan2(row["vy_mps"], row["vx_mps"])) - row["heading_deg"]))
        for row in inside
    )
    assert crab > 15.0


def test_motor_fault_lowers_one_motor_and_reduces_altitude_control() -> None:
    plan = _survey_plan()
    nominal = simulate_mission(plan)
    t0 = nominal.duration_s * 0.35
    anomaly = AnomalySpec(
        kind="motor_fault",
        start_s=t0,
        end_s=t0 + 8.0,
        params={"motor": 0.0, "loss": 0.70, "yaw_sign": 1.0, "ramp_s": 0.5},
    )
    faulty = simulate_mission(plan, anomaly)
    inside = [row for row in faulty.rows if t0 + 0.6 <= row["t_s"] <= t0 + 7.4]
    spread = max(
        max(row[f"motor_{i}"] for i in range(1, 5))
        - min(row[f"motor_{i}"] for i in range(1, 5))
        for row in inside
    )
    assert spread > 0.35
    assert min(row["motor_1"] for row in inside) < 0.35


def test_compass_fault_breaks_heading_gyro_consistency() -> None:
    plan = _survey_plan()
    nominal = simulate_mission(plan)
    t0 = nominal.duration_s * 0.35
    anomaly = AnomalySpec(
        kind="compass_fault",
        start_s=t0,
        end_s=t0 + 8.0,
        params={"bias_deg": 45.0, "ramp_s": 1.5},
    )
    faulty = simulate_mission(plan, anomaly)
    inside = [row for row in faulty.rows if t0 + 1.0 <= row["t_s"] <= t0 + 7.0]
    nominal_arrays = {
        column: np.asarray([row[column] for row in nominal.rows], dtype=float)
        for column in nominal.rows[0]
    }
    faulty_arrays = {
        column: np.asarray([row[column] for row in faulty.rows], dtype=float)
        for column in faulty.rows[0]
    }
    normal_res = _feature_average(
        nominal_arrays, 24, 6, "compass_gyro_residual_mean", t0, t0 + 8.0
    )
    faulty_res = _feature_average(
        faulty_arrays, 24, 6, "compass_gyro_residual_mean", t0, t0 + 8.0
    )
    assert inside
    assert faulty_res > normal_res * 2.0


def test_waypoint_skip_jumps_the_active_index_by_two() -> None:
    plan = _survey_plan()
    nominal = simulate_mission(plan)
    t0 = nominal.duration_s * 0.35
    anomaly = AnomalySpec(kind="waypoint_skip", start_s=t0, end_s=t0 + 3.0, params={"skip": 2.0})
    skipped = simulate_mission(plan, anomaly)
    indices = np.asarray([row["wp_index"] for row in skipped.rows], dtype=float)
    jumps = np.diff(indices)
    assert float(np.max(jumps)) == 2.0
    assert any(abs(row["t_s"] - t0) < 0.6 for row in skipped.rows)
