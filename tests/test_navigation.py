from __future__ import annotations

import math

import pytest

from offcourse.navigation import compute_navigation_metrics, wrap_deg


def _row(**overrides):
    base = {
        "t_s": 1.0,
        "x_m": 50.0,
        "y_m": 10.0,
        "alt_m": 32.0,
        "vx_mps": 8.0,
        "vy_mps": 0.0,
        "vz_mps": 0.5,
        "heading_deg": 0.0,
        "airspeed_mps": 9.0,
        "gyro_z_dps": 0.0,
        "accel_x_mps2": 0.0,
        "accel_y_mps2": 0.0,
        "baro_alt_m": 30.5,
        "gps_sats": 12.0,
        "gps_hdop": 1.1,
        "wp_index": 1.0,
        "wp_x_m": 100.0,
        "wp_y_m": 0.0,
        "wp_alt_m": 30.0,
    }
    base.update(overrides)
    return base


def test_navigation_metrics_on_simple_plan() -> None:
    plan = [[0.0, 0.0, 30.0], [100.0, 0.0, 30.0]]
    nav = compute_navigation_metrics(_row(), plan)
    assert nav["plan_available"] is True
    assert nav["cross_track_error_m"] == pytest.approx(10.0, abs=1e-3)
    assert nav["nearest_plan_distance_m"] == pytest.approx(10.0, abs=1e-3)
    assert nav["spatial_deviation_source"] == "cross_track_to_active_plan_leg"
    assert nav["spatial_deviation_m"] == pytest.approx(10.0, abs=1e-3)
    assert nav["distance_to_active_waypoint_m"] == pytest.approx(math.hypot(50, 10), abs=1e-3)
    assert nav["altitude_error_m"] == pytest.approx(2.0, abs=1e-3)
    bearing = math.degrees(math.atan2(-10.0, 50.0))
    assert nav["heading_error_deg"] == pytest.approx(wrap_deg(0.0 - bearing), abs=1e-2)
    assert nav["ground_speed_mps"] == pytest.approx(8.0)
    assert nav["airspeed_ground_diff_mps"] == pytest.approx(1.0)
    assert nav["gps_quality"]["satellites"] == 12.0
    assert nav["sensor_consistency"]["gps_baro_altitude_difference_m"] == pytest.approx(1.5)
    assert nav["simulator_truth"] is None


def test_navigation_without_plan_uses_target_distance_and_marks_source() -> None:
    nav = compute_navigation_metrics(_row(), None)
    assert nav["plan_available"] is False
    assert nav["cross_track_error_m"] is None
    assert nav["nearest_plan_distance_m"] is None
    assert nav["spatial_deviation_source"] == "distance_to_active_waypoint"
    assert nav["spatial_deviation_m"] == pytest.approx(math.hypot(50, 10), abs=1e-3)
    assert nav["distance_to_active_waypoint_m"] == pytest.approx(math.hypot(50, 10), abs=1e-3)
    assert nav["altitude_error_m"] == pytest.approx(2.0)


def test_navigation_residuals_and_sim_truth() -> None:
    previous = _row(t_s=0.8, vx_mps=7.6, vy_mps=0.0, heading_deg=0.0, gyro_z_dps=0.0)
    current = _row(t_s=1.0, vx_mps=8.0, vy_mps=0.0, accel_x_mps2=1.0, accel_y_mps2=0.0)
    nav = compute_navigation_metrics(current, None, previous_row=previous, sim_truth_position=(51.0, 9.0, 31.0))
    # dv/dt = 2.0 m/s^2; accel_x = 1.0 => residual 1.0
    assert nav["sensor_consistency"]["gps_imu_accel_residual_mps2"] == pytest.approx(1.0, abs=1e-3)
    assert nav["simulator_truth"]["available"] is True
    assert nav["simulator_truth"]["gps_horizontal_error_m"] == pytest.approx(math.hypot(-1.0, 1.0), abs=1e-3)
    assert nav["simulator_truth"]["gps_vertical_error_m"] == pytest.approx(1.0, abs=1e-3)


def test_navigation_compass_residual_and_wrap() -> None:
    previous = _row(t_s=0.8, heading_deg=0.0, gyro_z_dps=2.0)
    current = _row(t_s=1.0, heading_deg=5.0, gyro_z_dps=2.0)
    nav = compute_navigation_metrics(current, None, previous_row=previous)
    # heading rate 5 deg / 0.2s = 25 deg/s vs previous-interval gyro 2 => residual 23
    assert nav["sensor_consistency"]["compass_gyro_residual_dps"] == pytest.approx(23.0, abs=1e-3)
    assert wrap_deg(359.0) == pytest.approx(-1.0)
    assert wrap_deg(-181.0) == pytest.approx(179.0)
