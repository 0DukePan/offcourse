"""Windowed feature extraction for UAV telemetry.

Every feature is computed from the observed telemetry columns only. A window
is a fixed number of ticks (default 24 ticks = 4.8 s at 5 Hz), sliding by
``stride`` ticks. The extractor is stateless and deterministic, so training,
offline detection and tests all see identical features.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from .config import WINDOW_STRIDE, WINDOW_TICKS
from .telemetry import TELEMETRY_COLUMNS

FEATURE_NAMES: tuple[str, ...] = (
    "speed_mean",
    "speed_std",
    "speed_max",
    "speed_delta_rate",
    "vz_mean",
    "vz_std",
    "alt_change_rate",
    "heading_rate_mean",
    "heading_rate_max",
    "gyro_rate_mean",
    "gyro_rate_max",
    "compass_gyro_residual_mean",
    "compass_gyro_residual_max",
    "course_heading_diff_mean",
    "course_heading_diff_max",
    "course_rate_mean",
    "course_rate_max",
    "accel_h_mean",
    "accel_h_max",
    "accel_h_std",
    "accel_z_std",
    "accel_jerk_max",
    "roll_mean_abs",
    "roll_max_abs",
    "roll_std",
    "pitch_mean_abs",
    "gps_imu_residual_mean",
    "gps_imu_residual_rms",
    "gps_imu_slope_residual",
    "gps_baro_residual_mean",
    "gps_baro_residual_max",
    "gps_sats_mean",
    "gps_sats_min",
    "gps_hdop_mean",
    "gps_hdop_max",
    "wp_distance_mean",
    "wp_distance_max",
    "wp_distance_end",
    "wp_distance_jump_max",
    "wp_progress_rate",
    "wp_index_jump_max",
    "wp_bearing_course_error_mean",
    "wp_bearing_course_error_max",
    "wp_bearing_heading_error_mean",
    "wp_bearing_heading_error_max",
    "wp_alt_tracking_error_mean",
    "wp_alt_tracking_error_max",
    "motor_spread_mean",
    "motor_spread_max",
    "motor_min_mean",
    "motor_min_p10",
    "motor_saturation_frac",
    "airspeed_mean",
    "airspeed_std",
    "airspeed_ground_diff_mean",
    "position_accel_h_max",
    "battery_drop",
)

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "speed_mean": "mean ground speed from reported velocity",
    "speed_std": "variability of ground speed in the window",
    "speed_max": "peak ground speed",
    "speed_delta_rate": "net speed change per second",
    "vz_mean": "mean vertical speed",
    "vz_std": "vertical speed variability",
    "alt_change_rate": "net altitude change per second",
    "heading_rate_mean": "mean absolute compass turn rate",
    "heading_rate_max": "peak compass turn rate",
    "gyro_rate_mean": "mean absolute yaw-gyro rate",
    "gyro_rate_max": "peak yaw-gyro rate",
    "compass_gyro_residual_mean": "|compass turn rate - yaw gyro| (compass fault)",
    "compass_gyro_residual_max": "peak |compass turn rate - yaw gyro|",
    "course_heading_diff_mean": "mean |ground course - compass heading| (crab)",
    "course_heading_diff_max": "peak |ground course - compass heading|",
    "course_rate_mean": "mean absolute course turn rate",
    "course_rate_max": "peak course turn rate",
    "accel_h_mean": "mean horizontal IMU acceleration magnitude",
    "accel_h_max": "peak horizontal IMU acceleration",
    "accel_h_std": "variability of horizontal IMU acceleration",
    "accel_z_std": "vertical acceleration variability",
    "accel_jerk_max": "peak change in horizontal acceleration",
    "roll_mean_abs": "mean absolute bank angle",
    "roll_max_abs": "peak absolute bank angle",
    "roll_std": "bank-angle variability",
    "pitch_mean_abs": "mean absolute pitch angle",
    "gps_imu_residual_mean": "mean |GPS velocity derivative - IMU accel|",
    "gps_imu_residual_rms": "RMS |GPS velocity derivative - IMU accel|",
    "gps_imu_slope_residual": "|net GPS velocity change - mean IMU accel|",
    "gps_baro_residual_mean": "mean |GPS altitude - barometric altitude|",
    "gps_baro_residual_max": "peak |GPS altitude - barometric altitude|",
    "gps_sats_mean": "mean GPS satellites in use",
    "gps_sats_min": "minimum GPS satellites in use",
    "gps_hdop_mean": "mean GPS HDOP",
    "gps_hdop_max": "peak GPS HDOP",
    "wp_distance_mean": "mean horizontal distance to active waypoint",
    "wp_distance_max": "peak horizontal distance to active waypoint",
    "wp_distance_end": "distance to active waypoint at window end",
    "wp_distance_jump_max": "largest single-step change in distance to waypoint",
    "wp_progress_rate": "waypoint index advances per second",
    "wp_index_jump_max": "largest single-step waypoint index jump",
    "wp_bearing_course_error_mean": "mean |course - bearing to waypoint|",
    "wp_bearing_course_error_max": "peak |course - bearing to waypoint|",
    "wp_bearing_heading_error_mean": "mean |heading - bearing to waypoint|",
    "wp_bearing_heading_error_max": "peak |heading - bearing to waypoint|",
    "wp_alt_tracking_error_mean": "mean |altitude - target waypoint altitude|",
    "wp_alt_tracking_error_max": "peak |altitude - target waypoint altitude|",
    "motor_spread_mean": "mean (max motor - min motor) output",
    "motor_spread_max": "peak motor output spread",
    "motor_min_mean": "mean lowest motor output",
    "motor_min_p10": "10th percentile of lowest motor output",
    "motor_saturation_frac": "fraction of ticks with a saturated or near-zero motor",
    "airspeed_mean": "mean indicated airspeed",
    "airspeed_std": "airspeed variability",
    "airspeed_ground_diff_mean": "mean |ground speed - airspeed| (wind effect)",
    "position_accel_h_max": "peak horizontal acceleration from position differences",
    "battery_drop": "battery percentage lost during the window",
}


@dataclass(frozen=True)
class WindowInfo:
    start_index: int
    end_index: int
    start_s: float
    end_s: float
    center_s: float

    def as_dict(self) -> dict[str, float | int]:
        return {
            "start_index": self.start_index,
            "end_index": self.end_index,
            "start_s": round(self.start_s, 3),
            "end_s": round(self.end_s, 3),
            "center_s": round(self.center_s, 3),
        }


def wrap_deg_np(angle: np.ndarray) -> np.ndarray:
    return (angle + 180.0) % 360.0 - 180.0


def _mean(values: np.ndarray) -> float:
    return float(np.mean(values)) if values.size else 0.0


def _max(values: np.ndarray) -> float:
    return float(np.max(values)) if values.size else 0.0


def _std(values: np.ndarray) -> float:
    return float(np.std(values)) if values.size else 0.0


def _finite(value: float) -> float:
    if not np.isfinite(value):
        return 0.0
    return float(value)


def _window_feature_vector(a: Mapping[str, np.ndarray]) -> np.ndarray:
    t = a["t_s"]
    n = len(t)
    if n < 2:
        return np.zeros(len(FEATURE_NAMES), dtype=float)
    dt_values = np.diff(t)
    dt = float(np.median(dt_values))
    if not np.isfinite(dt) or dt <= 0.0:
        dt = 0.2
    duration = max(float(t[-1] - t[0]), dt)

    x = a["x_m"]
    y = a["y_m"]
    alt = a["alt_m"]
    vx = a["vx_mps"]
    vy = a["vy_mps"]
    vz = a["vz_mps"]
    heading = a["heading_deg"]
    gyro = a["gyro_z_dps"]
    accel_x = a["accel_x_mps2"]
    accel_y = a["accel_y_mps2"]
    accel_z = a["accel_z_mps2"]
    baro = a["baro_alt_m"]
    sats = a["gps_sats"]
    hdop = a["gps_hdop"]
    airspeed = a["airspeed_mps"]
    roll = a["roll_deg"]
    pitch = a["pitch_deg"]
    wp_x = a["wp_x_m"]
    wp_y = a["wp_y_m"]
    wp_alt = a["wp_alt_m"]
    wp_index = a["wp_index"]
    motors = np.vstack([a[f"motor_{i}"] for i in range(1, 5)])
    battery = a["battery_pct"]

    speed = np.hypot(vx, vy)
    dvx_dt = np.diff(vx) / dt
    dvy_dt = np.diff(vy) / dt
    dh = wrap_deg_np(np.diff(heading)) / dt
    # Row i's gyro is the yaw rate over the interval [t_i, t_i + dt], which
    # matches the heading difference between rows i and i+1.
    gyro_for_interval = gyro[:-1]
    compass_residual = np.abs(dh - gyro_for_interval)

    course = np.degrees(np.arctan2(vy, vx))
    crab = np.abs(wrap_deg_np(course - heading))
    course_rate = np.abs(wrap_deg_np(np.diff(course)) / dt)

    accel_h = np.hypot(accel_x, accel_y)
    accel_jerk = np.abs(np.diff(accel_h)) / dt if n > 2 else np.zeros(0)

    gps_imu_x = dvx_dt - accel_x[1:]
    gps_imu_y = dvy_dt - accel_y[1:]
    gps_imu_vec = np.hypot(gps_imu_x, gps_imu_y)
    slope_vx = float(vx[-1] - vx[0]) / duration
    slope_vy = float(vy[-1] - vy[0]) / duration
    slope_residual = float(
        np.hypot(slope_vx - _mean(accel_x), slope_vy - _mean(accel_y))
    )

    gps_baro = np.abs(alt - baro)

    wp_dist = np.hypot(wp_x - x, wp_y - y)
    wp_dist_jump = np.abs(np.diff(wp_dist))
    wp_alt_error = np.abs(alt - wp_alt)
    bearing = np.degrees(np.arctan2(wp_y - y, wp_x - x))
    bearing_course_error = np.abs(wrap_deg_np(course - bearing))
    bearing_heading_error = np.abs(wrap_deg_np(heading - bearing))
    wp_jumps = np.diff(wp_index)
    wp_jump_max = float(np.max(wp_jumps)) if wp_jumps.size else 0.0
    wp_progress = float(wp_index[-1] - wp_index[0]) / duration

    motor_spread = motors.max(axis=0) - motors.min(axis=0)
    motor_low = motors.min(axis=0)
    saturated = (motors.max(axis=0) >= 0.97) | (motor_low <= 0.03)
    motor_saturation_frac = float(np.mean(saturated))

    if n > 2:
        pos_acc_x = np.diff(x, n=2) / (dt * dt)
        pos_acc_y = np.diff(y, n=2) / (dt * dt)
        position_accel_h_max = float(np.max(np.hypot(pos_acc_x, pos_acc_y)))
    else:
        position_accel_h_max = 0.0

    values = (
        _mean(speed),
        _std(speed),
        _max(speed),
        abs(float(speed[-1] - speed[0])) / duration,
        _mean(vz),
        _std(vz),
        abs(float(alt[-1] - alt[0])) / duration,
        _mean(np.abs(dh)),
        _max(np.abs(dh)),
        _mean(np.abs(gyro)),
        _max(np.abs(gyro)),
        _mean(compass_residual),
        _max(compass_residual),
        _mean(crab),
        _max(crab),
        _mean(course_rate),
        _max(course_rate),
        _mean(accel_h),
        _max(accel_h),
        _std(accel_h),
        _std(accel_z),
        _max(accel_jerk),
        _mean(np.abs(roll)),
        _max(np.abs(roll)),
        _std(roll),
        _mean(np.abs(pitch)),
        _mean(gps_imu_vec),
        float(np.sqrt(np.mean(gps_imu_vec**2))) if gps_imu_vec.size else 0.0,
        slope_residual,
        _mean(gps_baro),
        _max(gps_baro),
        _mean(sats),
        float(np.min(sats)),
        _mean(hdop),
        _max(hdop),
        _mean(wp_dist),
        _max(wp_dist),
        float(wp_dist[-1]),
        _max(wp_dist_jump),
        wp_progress,
        wp_jump_max,
        _mean(bearing_course_error),
        _max(bearing_course_error),
        _mean(bearing_heading_error),
        _max(bearing_heading_error),
        _mean(wp_alt_error),
        _max(wp_alt_error),
        _mean(motor_spread),
        _max(motor_spread),
        _mean(motor_low),
        float(np.percentile(motor_low, 10)),
        motor_saturation_frac,
        _mean(airspeed),
        _std(airspeed),
        _mean(np.abs(speed - airspeed)),
        position_accel_h_max,
        float(battery[0] - battery[-1]),
    )
    if len(values) != len(FEATURE_NAMES):
        raise AssertionError("feature vector length drift")
    return np.asarray([_finite(value) for value in values], dtype=float)


def window_feature_vector(columns: Mapping[str, np.ndarray]) -> np.ndarray:
    """Compute the feature vector for exactly one slice of telemetry."""
    for column in TELEMETRY_COLUMNS:
        if column not in columns:
            raise ValueError(f"missing telemetry column: {column}")
    if len(columns["t_s"]) < 2:
        raise ValueError("a window needs at least two ticks")
    sliced = {column: np.asarray(columns[column], dtype=float) for column in TELEMETRY_COLUMNS}
    vector = _window_feature_vector(sliced)
    if not np.all(np.isfinite(vector)):
        raise ValueError("non-finite feature vector")
    return vector


def extract_windows(
    columns: Mapping[str, np.ndarray],
    window_ticks: int = WINDOW_TICKS,
    stride: int = WINDOW_STRIDE,
) -> tuple[np.ndarray, list[WindowInfo]]:
    """Extract features for every full window in a telemetry recording."""
    for column in TELEMETRY_COLUMNS:
        if column not in columns:
            raise ValueError(f"missing telemetry column: {column}")
    n = len(columns["t_s"])
    if window_ticks < 4:
        raise ValueError("window_ticks must be at least 4")
    if stride < 1:
        raise ValueError("stride must be at least 1")
    if n < window_ticks:
        raise ValueError(
            f"telemetry has {n} ticks; a window needs at least {window_ticks}"
        )

    features: list[np.ndarray] = []
    windows: list[WindowInfo] = []
    for start in range(0, n - window_ticks + 1, stride):
        end = start + window_ticks
        sliced = {column: columns[column][start:end] for column in TELEMETRY_COLUMNS}
        vector = _window_feature_vector(sliced)
        if not np.all(np.isfinite(vector)):
            raise ValueError(f"non-finite feature vector for window starting at tick {start}")
        t = columns["t_s"]
        windows.append(
            WindowInfo(
                start_index=start,
                end_index=end,
                start_s=float(t[start]),
                end_s=float(t[end - 1]),
                center_s=float((t[start] + t[end - 1]) / 2.0),
            )
        )
        features.append(vector)
    matrix = np.vstack(features) if features else np.empty((0, len(FEATURE_NAMES)))
    return matrix, windows
