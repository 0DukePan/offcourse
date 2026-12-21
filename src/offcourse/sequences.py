"""Per-tick sequence channels for temporal models (LSTM autoencoder).

The tabular feature extractor summarises a window; this module keeps the
within-window temporal shape. Each channel is a unitless, bounded-ish derived
signal computed from onboard telemetry only, and each window is pooled to 12
timesteps (24 ticks at 5 Hz → pairs of consecutive ticks).
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

from .features import WindowInfo, wrap_deg_np
from .telemetry import TELEMETRY_COLUMNS

SEQUENCE_LENGTH = 12

SEQUENCE_CHANNELS: tuple[str, ...] = (
    "speed",
    "vertical_speed",
    "heading_rate",
    "gyro_rate",
    "compass_gyro_residual",
    "course_heading_diff",
    "accel_h",
    "accel_jerk",
    "gps_imu_residual",
    "gps_baro_residual",
    "gps_sats",
    "gps_hdop",
    "motor_spread",
    "motor_min",
    "wp_distance",
    "wp_index_jump",
    "airspeed_ground_diff",
    "wp_bearing_course_error",
    "alt_tracking_error",
    "roll",
)

SEQUENCE_CHANNEL_DESCRIPTIONS: dict[str, str] = {
    "speed": "ground speed / 12 m/s",
    "vertical_speed": "vertical speed / 2.5 m/s",
    "heading_rate": "compass turn rate / 60 deg/s",
    "gyro_rate": "yaw gyro / 60 deg/s",
    "compass_gyro_residual": "|heading rate - gyro| / 60",
    "course_heading_diff": "|course - heading| / 60 deg",
    "accel_h": "horizontal IMU accel / 3 m/s^2",
    "accel_jerk": "horizontal accel change / 10 m/s^3",
    "gps_imu_residual": "|GPS velocity derivative - IMU accel| / 5",
    "gps_baro_residual": "|GPS altitude - baro altitude| / 2 m",
    "gps_sats": "(satellites - 12) / 6",
    "gps_hdop": "(HDOP - 1) / 3",
    "motor_spread": "(max motor - min motor) / 0.5",
    "motor_min": "(min motor - 0.5) / 0.5",
    "wp_distance": "distance to active waypoint / 100 m",
    "wp_index_jump": "waypoint index step / 2",
    "airspeed_ground_diff": "|ground speed - airspeed| / 4 m/s",
    "wp_bearing_course_error": "|course - bearing to waypoint| / 60 deg",
    "alt_tracking_error": "(altitude - target altitude) / 5 m",
    "roll": "bank angle / 30 deg",
}


def sequence_channels(columns: dict[str, np.ndarray]) -> np.ndarray:
    """Return an (n_ticks, n_channels) array of per-tick sequence channels."""
    for column in TELEMETRY_COLUMNS:
        if column not in columns:
            raise ValueError(f"missing telemetry column: {column}")
    t = np.asarray(columns["t_s"], dtype=float)
    n = len(t)
    if n == 0:
        return np.empty((0, len(SEQUENCE_CHANNELS)), dtype=float)
    dt_values = np.diff(t)
    dt = float(np.median(dt_values)) if dt_values.size else 0.2
    if not np.isfinite(dt) or dt <= 0.0:
        dt = 0.2

    x = columns["x_m"].astype(float)
    y = columns["y_m"].astype(float)
    alt = columns["alt_m"].astype(float)
    vx = columns["vx_mps"].astype(float)
    vy = columns["vy_mps"].astype(float)
    vz = columns["vz_mps"].astype(float)
    heading = columns["heading_deg"].astype(float)
    gyro = columns["gyro_z_dps"].astype(float)
    ax = columns["accel_x_mps2"].astype(float)
    ay = columns["accel_y_mps2"].astype(float)
    baro = columns["baro_alt_m"].astype(float)
    sats = columns["gps_sats"].astype(float)
    hdop = columns["gps_hdop"].astype(float)
    airspeed = columns["airspeed_mps"].astype(float)
    roll = columns["roll_deg"].astype(float)
    wp_x = columns["wp_x_m"].astype(float)
    wp_y = columns["wp_y_m"].astype(float)
    wp_alt = columns["wp_alt_m"].astype(float)
    wp_index = columns["wp_index"].astype(float)
    motors = np.vstack([columns[f"motor_{i}"].astype(float) for i in range(1, 5)])

    speed = np.hypot(vx, vy)
    heading_rate = np.zeros(n, dtype=float)
    if n > 1:
        heading_rate[:-1] = wrap_deg_np(np.diff(heading)) / dt
        heading_rate[-1] = heading_rate[-2] if n > 2 else 0.0
    compass_res = np.abs(heading_rate - gyro)
    course = np.degrees(np.arctan2(vy, vx))
    crab = np.abs(wrap_deg_np(course - heading))

    accel_h = np.hypot(ax, ay)
    accel_jerk = np.zeros(n, dtype=float)
    if n > 1:
        accel_jerk[1:] = np.abs(np.diff(accel_h)) / dt

    gps_imu = np.zeros(n, dtype=float)
    if n > 1:
        dvx = np.diff(vx) / dt
        dvy = np.diff(vy) / dt
        gps_imu[1:] = np.hypot(dvx - ax[1:], dvy - ay[1:])
        gps_imu[0] = gps_imu[1]

    gps_baro = np.abs(alt - baro)
    motor_spread = motors.max(axis=0) - motors.min(axis=0)
    motor_min = motors.min(axis=0)

    wp_dist = np.hypot(wp_x - x, wp_y - y)
    wp_index_jump = np.zeros(n, dtype=float)
    if n > 1:
        wp_index_jump[1:] = np.diff(wp_index)
    bearing = np.degrees(np.arctan2(wp_y - y, wp_x - x))
    bearing_course_error = np.abs(wrap_deg_np(course - bearing))

    channels = np.column_stack(
        [
            speed / 12.0,
            vz / 2.5,
            heading_rate / 60.0,
            gyro / 60.0,
            compass_res / 60.0,
            crab / 60.0,
            accel_h / 3.0,
            accel_jerk / 10.0,
            gps_imu / 5.0,
            gps_baro / 2.0,
            (sats - 12.0) / 6.0,
            (hdop - 1.0) / 3.0,
            motor_spread / 0.5,
            (motor_min - 0.5) / 0.5,
            wp_dist / 100.0,
            wp_index_jump / 2.0,
            np.abs(speed - airspeed) / 4.0,
            bearing_course_error / 60.0,
            (alt - wp_alt) / 5.0,
            roll / 30.0,
        ]
    )
    if channels.shape[1] != len(SEQUENCE_CHANNELS):
        raise AssertionError("sequence channel count drift")
    return np.nan_to_num(channels, nan=0.0, posinf=0.0, neginf=0.0)


def _pool_sequence(sequence: np.ndarray, length: int) -> np.ndarray:
    n = sequence.shape[0]
    if n == length:
        return sequence.astype(float, copy=True)
    if n > length:
        chunks = np.array_split(sequence, length, axis=0)
        return np.vstack([chunk.mean(axis=0) for chunk in chunks])
    # Very short windows: pad with the last row (only reachable with custom
    # window sizes below the default 24 ticks).
    pad = np.repeat(sequence[-1:], length - n, axis=0)
    return np.vstack([sequence, pad]).astype(float, copy=True)


def extract_sequences(
    columns: dict[str, np.ndarray],
    windows: Sequence[WindowInfo],
    sequence_length: int = SEQUENCE_LENGTH,
) -> np.ndarray:
    """Extract a (n_windows, sequence_length, n_channels) tensor."""
    channels = sequence_channels(columns)
    out = []
    for window in windows:
        sl = channels[window.start_index:window.end_index]
        if len(sl) == 0:
            out.append(np.zeros((sequence_length, len(SEQUENCE_CHANNELS)), dtype=float))
        else:
            out.append(_pool_sequence(sl, sequence_length))
    if not out:
        return np.empty((0, sequence_length, len(SEQUENCE_CHANNELS)), dtype=float)
    return np.stack(out, axis=0)


def latest_sequence(
    columns: dict[str, np.ndarray],
    window_ticks: int,
    sequence_length: int = SEQUENCE_LENGTH,
) -> np.ndarray:
    """Sequence tensor for the most recent complete window in a live buffer."""
    channels = sequence_channels(columns)
    if len(channels) < window_ticks:
        raise ValueError(f"need {window_ticks} ticks for a window, got {len(channels)}")
    sl = channels[-window_ticks:]
    return _pool_sequence(sl, sequence_length)[None, :, :]


def validate_sequence_shape(seq: np.ndarray, sequence_length: int = SEQUENCE_LENGTH) -> None:
    if seq.ndim != 3 or seq.shape[1] != sequence_length or seq.shape[2] != len(SEQUENCE_CHANNELS):
        raise ValueError(
            f"expected sequences shaped (n, {sequence_length}, {len(SEQUENCE_CHANNELS)}), got {seq.shape}"
        )
