"""Causal per-tick navigation errors and sensor-consistency indicators.

All quantities are derived from the current/previous measured telemetry row and
the mission plan. The simulator's physical truth position may be supplied only
for an explicitly labeled simulation-only GPS-vs-physics error. Missing plan or
truth data yields ``None``/``available: false`` rather than invented numbers.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np


def wrap_deg(angle: float) -> float:
    return (float(angle) + 180.0) % 360.0 - 180.0


def _waypoint(plan_waypoints: Sequence[Sequence[float]] | None) -> list[tuple[float, float, float]]:
    if not plan_waypoints:
        return []
    points: list[tuple[float, float, float]] = []
    for point in plan_waypoints:
        if isinstance(point, Mapping):
            points.append((float(point["x_m"]), float(point["y_m"]), float(point["alt_m"])))
        elif len(point) >= 3:
            points.append((float(point[0]), float(point[1]), float(point[2])))
    return points


def _point_to_segment_2d(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> tuple[float, float, float]:
    dx, dy = bx - ax, by - ay
    length_sq = dx * dx + dy * dy
    if length_sq <= 1e-12:
        return math.hypot(px - ax, py - ay), ax, ay
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / length_sq))
    qx, qy = ax + t * dx, ay + t * dy
    return math.hypot(px - qx, py - qy), qx, qy


def _nearest_on_polyline(
    x: float, y: float, points: list[tuple[float, float, float]]
) -> tuple[float, float, float, float]:
    best_distance = math.inf
    best_point = (x, y, 0.0)
    best_along = 0.0
    if len(points) == 1:
        return math.hypot(x - points[0][0], y - points[0][1]), points[0][0], points[0][1], 0.0
    for index in range(1, len(points)):
        ax, ay, az = points[index - 1]
        bx, by, bz = points[index]
        dist2d, qx, qy = _point_to_segment_2d(x, y, ax, ay, bx, by)
        dx, dy = bx - ax, by - ay
        length_sq = dx * dx + dy * dy
        fraction = 0.0
        if length_sq > 1e-12:
            fraction = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / length_sq))
        qz = az + fraction * (bz - az)
        dist3 = math.sqrt(dist2d * dist2d + (float(0.0) - 0.0) ** 2)
        # Horizontal deviation is what route tracking normally reports; keep
        # altitude error separately. Return the nearest horizontal point + alt.
        if dist2d < best_distance:
            best_distance = dist2d
            best_point = (qx, qy, qz)
            segment_along = sum(
                math.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1])
                for i in range(1, index)
            )
            segment_len = math.hypot(dx, dy)
            best_along = segment_along + fraction * segment_len
    return float(best_distance), float(best_point[0]), float(best_point[1]), float(best_along)


def compute_navigation_metrics(
    row: Mapping[str, float],
    plan_waypoints: Sequence[Sequence[float]] | None = None,
    previous_row: Mapping[str, float] | None = None,
    sim_truth_position: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Compute navigation/error metrics for one tick from measured telemetry only."""
    x = float(row["x_m"])
    y = float(row["y_m"])
    alt = float(row["alt_m"])
    vx = float(row["vx_mps"])
    vy = float(row["vy_mps"])
    vz = float(row["vz_mps"])
    heading = float(row["heading_deg"])
    wp_x = float(row["wp_x_m"])
    wp_y = float(row["wp_y_m"])
    wp_alt = float(row["wp_alt_m"])
    wp_index = int(round(float(row["wp_index"])))

    target_distance = math.hypot(wp_x - x, wp_y - y)
    altitude_error = alt - wp_alt
    bearing = math.degrees(math.atan2(wp_y - y, wp_x - x))
    heading_error = wrap_deg(heading - bearing)
    ground_speed = math.hypot(vx, vy)
    airspeed = float(row["airspeed_mps"])
    sats = float(row["gps_sats"])
    hdop = float(row["gps_hdop"])
    baro = float(row["baro_alt_m"])
    baro_difference = alt - baro

    points = _waypoint(plan_waypoints)
    plan_available = len(points) >= 2
    cross_track: float | None = None
    nearest_plan: float | None = None
    along_track: float | None = None
    if plan_available:
        nearest_plan, _qx, _qy, along_track = _nearest_on_polyline(x, y, points)
        target_idx = max(0, min(wp_index, len(points) - 1))
        prev_idx = max(0, target_idx - 1)
        ax, ay, _az = points[prev_idx]
        bx, by, _bz = points[target_idx]
        if prev_idx == target_idx:
            cross_track = math.hypot(x - bx, y - by)
        else:
            cross_track, _cx, _cy = _point_to_segment_2d(x, y, ax, ay, bx, by)
    spatial_deviation = cross_track if cross_track is not None else float(target_distance)
    spatial_source = (
        "cross_track_to_active_plan_leg" if cross_track is not None else "distance_to_active_waypoint"
    )

    gps_imu_residual: float | None = None
    compass_gyro_residual: float | None = None
    dt: float | None = None
    if previous_row is not None:
        prev_t = float(previous_row["t_s"])
        dt = float(row["t_s"]) - prev_t
        if dt > 1e-9:
            dvx = (vx - float(previous_row["vx_mps"])) / dt
            dvy = (vy - float(previous_row["vy_mps"])) / dt
            # Align with the feature extractor: current accelerometer against
            # the finite-difference velocity over (t_prev, t_current).
            gps_imu_residual = float(
                math.hypot(
                    dvx - float(row["accel_x_mps2"]),
                    dvy - float(row["accel_y_mps2"]),
                )
            )
            dheading = wrap_deg(heading - float(previous_row["heading_deg"])) / dt
            # Like the feature extractor, row i's gyro covers [t_i, t_i + dt]:
            # compare the heading change to the previous row's gyro value.
            compass_gyro_residual = abs(
                dheading - float(previous_row["gyro_z_dps"])
            )

    result: dict[str, Any] = {
        "spatial_deviation_m": round(float(spatial_deviation), 3),
        "spatial_deviation_source": spatial_source,
        "cross_track_error_m": None if cross_track is None else round(float(cross_track), 3),
        "nearest_plan_distance_m": None if nearest_plan is None else round(float(nearest_plan), 3),
        "along_track_distance_m": None if along_track is None else round(float(along_track), 3),
        "plan_available": bool(plan_available),
        "distance_to_active_waypoint_m": round(float(target_distance), 3),
        "altitude_error_m": round(float(altitude_error), 3),
        "altitude_error_definition": "measured alt_m minus active target wp_alt_m",
        "heading_error_deg": round(float(heading_error), 3),
        "heading_error_definition": "wrapped(measured heading_deg - bearing to active target waypoint); telemetry angle convention",
        "bearing_to_waypoint_deg": round(float(bearing), 3),
        "ground_speed_mps": round(float(ground_speed), 3),
        "airspeed_mps": round(float(airspeed), 3),
        "airspeed_ground_diff_mps": round(abs(float(ground_speed) - float(airspeed)), 3),
        "vertical_speed_mps": round(float(vz), 3),
        "wp_index": int(wp_index),
        "gps_quality": {
            "satellites": round(sats, 3),
            "hdop": round(hdop, 3),
            "note": "raw receiver quality values; not a calibrated position-uncertainty estimate",
        },
        "sensor_consistency": {
            "gps_baro_altitude_difference_m": round(float(baro_difference), 3),
            "gps_imu_accel_residual_mps2": (
                None if gps_imu_residual is None else round(float(gps_imu_residual), 3)
            ),
            "compass_gyro_residual_dps": (
                None
                if compass_gyro_residual is None
                else round(float(compass_gyro_residual), 3)
            ),
            "dt_s": None if dt is None else round(float(dt), 3),
            "note": "magnitudes of cross-sensor residuals derived from telemetry; not formal uncertainty intervals",
        },
        "simulator_truth": None,
    }
    if sim_truth_position is not None:
        sx, sy, sz = (float(sim_truth_position[0]), float(sim_truth_position[1]), float(sim_truth_position[2]))
        result["simulator_truth"] = {
            "available": True,
            "gps_horizontal_error_m": round(math.hypot(x - sx, y - sy), 3),
            "gps_vertical_error_m": round(alt - sz, 3),
            "note": "simulation-only difference between measured GPS telemetry and physical truth; never used by inference",
        }
    return result
