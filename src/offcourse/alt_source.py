"""Independent second telemetry source for cross-source validation.

This is deliberately *not* the same code path as ``simulator.py``:

* unseen trajectory geometries — figure-eight, ascending spiral, zig-zag cascade;
* a pure-pursuit controller with first-order turn-rate and speed lags instead of
  the primary waypoint autopilot;
* different wind, sensor-noise levels, motor mixing, battery model and its own
  six anomaly implementations;
* its own anomaly-window planner.

It produces the same 28-column telemetry schema so the same feature extractor,
model bundle and streaming detector can be evaluated on it. It is a
cross-simulator check, not a substitute for PX4 SITL / Gazebo or real flight
logs (those are documented as external validation sources).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .config import ANOMALY_KINDS, DT_S
from .dataset import AnomalyRecord, Dataset, MissionRecord
from .missions import MissionPlan, Waypoint
from .telemetry import TELEMETRY_COLUMNS

ALT_SOURCE_NAME = "alt_pure_pursuit_v1"
ALT_SHAPES: tuple[str, ...] = ("figure8", "spiral", "cascade")
GRAVITY = 9.81


def _wrap_rad(angle: float) -> float:
    return (angle + math.pi) % math.tau - math.pi


def _wrap_deg(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


def _smoothstep(value: float) -> float:
    value = min(1.0, max(0.0, value))
    return value * value * (3.0 - 2.0 * value)


def _anomaly_envelope(t: float, start: float, end: float | None, ramp: float) -> float:
    if t < start:
        return 0.0
    if end is not None and t > end:
        return 0.0
    ramp = max(ramp, 1e-3)
    rising = _smoothstep((t - start) / ramp)
    if end is None:
        return rising
    falling = _smoothstep((end - t) / ramp)
    return min(rising, falling)


def _rotate(points: list[tuple[float, float]], angle: float) -> list[tuple[float, float]]:
    co, si = math.cos(angle), math.sin(angle)
    return [(x * co - y * si, x * si + y * co) for x, y in points]


def create_alt_waypoints(shape: str, rng: np.random.Generator) -> tuple[list[Waypoint], float]:
    """Generate unseen trajectory geometry for the independent source."""
    phase = float(rng.uniform(0.0, math.tau))
    if shape == "figure8":
        scale = float(rng.uniform(48.0, 66.0))
        alt_base = float(rng.uniform(27.0, 36.0))
        raw = []
        for index in range(10):
            angle = 0.25 + (math.tau * 0.92) * index / 9.0
            raw.append((scale * math.sin(angle), 0.62 * scale * math.sin(2.0 * angle)))
        raw = _rotate(raw, phase)
        points = [
            Waypoint(
                x_m=float(x) + 20.0,
                y_m=float(y) - 15.0,
                alt_m=float(alt_base + 4.5 * math.sin(0.9 * index)),
            )
            for index, (x, y) in enumerate(raw)
        ]
    elif shape == "spiral":
        turns = float(rng.uniform(1.15, 1.45))
        alt_base = float(rng.uniform(24.0, 30.0))
        raw = []
        count = 11
        for index in range(count):
            fraction = index / (count - 1)
            radius = 20.0 + 54.0 * fraction
            angle = phase + turns * math.tau * fraction
            raw.append((radius * math.cos(angle), radius * math.sin(angle)))
        points = [
            Waypoint(
                x_m=float(x),
                y_m=float(y),
                alt_m=float(alt_base + 15.0 * index / (count - 1)),
            )
            for index, (x, y) in enumerate(raw)
        ]
    elif shape == "cascade":
        alt_base = float(rng.uniform(28.0, 34.0))
        raw = []
        count = 8
        for index in range(count):
            x = 32.0 * index
            y = (34.0 if index % 2 == 0 else -34.0) + float(rng.uniform(-4.0, 4.0))
            raw.append((x, y))
        raw = _rotate(raw, phase * 0.35)
        points = [
            Waypoint(
                x_m=float(x),
                y_m=float(y),
                alt_m=float(alt_base + (6.0 if index % 2 == 0 else -3.0) + 1.5 * math.sin(index)),
            )
            for index, (x, y) in enumerate(raw)
        ]
    else:
        raise ValueError(f"unknown alternate shape {shape!r}")
    cruise = float(rng.uniform(9.2, 12.4))
    return points, cruise


def make_alt_anomaly(kind: str, nominal_duration_s: float, seed: int) -> dict[str, Any]:
    """Independent anomaly planner with its own parameter ranges."""
    if kind not in ANOMALY_KINDS:
        raise ValueError(f"unknown anomaly kind {kind!r}")
    rng = random.Random(int(seed) ^ 0x5A17)
    duration = max(float(nominal_duration_s), 12.0)
    start = round(duration * rng.uniform(0.28, 0.52), 2)

    if kind == "gps_spoofing":
        end = min(start + rng.uniform(6.0, 10.0), duration - 1.0)
        angle = rng.uniform(0.0, math.tau)
        magnitude = rng.uniform(15.0, 26.0)
        return {
            "kind": kind,
            "start_s": start,
            "end_s": end,
            "params": {
                "dx_m": math.cos(angle) * magnitude,
                "dy_m": math.sin(angle) * magnitude,
                "alt_m": rng.uniform(1.8, 3.8) * rng.choice((-1.0, 1.0)),
                "ramp_s": rng.uniform(1.5, 2.5),
            },
        }
    if kind == "gps_jamming":
        end = min(start + rng.uniform(5.0, 8.0), duration - 1.0)
        return {
            "kind": kind,
            "start_s": start,
            "end_s": end,
            "params": {
                "pos_sigma_m": rng.uniform(1.8, 3.0),
                "vel_sigma_mps": rng.uniform(2.2, 4.0),
                "sat_drop": rng.uniform(6.0, 10.0),
                "hdop_add": rng.uniform(3.5, 7.0),
                "ramp_s": rng.uniform(0.4, 0.8),
            },
        }
    if kind == "wind_gust":
        end = min(start + rng.uniform(5.5, 9.0), duration - 1.0)
        angle = rng.uniform(0.0, math.tau)
        magnitude = rng.uniform(6.0, 10.0)
        return {
            "kind": kind,
            "start_s": start,
            "end_s": end,
            "params": {
                "wx_mps": math.cos(angle) * magnitude,
                "wy_mps": math.sin(angle) * magnitude,
                "wz_mps": rng.uniform(0.7, 1.7) * rng.choice((-1.0, 1.0)),
                "ramp_s": rng.uniform(1.0, 1.6),
            },
        }
    if kind == "motor_fault":
        end = min(start + rng.uniform(6.5, 10.0), duration - 1.0)
        return {
            "kind": kind,
            "start_s": start,
            "end_s": end,
            "params": {
                "motor": float(rng.randrange(4)),
                "loss": rng.uniform(0.58, 0.80),
                "yaw_sign": float(rng.choice((-1.0, 1.0))),
                "ramp_s": rng.uniform(0.4, 0.8),
            },
        }
    if kind == "compass_fault":
        end = min(start + rng.uniform(7.0, 11.0), duration - 1.0)
        return {
            "kind": kind,
            "start_s": start,
            "end_s": end,
            "params": {
                "bias_deg": rng.uniform(18.0, 34.0) * rng.choice((-1.0, 1.0)),
                "ramp_s": rng.uniform(1.5, 2.5),
            },
        }
    # waypoint_skip: a discrete event
    end = min(start + 3.0, duration - 0.5)
    return {
        "kind": kind,
        "start_s": start,
        "end_s": end,
        "params": {"skip": 2.0},
    }


@dataclass
class _AltRun:
    rows: list[dict[str, float]]
    true_x: np.ndarray
    true_y: np.ndarray
    true_alt: np.ndarray
    duration_s: float
    completed: bool


def _fly(
    waypoints: list[Waypoint],
    cruise_speed: float,
    mission_seed: int,
    anomaly_spec: dict[str, Any] | None = None,
    dt: float = DT_S,
    max_duration_s: float | None = None,
) -> _AltRun:
    rng = np.random.default_rng((int(mission_seed) ^ 0x0A17) & 0x7FFFFFFF)
    wind_speed = float(rng.uniform(0.7, 2.1))
    wind_dir = float(rng.uniform(0.0, math.tau))
    wind_phase = float(rng.uniform(0.0, math.tau))
    base_wx = math.cos(wind_dir) * wind_speed
    base_wy = math.sin(wind_dir) * wind_speed

    true_x = waypoints[0].x_m
    true_y = waypoints[0].y_m
    true_alt = waypoints[0].alt_m
    heading = math.atan2(waypoints[1].y_m - waypoints[0].y_m, waypoints[1].x_m - waypoints[0].x_m)
    airspeed = cruise_speed
    vz = 0.0
    omega_actual = 0.0
    throttle = 0.52
    battery_pct = 100.0
    wp_idx = 1
    hold_ticks = 0
    completed = False
    skip_done = False
    prev_gvx = airspeed * math.cos(heading) + base_wx
    prev_gvy = airspeed * math.sin(heading) + base_wy
    prev_vz = 0.0
    prev_bias_x = 0.0
    prev_bias_y = 0.0
    true_xs: list[float] = []
    true_ys: list[float] = []
    true_alts: list[float] = []
    rows: list[dict[str, float]] = []

    kind = None if anomaly_spec is None else str(anomaly_spec["kind"])
    params: dict[str, float] = {} if anomaly_spec is None else dict(anomaly_spec["params"])
    anomaly_start = None if anomaly_spec is None else float(anomaly_spec["start_s"])
    anomaly_end = None if anomaly_spec is None else float(anomaly_spec["end_s"])

    t = 0.0
    tick = 0
    max_duration = 420.0 if max_duration_s is None else float(max_duration_s)

    while t <= max_duration + 1e-9:
        spoof_env = 0.0
        jam_env = 0.0
        wind_env = 0.0
        motor_env = 0.0
        compass_env = 0.0
        if kind is not None:
            env = _anomaly_envelope(t, anomaly_start or 0.0, anomaly_end, float(params.get("ramp_s", 1.0)))
            if kind == "gps_spoofing":
                spoof_env = env
            elif kind == "gps_jamming":
                jam_env = env
            elif kind == "wind_gust":
                wind_env = env
            elif kind == "motor_fault":
                motor_env = env
            elif kind == "compass_fault":
                compass_env = env
            elif kind == "waypoint_skip" and t >= (anomaly_start or 0.0) and not skip_done:
                wp_idx = min(wp_idx + int(params.get("skip", 2.0)), len(waypoints) - 1)
                skip_done = True

        # --- GPS / compass anomalies --------------------------------------
        bias_x = params.get("dx_m", 0.0) * spoof_env
        bias_y = params.get("dy_m", 0.0) * spoof_env
        bias_alt = params.get("alt_m", 0.0) * spoof_env
        bias_deg = params.get("bias_deg", 0.0) * compass_env
        compass_bias_rad = math.radians(bias_deg)

        gps_pos_sigma = 0.24
        gps_vel_sigma = 0.26
        gps_alt_sigma = 0.34
        gps_noise_x = float(rng.normal(0.0, gps_pos_sigma))
        gps_noise_y = float(rng.normal(0.0, gps_pos_sigma))
        gps_noise_alt = float(rng.normal(0.0, gps_alt_sigma))
        gps_noise_vx = float(rng.normal(0.0, gps_vel_sigma))
        gps_noise_vy = float(rng.normal(0.0, gps_vel_sigma))
        jam_pos_x = float(rng.normal(0.0, params.get("pos_sigma_m", 0.0) * jam_env)) if jam_env > 0 else 0.0
        jam_pos_y = float(rng.normal(0.0, params.get("pos_sigma_m", 0.0) * jam_env)) if jam_env > 0 else 0.0
        jam_pos_alt = float(rng.normal(0.0, 0.9 * params.get("pos_sigma_m", 0.0) * jam_env)) if jam_env > 0 else 0.0
        jam_vel_x = float(rng.normal(0.0, params.get("vel_sigma_mps", 0.0))) if jam_env > 0 else 0.0
        jam_vel_y = float(rng.normal(0.0, params.get("vel_sigma_mps", 0.0))) if jam_env > 0 else 0.0
        jam_vel_x *= jam_env
        jam_vel_y *= jam_env

        reported_x = true_x + bias_x + gps_noise_x + jam_pos_x
        reported_y = true_y + bias_y + gps_noise_y + jam_pos_y
        reported_alt = true_alt + bias_alt + gps_noise_alt + jam_pos_alt

        # --- pure-pursuit controller (uses reported sensors + compass) ----
        target = waypoints[wp_idx]
        for _ in range(2):
            target = waypoints[wp_idx]
            dist_to_target = math.hypot(target.x_m - reported_x, target.y_m - reported_y)
            if dist_to_target <= 6.5 and wp_idx < len(waypoints) - 1:
                wp_idx += 1
            else:
                break
        target = waypoints[wp_idx]
        bearing = math.atan2(target.y_m - reported_y, target.x_m - reported_x)
        heading_measured = heading + compass_bias_rad
        err = _wrap_rad(bearing - heading_measured)
        omega_cmd = float(np.clip(1.15 * err, -0.55, 0.55))
        omega_actual += (omega_cmd - omega_actual) * min(1.0, dt / 0.28)

        loss_eff = params.get("loss", 0.0) * motor_env if kind == "motor_fault" else 0.0
        fault_sign = params.get("yaw_sign", 1.0)
        if kind == "motor_fault":
            omega_actual += fault_sign * 0.20 * loss_eff

        # --- speed, wind and altitude control ------------------------------
        airspeed += float(np.clip((cruise_speed - airspeed) * 0.85, -2.0, 2.0)) * dt
        airspeed = float(np.clip(airspeed, 5.0, 15.0))
        wx = base_wx * (1.0 + 0.16 * math.sin(0.28 * t + wind_phase))
        wy = base_wy * (1.0 + 0.16 * math.cos(0.24 * t + wind_phase * 1.2))
        wx += params.get("wx_mps", 0.0) * wind_env
        wy += params.get("wy_mps", 0.0) * wind_env
        gvx = airspeed * math.cos(heading) + wx
        gvy = airspeed * math.sin(heading) + wy

        alt_error = target.alt_m - reported_alt
        vz_cmd = float(np.clip(0.55 * alt_error, -2.2, 2.2))
        vz_cmd_eff = vz_cmd * (1.0 - 0.18 * loss_eff) - 0.70 * loss_eff
        vz += float(np.clip((vz_cmd_eff - vz) * 1.4, -1.6, 1.6)) * dt
        vz = float(np.clip(vz, -3.8, 3.8))
        wz_gust = params.get("wz_mps", 0.0) * wind_env

        # --- true acceleration ---------------------------------------------
        ax_true = float(np.clip((gvx - prev_gvx) / dt, -3.5, 3.5))
        ay_true = float(np.clip((gvy - prev_gvy) / dt, -3.5, 3.5))
        az_true = float(np.clip((vz - prev_vz) / dt, -4.0, 4.0))

        # --- sensors --------------------------------------------------------
        accel_noise = rng.normal(0.0, 0.22, size=3)
        fault_shake = loss_eff * 0.55
        accel_x = ax_true + float(accel_noise[0]) + fault_shake * math.sin(1.7 * t)
        accel_y = ay_true + float(accel_noise[1]) + fault_sign * fault_shake * math.cos(1.3 * t)
        accel_z = az_true + float(accel_noise[2]) + 0.3 * loss_eff

        heading_meas = _wrap_deg(math.degrees(heading) + bias_deg + float(rng.normal(0.0, 0.46)))
        gyro_z = math.degrees(omega_actual) + float(rng.normal(0.0, 0.7))
        baro_alt = true_alt + float(rng.normal(0.0, 0.30))
        roll = (
            math.degrees(math.atan2(airspeed * omega_actual, GRAVITY))
            + float(rng.normal(0.0, 0.55))
            - fault_sign * 6.5 * loss_eff
        )
        pitch = (
            -math.degrees(math.atan2(ax_true, GRAVITY))
            + float(rng.normal(0.0, 0.5))
        )
        airspeed_meas = airspeed + float(rng.normal(0.0, 0.30))
        sats = float(np.clip(round(11.8 + float(rng.normal(0.0, 0.75)) - params.get("sat_drop", 0.0) * jam_env), 0.0, 16.0))
        hdop = float(max(0.65, 1.10 + float(rng.normal(0.0, 0.08)) + params.get("hdop_add", 0.0) * jam_env))

        delta_bx = (bias_x - prev_bias_x) / dt
        delta_by = (bias_y - prev_bias_y) / dt
        vx_rep = gvx + delta_bx + gps_noise_vx + jam_vel_x
        vy_rep = gvy + delta_by + gps_noise_vy + jam_vel_y
        vz_rep = vz + wz_gust + float(rng.normal(0.0, 0.15))

        throttle_target = (
            0.52
            + 0.10 * float(np.clip(vz / 2.4, -1.0, 1.0))
            + 0.08 * float(np.clip(omega_actual / 0.55, -1.0, 1.0))
            + 0.34 * loss_eff
        )
        throttle += (throttle_target - throttle) * min(1.0, 3.2 * dt)
        turn = float(np.clip(omega_actual / 0.55, -1.0, 1.0))
        motor_noise = rng.normal(0.0, 0.012, size=4)
        motors = np.clip(
            np.array(
                [
                    throttle + 0.10 * turn,
                    throttle - 0.10 * turn,
                    throttle - 0.10 * turn,
                    throttle + 0.10 * turn,
                ]
            )
            + motor_noise,
            0.02,
            1.0,
        )
        if loss_eff > 0.0:
            faulty = int(params.get("motor", 0)) % 4
            motors[faulty] = float(np.clip(motors[faulty] * (1.0 - 0.82 * loss_eff), 0.02, 1.0))
        battery_pct = max(0.0, battery_pct - dt * (0.24 + 0.15 * throttle))
        battery_v = 16.8 - 0.055 * (100.0 - battery_pct) - 1.1 * (throttle - 0.52) + float(rng.normal(0.0, 0.03))

        row: dict[str, float] = {
            "t_s": t,
            "x_m": reported_x,
            "y_m": reported_y,
            "alt_m": reported_alt,
            "vx_mps": vx_rep,
            "vy_mps": vy_rep,
            "vz_mps": vz_rep,
            "heading_deg": heading_meas,
            "roll_deg": roll,
            "pitch_deg": pitch,
            "airspeed_mps": airspeed_meas,
            "gyro_z_dps": gyro_z,
            "accel_x_mps2": accel_x,
            "accel_y_mps2": accel_y,
            "accel_z_mps2": accel_z,
            "baro_alt_m": baro_alt,
            "gps_sats": sats,
            "gps_hdop": hdop,
            "motor_1": float(motors[0]),
            "motor_2": float(motors[1]),
            "motor_3": float(motors[2]),
            "motor_4": float(motors[3]),
            "battery_pct": battery_pct,
            "battery_v": battery_v,
            "wp_index": float(min(wp_idx, len(waypoints) - 1)),
            "wp_x_m": target.x_m,
            "wp_y_m": target.y_m,
            "wp_alt_m": target.alt_m,
        }
        if len(row) != len(TELEMETRY_COLUMNS):
            raise AssertionError("alternate telemetry column mismatch")
        rows.append(row)
        true_xs.append(true_x)
        true_ys.append(true_y)
        true_alts.append(true_alt)

        # --- propagate ------------------------------------------------------
        prev_bias_x, prev_bias_y = bias_x, bias_y
        prev_gvx, prev_gvy, prev_vz = gvx, gvy, vz
        heading = _wrap_rad(heading + omega_actual * dt)
        true_x += gvx * dt
        true_y += gvy * dt
        true_alt = max(0.0, true_alt + (vz + wz_gust) * dt)

        if wp_idx >= len(waypoints) - 1:
            remaining = math.hypot(waypoints[-1].x_m - true_x, waypoints[-1].y_m - true_y)
            if remaining <= 4.0 and abs(waypoints[-1].alt_m - true_alt) <= 2.5:
                if hold_ticks <= 0:
                    hold_ticks = max(1, int(round(0.8 / dt)))
                hold_ticks -= 1
                if hold_ticks <= 0:
                    completed = True
        if completed:
            break

        t += dt
        tick += 1

    duration = float(rows[-1]["t_s"]) if rows else 0.0
    return _AltRun(
        rows=rows,
        true_x=np.asarray(true_xs, dtype=float),
        true_y=np.asarray(true_ys, dtype=float),
        true_alt=np.asarray(true_alts, dtype=float),
        duration_s=duration,
        completed=completed,
    )


@dataclass
class AlternateMissionBundle:
    """An alternate-source mission plus the simulator's physical true trajectory."""

    record: MissionRecord
    true_x_m: np.ndarray
    true_y_m: np.ndarray
    true_alt_m: np.ndarray

    @property
    def true_positions(self) -> list[tuple[float, float, float]]:
        return [
            (float(x), float(y), float(z))
            for x, y, z in zip(self.true_x_m, self.true_y_m, self.true_alt_m)
        ]


def generate_alternate_mission_bundle(
    shape: str,
    anomaly_kind: str | None,
    mission_seed: int,
    mission_id: str,
    split: str = "test",
    dt_s: float = DT_S,
) -> AlternateMissionBundle:
    """Generate an alternate-source mission and expose physical truth for the digital twin."""
    rng = np.random.default_rng((int(mission_seed) ^ 0x7A11) & 0x7FFFFFFF)
    waypoints, cruise = create_alt_waypoints(shape, rng)
    nominal = _fly(waypoints, cruise, mission_seed, anomaly_spec=None, dt=dt_s)
    anomaly_record: AnomalyRecord | None = None
    if anomaly_kind is not None:
        spec = make_alt_anomaly(anomaly_kind, nominal.duration_s, mission_seed + 7919)
        max_duration = nominal.duration_s + 35.0
        flight = _fly(
            waypoints,
            cruise,
            mission_seed,
            anomaly_spec=spec,
            dt=dt_s,
            max_duration_s=max_duration,
        )
        anomaly_record = AnomalyRecord(
            kind=str(spec["kind"]),
            start_s=float(spec["start_s"]),
            end_s=min(float(spec["end_s"]), float(flight.duration_s)),
            params={key: float(value) for key, value in spec["params"].items()},
        )
    else:
        flight = nominal
    plan = MissionPlan(
        mission_id=mission_id,
        kind=shape,
        seed=int(mission_seed),
        waypoints=waypoints,
        cruise_speed_mps=cruise,
    )
    record = MissionRecord(
        mission_id=mission_id,
        plan=plan,
        anomaly=anomaly_record,
        rows=flight.rows,
        split=split,
        duration_s=flight.duration_s,
        completed=True,
    )
    return AlternateMissionBundle(
        record=record,
        true_x_m=flight.true_x,
        true_y_m=flight.true_y,
        true_alt_m=flight.true_alt,
    )


def generate_alternate_mission(
    shape: str,
    anomaly_kind: str | None,
    mission_seed: int,
    mission_id: str,
    split: str = "test",
    dt_s: float = DT_S,
) -> MissionRecord:
    return generate_alternate_mission_bundle(
        shape=shape,
        anomaly_kind=anomaly_kind,
        mission_seed=mission_seed,
        mission_id=mission_id,
        split=split,
        dt_s=dt_s,
    ).record


def generate_alternate_dataset(
    seed: int = 20261220,
    normal_per_shape: int = 4,
    anomaly_per_class: int = 4,
) -> Dataset:
    """Build an independent-source dataset in memory (all missions in ``test``)."""
    if normal_per_shape < 1 or anomaly_per_class < 1:
        raise ValueError("normal_per_shape and anomaly_per_class must be at least 1")
    missions: list[MissionRecord] = []
    for shape_index, shape in enumerate(ALT_SHAPES):
        for index in range(normal_per_shape):
            mission_seed = (int(seed) * 131 + shape_index * 1009 + index * 37 + 11) % (2**31 - 1)
            mission_id = f"alt{len(missions):03d}-normal-{shape}"
            missions.append(
                generate_alternate_mission(
                    shape,
                    None,
                    mission_seed,
                    mission_id,
                    split="test",
                )
            )
    for anomaly_index, anomaly_kind in enumerate(ANOMALY_KINDS):
        for index in range(anomaly_per_class):
            shape = ALT_SHAPES[(anomaly_index + index) % len(ALT_SHAPES)]
            mission_seed = (
                int(seed) * 131 + 50_000 + anomaly_index * 2011 + index * 53 + 7
            ) % (2**31 - 1)
            mission_id = f"alt{len(missions):03d}-{anomaly_kind}-{shape}"
            missions.append(
                generate_alternate_mission(
                    shape,
                    anomaly_kind,
                    mission_seed,
                    mission_id,
                    split="test",
                )
            )
    manifest: dict[str, object] = {
        "format": "offcourse-alt-dataset-v1",
        "source": ALT_SOURCE_NAME,
        "seed": int(seed),
        "split": {"train": 0, "test": len(missions)},
        "mission_kinds": list(ALT_SHAPES),
        "anomaly_kinds": list(ANOMALY_KINDS),
        "missions": [],
    }
    return Dataset(root=Path("."), manifest=manifest, missions=missions)
