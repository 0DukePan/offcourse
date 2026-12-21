"""UAV flight simulator with autopilot, sensors and injectable anomalies.

The model is deliberately a *behavioural* simulator, not a 6-DOF rigid-body
model: a kinematic airframe follows waypoints through a bank-limited autopilot,
while GPS, barometer, compass, IMU, motors and battery are simulated on top.
That is enough to produce realistic telemetry signatures for every anomaly class
and fast enough to generate a labelled dataset on a laptop in seconds.

The autopilot navigates with the reported (possibly degraded) position and
compass heading, so sensor anomalies actually affect the flown trajectory
instead of being cosmetic columns.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .anomalies import AnomalySpec
from .config import SimConfig
from .missions import MissionPlan
from .telemetry import TELEMETRY_COLUMNS

GRAVITY = 9.81


def wrap_rad(angle: float) -> float:
    return (angle + math.pi) % math.tau - math.pi


def wrap_deg(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


def smoothstep(value: float) -> float:
    value = min(1.0, max(0.0, value))
    return value * value * (3.0 - 2.0 * value)


def envelope(t: float, start: float, end: float | None, ramp: float) -> float:
    """Smooth 0→1→0 window used by transient anomalies."""
    if t < start:
        return 0.0
    if end is not None and t > end:
        return 0.0
    ramp = max(ramp, 1e-3)
    rising = smoothstep((t - start) / ramp)
    if end is None:
        return rising
    falling = smoothstep((end - t) / ramp)
    return min(rising, falling)


@dataclass
class SimulationResult:
    mission: MissionPlan
    anomaly: AnomalySpec | None
    anomaly_start_s: float | None
    anomaly_end_s: float | None
    rows: list[dict[str, float]]
    true_x_m: np.ndarray
    true_y_m: np.ndarray
    true_alt_m: np.ndarray
    completed: bool

    @property
    def duration_s(self) -> float:
        return float(self.rows[-1]["t_s"]) if self.rows else 0.0


def simulate_mission(
    mission: MissionPlan,
    anomaly: AnomalySpec | None = None,
    config: SimConfig | None = None,
    max_duration_s: float | None = None,
) -> SimulationResult:
    """Simulate one mission, optionally with one injected anomaly."""
    cfg = config or SimConfig()
    dt = cfg.dt_s
    waypoints = mission.waypoints
    if len(waypoints) < 2:
        raise ValueError("a mission needs at least two waypoints")

    # Mission-level constants drawn once, in a fixed order, so the same seed
    # always produces the same flight.
    rng = np.random.default_rng(int(mission.seed) & 0xFFFFFFFF)
    wind_speed = float(rng.uniform(0.5, 2.0))
    wind_dir = float(rng.uniform(0.0, math.tau))
    wind_phase = float(rng.uniform(0.0, math.tau))
    base_wx = math.cos(wind_dir) * wind_speed
    base_wy = math.sin(wind_dir) * wind_speed
    wind_turbulence = float(rng.uniform(0.10, 0.20))

    # True state.
    true_x = waypoints[0].x_m
    true_y = waypoints[0].y_m
    true_alt = waypoints[0].alt_m
    heading = math.atan2(
        waypoints[1].y_m - waypoints[0].y_m,
        waypoints[1].x_m - waypoints[0].x_m,
    )
    airspeed = mission.cruise_speed_mps
    vz = 0.0
    wp_idx = 1
    completed = False
    hold_ticks = 0
    battery_pct = 100.0
    wp_skip_done = False

    # Previous values used for finite-difference acceleration and to keep the
    # report's artificial horizon responding smoothly.
    def base_wind_at(t: float) -> tuple[float, float]:
        wx = base_wx * (1.0 + wind_turbulence * math.sin(0.31 * t + wind_phase))
        wy = base_wy * (1.0 + wind_turbulence * math.cos(0.27 * t + wind_phase * 1.3))
        return wx, wy

    wx0, wy0 = base_wind_at(0.0)
    prev_gvx = airspeed * math.cos(heading) + wx0
    prev_gvy = airspeed * math.sin(heading) + wy0
    prev_gvz = 0.0
    prev_bias_x = 0.0
    prev_bias_y = 0.0
    prev_bias_alt = 0.0
    throttle_smooth = 0.55
    last_motors = [0.55, 0.55, 0.55, 0.55]

    kind = anomaly.kind if anomaly is not None else None
    params = anomaly.params if anomaly is not None else {}
    a_start = anomaly.start_s if anomaly is not None else 0.0
    a_end = anomaly.end_s if anomaly is not None else None

    limit_s = float(max_duration_s) if max_duration_s is not None else 180.0

    rows: list[dict[str, float]] = []
    tx_hist: list[float] = []
    ty_hist: list[float] = []
    ta_hist: list[float] = []

    tick = 0
    t = 0.0
    while t <= limit_s + 1e-9:
        # --- anomaly drivers at this instant --------------------------------
        spoof_env = 0.0
        if kind == "gps_spoofing" and anomaly is not None:
            spoof_env = envelope(t, a_start, a_end, params.get("ramp_s", 2.0))
        bias_x = params.get("dx_m", 0.0) * spoof_env
        bias_y = params.get("dy_m", 0.0) * spoof_env
        bias_alt = params.get("alt_m", 0.0) * spoof_env

        jam_env = 0.0
        if kind == "gps_jamming" and anomaly is not None:
            jam_env = envelope(t, a_start, a_end, params.get("ramp_s", 0.6))

        gust_env = 0.0
        if kind == "wind_gust" and anomaly is not None:
            gust_env = envelope(t, a_start, a_end, params.get("ramp_s", 1.2))
        gust_wx = params.get("wx_mps", 0.0) * gust_env
        gust_wy = params.get("wy_mps", 0.0) * gust_env
        gust_wz = params.get("wz_mps", 0.0) * gust_env

        compass_bias_deg = 0.0
        if kind == "compass_fault" and anomaly is not None:
            compass_bias_deg = params.get("bias_deg", 0.0) * envelope(
                t, a_start, a_end, params.get("ramp_s", 1.6)
            )

        loss_eff = 0.0
        if kind == "motor_fault" and anomaly is not None:
            loss_eff = params.get("loss", 0.0) * envelope(
                t, a_start, a_end, params.get("ramp_s", 0.6)
            )
        fault_sign = params.get("yaw_sign", 1.0)

        # Waypoint-skip is an event, not a window: the mission item index jumps.
        if (
            kind == "waypoint_skip"
            and anomaly is not None
            and not wp_skip_done
            and t >= a_start
        ):
            skip = max(1, int(round(params.get("skip", 2.0))))
            wp_idx = min(wp_idx + skip, len(waypoints) - 1)
            wp_skip_done = True

        # --- true airframe velocity at t ------------------------------------
        wx, wy = base_wind_at(t)
        wind_x = wx + gust_wx
        wind_y = wy + gust_wy
        wind_z = gust_wz
        gvx = airspeed * math.cos(heading) + wind_x
        gvy = airspeed * math.sin(heading) + wind_y
        gvz = vz + wind_z

        accel_x_true = (gvx - prev_gvx) / dt if tick > 0 else 0.0
        accel_y_true = (gvy - prev_gvy) / dt if tick > 0 else 0.0
        accel_z_true = (gvz - prev_gvz) / dt if tick > 0 else 0.0

        # --- sensor noise ----------------------------------------------------
        gps_nx = float(rng.normal(0.0, cfg.gps_pos_sigma_m))
        gps_ny = float(rng.normal(0.0, cfg.gps_pos_sigma_m))
        gps_nz = float(rng.normal(0.0, cfg.gps_alt_sigma_m))
        gps_vnx = float(rng.normal(0.0, cfg.gps_vel_sigma_mps))
        gps_vny = float(rng.normal(0.0, cfg.gps_vel_sigma_mps))
        gps_vnz = float(rng.normal(0.0, cfg.gps_vel_sigma_mps))
        baro_noise = float(rng.normal(0.0, cfg.baro_alt_sigma_m))
        heading_noise = float(rng.normal(0.0, cfg.heading_sigma_deg))
        roll_noise = float(rng.normal(0.0, cfg.attitude_sigma_deg))
        pitch_noise = float(rng.normal(0.0, cfg.attitude_sigma_deg))
        gyro_noise = float(rng.normal(0.0, cfg.gyro_sigma_dps))
        accel_noise = rng.normal(0.0, cfg.accel_sigma_mps2, 3)
        motor_noise = rng.normal(0.0, 0.012, 4)
        volts_noise = float(rng.normal(0.0, 0.02))
        airspeed_noise = float(rng.normal(0.0, 0.08))

        jam_nx = jam_ny = jam_nz = 0.0
        jam_vx = jam_vy = jam_vz = 0.0
        if jam_env > 0.0:
            jam_nx = float(rng.normal(0.0, params.get("pos_sigma_m", 2.0))) * jam_env
            jam_ny = float(rng.normal(0.0, params.get("pos_sigma_m", 2.0))) * jam_env
            jam_nz = float(rng.normal(0.0, params.get("pos_sigma_m", 2.0) * 0.6)) * jam_env
            jam_vx = float(rng.normal(0.0, params.get("vel_sigma_mps", 2.5))) * jam_env
            jam_vy = float(rng.normal(0.0, params.get("vel_sigma_mps", 2.5))) * jam_env
            jam_vz = float(rng.normal(0.0, params.get("vel_sigma_mps", 2.5) * 0.5)) * jam_env

        # Spoof velocity is the derivative of the bias envelope.
        spoof_dx = (bias_x - prev_bias_x) / dt if tick > 0 else 0.0
        spoof_dy = (bias_y - prev_bias_y) / dt if tick > 0 else 0.0
        spoof_dalt = (bias_alt - prev_bias_alt) / dt if tick > 0 else 0.0

        # Ignore the first tick's derivative spike if an anomaly somehow starts at 0.
        if tick == 0:
            spoof_dx = spoof_dy = spoof_dalt = 0.0

        x_rep = true_x + gps_nx + bias_x + jam_nx
        y_rep = true_y + gps_ny + bias_y + jam_ny
        alt_rep = true_alt + gps_nz + bias_alt + jam_nz

        vx_rep = gvx + gps_vnx + spoof_dx + jam_vx
        vy_rep = gvy + gps_vny + spoof_dy + jam_vy
        vz_rep = gvz + gps_vnz + spoof_dalt + jam_vz

        # --- autopilot navigation uses the degraded sensors ------------------
        if not completed:
            target = waypoints[wp_idx]
            dist_to_wp = math.hypot(target.x_m - x_rep, target.y_m - y_rep)
            if (
                dist_to_wp <= cfg.wp_radius_m
                and abs(target.alt_m - alt_rep) <= cfg.alt_tolerance_m
            ):
                if wp_idx + 1 >= len(waypoints):
                    completed = True
                    hold_ticks = int(round(cfg.hold_s / dt))
                else:
                    wp_idx += 1
                    target = waypoints[wp_idx]
        target = waypoints[min(wp_idx, len(waypoints) - 1)]

        compass_heading = heading + math.radians(compass_bias_deg + heading_noise)
        if completed:
            omega_cmd = 0.0
            a_trim = float(
                np.clip((0.0 - airspeed) * 1.4, -cfg.max_horizontal_accel_mps2, cfg.max_horizontal_accel_mps2)
            )
            vz_des = 0.0
            dist_to_wp = math.hypot(target.x_m - x_rep, target.y_m - y_rep)
        else:
            dx = target.x_m - x_rep
            dy = target.y_m - y_rep
            dist_to_wp = math.hypot(dx, dy)
            desired_heading = math.atan2(dy, dx)
            heading_error = wrap_rad(desired_heading - compass_heading)
            omega_cmd = float(np.clip(1.5 * heading_error, -cfg.max_turn_rate_rad_s, cfg.max_turn_rate_rad_s))
            slowdown = float(np.clip(dist_to_wp / 9.0, 0.45, 1.0))
            desired_speed = (
                mission.cruise_speed_mps
                * slowdown
                * float(np.clip(math.cos(heading_error), 0.5, 1.0))
            )
            a_trim = float(
                np.clip(
                    (desired_speed - airspeed) * 1.2,
                    -cfg.max_horizontal_accel_mps2,
                    cfg.max_horizontal_accel_mps2,
                )
            )
            alt_err = target.alt_m - alt_rep
            vz_des = float(np.clip(0.7 * alt_err, -cfg.max_vertical_speed_mps, cfg.max_vertical_speed_mps))

        yaw_disturbance = fault_sign * 0.30 * loss_eff if loss_eff > 0.0 else 0.0
        omega_actual = omega_cmd + yaw_disturbance
        vz_target_eff = vz_des * (1.0 - 0.18 * loss_eff) - 0.95 * loss_eff

        # Motors: differential turning plus extra collective when a motor is
        # weak. The weak motor's effective output is visibly lower than the rest.
        throttle_target = (
            0.55
            + 0.11 * float(np.clip(vz_des / cfg.max_vertical_speed_mps, -1.0, 1.0))
            + 0.05 * float(np.clip(a_trim / cfg.max_horizontal_accel_mps2, -1.0, 1.0))
            + 0.42 * loss_eff
        )
        throttle_smooth += (throttle_target - throttle_smooth) * min(1.0, 3.0 * dt)
        turn_cmd = float(np.clip(omega_cmd / cfg.max_turn_rate_rad_s, -1.0, 1.0))
        base_motors = np.array(
            [
                throttle_smooth + 0.12 * turn_cmd,
                throttle_smooth - 0.12 * turn_cmd,
                throttle_smooth - 0.12 * turn_cmd,
                throttle_smooth + 0.12 * turn_cmd,
            ]
        )
        motors = np.clip(base_motors + motor_noise, 0.02, 1.0)
        if loss_eff > 0.0:
            fault_motor = int(params.get("motor", 0)) % 4
            motors[fault_motor] = float(np.clip(motors[fault_motor] * (1.0 - 0.90 * loss_eff), 0.02, 1.0))

        # --- attitude, gyro, battery -----------------------------------------
        roll_deg = roll_noise + math.degrees(math.atan2(airspeed * omega_actual, GRAVITY)) - fault_sign * 7.0 * loss_eff
        pitch_deg = pitch_noise - math.degrees(math.atan2(a_trim, GRAVITY))
        gyro_z_dps = math.degrees(omega_actual) + gyro_noise

        sats_base = 12.0 + float(rng.normal(0.0, 0.65))
        hdop_base = 1.05 + float(rng.normal(0.0, 0.07))
        gps_sats = float(np.clip(round(sats_base - params.get("sat_drop", 0.0) * jam_env), 0.0, 16.0))
        gps_hdop = float(max(0.6, hdop_base + params.get("hdop_add", 0.0) * jam_env))

        battery_pct = max(0.0, battery_pct - dt * (0.22 + 0.16 * throttle_smooth))
        battery_v = 16.8 - 0.060 * (100.0 - battery_pct) - 1.15 * (throttle_smooth - 0.55) + volts_noise

        row: dict[str, float] = {
            "t_s": t,
            "x_m": x_rep,
            "y_m": y_rep,
            "alt_m": alt_rep,
            "vx_mps": vx_rep,
            "vy_mps": vy_rep,
            "vz_mps": vz_rep,
            "heading_deg": wrap_deg(math.degrees(heading) + compass_bias_deg + heading_noise),
            "roll_deg": roll_deg,
            "pitch_deg": pitch_deg,
            "airspeed_mps": airspeed + airspeed_noise,
            "gyro_z_dps": gyro_z_dps,
            "accel_x_mps2": accel_x_true + float(accel_noise[0]),
            "accel_y_mps2": accel_y_true + float(accel_noise[1]),
            "accel_z_mps2": accel_z_true + float(accel_noise[2]),
            "baro_alt_m": true_alt + baro_noise,
            "gps_sats": gps_sats,
            "gps_hdop": gps_hdop,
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
        # Sanity: every schema column must exist exactly once.
        if len(row) != len(TELEMETRY_COLUMNS):
            raise AssertionError("telemetry row column mismatch")
        rows.append(row)
        tx_hist.append(true_x)
        ty_hist.append(true_y)
        ta_hist.append(true_alt)

        # --- propagate the state one tick -------------------------------
        heading = wrap_rad(heading + omega_actual * dt)
        airspeed = max(0.0, airspeed + a_trim * dt)
        vz_accel = float(
            np.clip((vz_target_eff - vz) * 1.8, -cfg.max_vertical_accel_mps2, cfg.max_vertical_accel_mps2)
        )
        vz = float(np.clip(vz + vz_accel * dt, -4.0, 4.0))
        true_x += gvx * dt
        true_y += gvy * dt
        true_alt = max(0.0, true_alt + gvz * dt)

        prev_gvx, prev_gvy, prev_gvz = gvx, gvy, gvz
        prev_bias_x, prev_bias_y, prev_bias_alt = bias_x, bias_y, bias_alt
        last_motors = [float(m) for m in motors]

        if completed:
            if hold_ticks <= 0:
                break
            hold_ticks -= 1

        t += dt
        tick += 1

    duration = float(rows[-1]["t_s"]) if rows else 0.0
    anomaly_end_s: float | None = None
    if anomaly is not None:
        if anomaly.end_s is None:
            anomaly_end_s = duration
        else:
            anomaly_end_s = min(float(anomaly.end_s), duration)

    return SimulationResult(
        mission=mission,
        anomaly=anomaly,
        anomaly_start_s=None if anomaly is None else float(anomaly.start_s),
        anomaly_end_s=anomaly_end_s,
        rows=rows,
        true_x_m=np.asarray(tx_hist, dtype=float),
        true_y_m=np.asarray(ty_hist, dtype=float),
        true_alt_m=np.asarray(ta_hist, dtype=float),
        completed=completed,
    )
