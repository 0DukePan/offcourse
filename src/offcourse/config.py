"""Shared constants and configuration for the simulator, dataset and models."""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_SEED = 20261220

NORMAL = "normal"
MISSION_KINDS: tuple[str, ...] = (
    "survey",
    "corridor",
    "perimeter",
    "delivery",
    "orbit",
)
ANOMALY_KINDS: tuple[str, ...] = (
    "gps_spoofing",
    "gps_jamming",
    "wind_gust",
    "motor_fault",
    "compass_fault",
    "waypoint_skip",
)
ALL_LABELS: tuple[str, ...] = (NORMAL, *ANOMALY_KINDS)

# Window geometry used by the detector. At 5 Hz a 24-tick window is 4.8 s and a
# 6-tick stride is 1.2 s. These values are stored in every model bundle so a
# saved model always reads telemetry with the geometry it was trained on.
DT_S = 0.2
WINDOW_TICKS = 24
WINDOW_STRIDE = 6

# Dataset defaults: 10 normal missions per mission kind (50) and 10 missions per
# anomaly class (60) = 110 missions before the train/test split.
DEFAULT_NORMAL_PER_KIND = 10
DEFAULT_ANOMALY_PER_CLASS = 10


@dataclass(frozen=True)
class SimConfig:
    """Tunable physical and sensor limits of the simulated UAV."""

    dt_s: float = DT_S
    wp_radius_m: float = 5.0
    alt_tolerance_m: float = 2.5
    hold_s: float = 1.2
    grace_after_anomaly_s: float = 45.0
    min_duration_s: float = 18.0

    # Kinematic limits.
    max_turn_rate_rad_s: float = 0.55
    max_horizontal_accel_mps2: float = 2.0
    max_vertical_speed_mps: float = 2.4
    max_vertical_accel_mps2: float = 1.5

    # Sensor noise (1 sigma).
    gps_pos_sigma_m: float = 0.15
    gps_vel_sigma_mps: float = 0.20
    gps_alt_sigma_m: float = 0.30
    baro_alt_sigma_m: float = 0.25
    heading_sigma_deg: float = 0.35
    attitude_sigma_deg: float = 0.4
    gyro_sigma_dps: float = 0.6
    accel_sigma_mps2: float = 0.2
