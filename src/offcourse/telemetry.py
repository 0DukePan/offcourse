"""Telemetry schema and CSV I/O.

The columns here are the onboard view of the flight: what a flight controller
or companion computer could log without access to simulator ground truth. The
detector never reads hidden truth columns; labels live in the dataset manifest.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np

# Explicit units in every column name. Order is the CSV header order.
TELEMETRY_COLUMNS: tuple[str, ...] = (
    "t_s",
    "x_m",
    "y_m",
    "alt_m",
    "vx_mps",
    "vy_mps",
    "vz_mps",
    "heading_deg",
    "roll_deg",
    "pitch_deg",
    "airspeed_mps",
    "gyro_z_dps",
    "accel_x_mps2",
    "accel_y_mps2",
    "accel_z_mps2",
    "baro_alt_m",
    "gps_sats",
    "gps_hdop",
    "motor_1",
    "motor_2",
    "motor_3",
    "motor_4",
    "battery_pct",
    "battery_v",
    "wp_index",
    "wp_x_m",
    "wp_y_m",
    "wp_alt_m",
)

COLUMN_UNITS: dict[str, str] = {
    "t_s": "elapsed mission time, seconds",
    "x_m": "reported east position, metres",
    "y_m": "reported north position, metres",
    "alt_m": "reported altitude, metres",
    "vx_mps": "reported east velocity, m/s",
    "vy_mps": "reported north velocity, m/s",
    "vz_mps": "reported vertical velocity, m/s",
    "heading_deg": "compass heading, degrees",
    "roll_deg": "roll attitude, degrees",
    "pitch_deg": "pitch attitude, degrees",
    "airspeed_mps": "airspeed, m/s",
    "gyro_z_dps": "yaw gyro rate, degrees/s",
    "accel_x_mps2": "IMU east acceleration, m/s^2",
    "accel_y_mps2": "IMU north acceleration, m/s^2",
    "accel_z_mps2": "IMU vertical acceleration, m/s^2",
    "baro_alt_m": "barometric altitude, metres",
    "gps_sats": "GPS satellites used",
    "gps_hdop": "GPS horizontal dilution of precision",
    "motor_1": "motor 1 output, 0..1",
    "motor_2": "motor 2 output, 0..1",
    "motor_3": "motor 3 output, 0..1",
    "motor_4": "motor 4 output, 0..1",
    "battery_pct": "battery state of charge, percent",
    "battery_v": "battery voltage, volts",
    "wp_index": "active waypoint index",
    "wp_x_m": "active waypoint east position, metres",
    "wp_y_m": "active waypoint north position, metres",
    "wp_alt_m": "active waypoint altitude, metres",
}


@dataclass
class Telemetry:
    """One mission's telemetry as ordered rows."""

    rows: list[dict[str, float]]
    columns: tuple[str, ...] = TELEMETRY_COLUMNS

    def __len__(self) -> int:
        return len(self.rows)

    @property
    def duration_s(self) -> float:
        if not self.rows:
            return 0.0
        return float(self.rows[-1]["t_s"])

    def to_arrays(self) -> dict[str, np.ndarray]:
        return rows_to_arrays(self.rows, self.columns)


def rows_to_arrays(
    rows: Iterable[Mapping[str, float]],
    columns: tuple[str, ...] = TELEMETRY_COLUMNS,
) -> dict[str, np.ndarray]:
    materialised = list(rows)
    if not materialised:
        return {column: np.empty(0, dtype=float) for column in columns}
    return {
        column: np.asarray([float(row[column]) for row in materialised], dtype=float)
        for column in columns
    }


def validate_columns(columns: Iterable[str]) -> None:
    present = set(columns)
    missing = [column for column in TELEMETRY_COLUMNS if column not in present]
    if missing:
        raise ValueError(
            "telemetry is missing required columns: "
            + ", ".join(missing)
            + f" (expected schema: {', '.join(TELEMETRY_COLUMNS)})"
        )


def write_telemetry_csv(
    path: str | Path,
    rows: Iterable[Mapping[str, float]],
    columns: tuple[str, ...] = TELEMETRY_COLUMNS,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            clean: dict[str, object] = {}
            for column in columns:
                value = float(row[column])
                if not math.isfinite(value):
                    raise ValueError(f"non-finite telemetry value in {column}: {value!r}")
                # Six decimals is plenty for metres/degrees at 5 Hz and keeps
                # committed fixtures readable.
                clean[column] = f"{value:.6f}".rstrip("0").rstrip(".") or "0"
            writer.writerow(clean)


def read_telemetry_csv(path: str | Path) -> Telemetry:
    path = Path(path)
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{path} has no header row")
        validate_columns(reader.fieldnames)
        rows: list[dict[str, float]] = []
        for line_number, raw in enumerate(reader, start=2):
            try:
                row = {column: float(raw[column]) for column in TELEMETRY_COLUMNS}
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path}:{line_number}: invalid telemetry row: {error}") from error
            if not all(math.isfinite(value) for value in row.values()):
                raise ValueError(f"{path}:{line_number}: non-finite value")
            rows.append(row)
    if not rows:
        raise ValueError(f"{path} contains no telemetry rows")
    return Telemetry(rows=rows)
