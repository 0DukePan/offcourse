from __future__ import annotations

import math

import pytest

from offcourse.missions import create_mission
from offcourse.simulator import simulate_mission
from offcourse.telemetry import (
    COLUMN_UNITS,
    TELEMETRY_COLUMNS,
    read_telemetry_csv,
    validate_columns,
    write_telemetry_csv,
)


def test_schema_has_units_for_every_column() -> None:
    assert set(TELEMETRY_COLUMNS) == set(COLUMN_UNITS)
    assert len(TELEMETRY_COLUMNS) == len(set(TELEMETRY_COLUMNS))


def test_csv_round_trip_preserves_telemetry(tmp_path) -> None:
    plan = create_mission("corridor", seed=321)
    result = simulate_mission(plan)
    path = tmp_path / "mission.csv"
    write_telemetry_csv(path, result.rows)

    loaded = read_telemetry_csv(path)
    assert len(loaded) == len(result.rows)
    assert loaded.columns == TELEMETRY_COLUMNS
    for original, restored in zip(result.rows[:5], loaded.rows[:5]):
        for column in TELEMETRY_COLUMNS:
            assert abs(original[column] - restored[column]) < 1e-5


def test_missing_columns_are_reported_clearly(tmp_path) -> None:
    with pytest.raises(ValueError, match="missing required columns"):
        validate_columns(["t_s", "x_m"])

    path = tmp_path / "bad.csv"
    path.write_text("t_s,x_m\n0,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required columns"):
        read_telemetry_csv(path)


def test_non_finite_values_are_refused(tmp_path) -> None:
    plan = create_mission("delivery", seed=5)
    rows = simulate_mission(plan).rows
    rows[0]["x_m"] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        write_telemetry_csv(tmp_path / "nan.csv", rows)


def test_empty_csv_is_refused(tmp_path) -> None:
    path = tmp_path / "empty.csv"
    path.write_text(",".join(TELEMETRY_COLUMNS) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no telemetry rows"):
        read_telemetry_csv(path)


def test_nominal_telemetry_is_physically_plausible() -> None:
    plan = create_mission("survey", seed=2026)
    result = simulate_mission(plan)
    assert result.completed
    assert result.rows
    for row in result.rows:
        assert all(math.isfinite(value) for value in row.values())
        assert 0.0 <= row["battery_pct"] <= 100.0
        assert 0.0 <= row["gps_sats"] <= 16.0
        assert row["gps_hdop"] < 2.0
        assert 0.0 <= row["motor_1"] <= 1.0
        assert row["alt_m"] > 0.0
    # The aircraft actually finishes near the last waypoint.
    last = plan.waypoints[-1]
    end_error = math.hypot(
        result.true_x_m[-1] - last.x_m, result.true_y_m[-1] - last.y_m
    )
    assert end_error < 15.0
