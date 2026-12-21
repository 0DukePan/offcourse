from __future__ import annotations

import math

import numpy as np

from offcourse.features import FEATURE_NAMES, extract_windows
from offcourse.missions import create_mission
from offcourse.simulator import simulate_mission


def _columns(result):
    return {
        column: np.asarray([row[column] for row in result.rows], dtype=float)
        for column in result.rows[0]
    }


def test_extract_windows_shape_matches_arithmetic() -> None:
    result = simulate_mission(create_mission("corridor", seed=77))
    columns = _columns(result)
    X, windows = extract_windows(columns, window_ticks=20, stride=5)
    n = len(result.rows)
    expected = (n - 20) // 5 + 1
    assert len(windows) == expected
    assert X.shape == (expected, len(FEATURE_NAMES))
    assert np.all(np.isfinite(X))
    assert X.dtype == float


def test_feature_values_track_raw_telemetry() -> None:
    result = simulate_mission(create_mission("delivery", seed=91))
    columns = _columns(result)
    X, windows = extract_windows(columns, window_ticks=24, stride=6)
    window = windows[0]
    rows = [row for row in result.rows[window.start_index:window.end_index]]
    speeds = [math.hypot(row["vx_mps"], row["vy_mps"]) for row in rows]
    index = FEATURE_NAMES.index("speed_mean")
    assert X[0, index] == np.mean(speeds)
    index_sats = FEATURE_NAMES.index("gps_sats_mean")
    assert X[0, index_sats] == np.mean([row["gps_sats"] for row in rows])


def test_missing_column_is_rejected() -> None:
    result = simulate_mission(create_mission("orbit", seed=12))
    columns = _columns(result)
    del columns["gyro_z_dps"]
    try:
        extract_windows(columns, window_ticks=24, stride=6)
    except ValueError as error:
        assert "gyro_z_dps" in str(error)
    else:
        raise AssertionError("missing column should be rejected")


def test_invalid_window_parameters_are_rejected() -> None:
    result = simulate_mission(create_mission("orbit", seed=12))
    columns = _columns(result)
    for kwargs in ({"window_ticks": 2, "stride": 6}, {"window_ticks": 24, "stride": 0}):
        try:
            extract_windows(columns, **kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {kwargs}")
