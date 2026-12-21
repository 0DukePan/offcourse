from __future__ import annotations

import numpy as np
import pytest

from offcourse.alt_source import (
    ALT_SHAPES,
    ALT_SOURCE_NAME,
    create_alt_waypoints,
    generate_alternate_dataset,
    generate_alternate_mission,
    make_alt_anomaly,
)
from offcourse.config import ALL_LABELS, ANOMALY_KINDS, MISSION_KINDS
from offcourse.telemetry import TELEMETRY_COLUMNS


def test_alt_waypoints_are_new_geometries() -> None:
    rng = np.random.default_rng(1)
    for shape in ALT_SHAPES:
        waypoints, cruise = create_alt_waypoints(shape, rng)
        assert shape not in MISSION_KINDS
        assert len(waypoints) >= 8
        assert 9.0 < cruise < 13.0
        assert all(np.isfinite([w.x_m, w.y_m, w.alt_m]).all() for w in waypoints)
        span = max(w.x_m for w in waypoints) - min(w.x_m for w in waypoints)
        assert span > 40.0
    with pytest.raises(ValueError, match="unknown alternate shape"):
        create_alt_waypoints("loop", rng)


def test_alt_mission_schema_and_anomaly_windows() -> None:
    nominal = generate_alternate_mission("figure8", None, mission_seed=17, mission_id="alt-test-nominal")
    columns = nominal.columns()
    assert list(columns.keys()) == list(TELEMETRY_COLUMNS)
    assert len(nominal.rows) > 30
    assert nominal.completed is True
    assert nominal.anomaly_kind is None
    assert all(np.all(np.isfinite(columns[column])) for column in TELEMETRY_COLUMNS)

    anomaly = generate_alternate_mission("spiral", "gps_spoofing", mission_seed=17, mission_id="alt-test-spoof")
    assert anomaly.anomaly is not None
    assert anomaly.anomaly.kind == "gps_spoofing"
    assert 0.0 < anomaly.anomaly.start_s < anomaly.anomaly.end_s <= anomaly.duration_s
    assert anomaly.split == "test"

    spec = make_alt_anomaly("motor_fault", 40.0, 5)
    assert spec["kind"] == "motor_fault" and spec["end_s"] > spec["start_s"]
    with pytest.raises(ValueError, match="unknown anomaly"):
        make_alt_anomaly("alien_invasion", 40.0, 5)


def test_alt_dataset_covers_every_label_and_unseen_shape() -> None:
    dataset = generate_alternate_dataset(seed=8, normal_per_shape=1, anomaly_per_class=1)
    assert len(dataset.missions) == len(ALT_SHAPES) + len(ANOMALY_KINDS)
    windows = dataset.window_dataset()
    assert windows.X_seq is not None
    assert np.all(np.isfinite(windows.X)) and np.all(np.isfinite(windows.X_seq))
    assert set(windows.y.tolist()) == set(ALL_LABELS)
    assert set(windows.mission_kind.tolist()) == set(ALT_SHAPES)
    assert set(windows.split.tolist()) == {"test"}
    assert dataset.manifest["source"] == ALT_SOURCE_NAME
    assert np.all(windows.start_s < windows.end_s)
