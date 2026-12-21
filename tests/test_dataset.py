from __future__ import annotations

import numpy as np

from offcourse.config import ANOMALY_KINDS, MISSION_KINDS, NORMAL
from offcourse.dataset import (
    AnomalyRecord,
    MissionRecord,
    build_mission_specs,
    generate_mission,
    label_at,
)
from offcourse.features import WindowInfo
from offcourse.missions import create_mission


def test_specs_cover_all_kinds_and_split_by_mission() -> None:
    specs = build_mission_specs(seed=5, normal_per_kind=2, anomaly_per_class=2)
    normal = [spec for spec in specs if spec.anomaly_kind is None]
    anomalous = [spec for spec in specs if spec.anomaly_kind is not None]

    assert len(normal) == 2 * len(MISSION_KINDS)
    assert len(anomalous) == 2 * len(ANOMALY_KINDS)
    assert {spec.kind for spec in specs} == set(MISSION_KINDS)
    assert {spec.anomaly_kind for spec in anomalous} == set(ANOMALY_KINDS)
    assert all(spec.split in {"train", "test"} for spec in specs)

    # Every group contributes to both sides when n >= 2.
    for kind in MISSION_KINDS:
        splits = {spec.split for spec in normal if spec.kind == kind}
        assert splits == {"train", "test"}
    for kind in ANOMALY_KINDS:
        splits = {spec.split for spec in anomalous if spec.anomaly_kind == kind}
        assert splits == {"train", "test"}

    ids = [spec.mission_id for spec in specs]
    assert len(ids) == len(set(ids))
    seeds = [spec.mission_seed for spec in specs]
    assert len(seeds) == len(set(seeds))


def test_generation_is_deterministic_and_anomaly_windows_are_valid() -> None:
    spec = next(
        s
        for s in build_mission_specs(seed=8, normal_per_kind=1, anomaly_per_class=1)
        if s.anomaly_kind == "compass_fault"
    )
    first = generate_mission(spec)
    second = generate_mission(spec)

    assert first.rows == second.rows
    assert first.anomaly is not None
    assert first.anomaly.start_s >= 0.0
    assert first.anomaly.end_s > first.anomaly.start_s
    assert first.anomaly.end_s <= first.duration_s + 1e-6


def test_tiny_dataset_manifest_and_windows(tiny_dataset, tiny_windows) -> None:
    assert tiny_dataset.manifest["format"] == "offcourse-dataset-v1"
    assert len(tiny_dataset.missions) == 22
    assert tiny_dataset.train_missions and tiny_dataset.test_missions

    train_ids = {m.mission_id for m in tiny_dataset.train_missions}
    test_ids = {m.mission_id for m in tiny_dataset.test_missions}
    assert train_ids.isdisjoint(test_ids)

    assert np.all(np.isfinite(tiny_windows.X))
    assert tiny_windows.X_seq is not None
    assert np.all(np.isfinite(tiny_windows.X_seq))
    assert tiny_windows.X_seq.shape[0] == len(tiny_windows)
    labels = set(tiny_windows.y.tolist())
    assert labels == {NORMAL, *ANOMALY_KINDS}
    assert tiny_windows.feature_names
    assert set(tiny_windows.mission_kind.tolist()) == set(MISSION_KINDS)
    train_mask = tiny_windows.split == "train"
    test_mask = tiny_windows.split == "test"
    assert np.any(train_mask) and np.any(test_mask)
    assert set(tiny_windows.mission_id[train_mask]).isdisjoint(
        set(tiny_windows.mission_id[test_mask])
    )
    assert len(tiny_windows) == int(train_mask.sum() + test_mask.sum())


def test_waypoint_skip_labels_only_windows_containing_the_event() -> None:
    plan = create_mission("survey", seed=1)
    record = MissionRecord(
        mission_id="m-test",
        plan=plan,
        anomaly=AnomalyRecord(kind="waypoint_skip", start_s=10.0, end_s=13.0, params={"skip": 2.0}),
        rows=[],
        split="test",
        duration_s=30.0,
        completed=True,
    )
    containing = WindowInfo(40, 64, 8.0, 12.6, 10.3)
    after = WindowInfo(80, 104, 16.0, 20.6, 18.3)
    before = WindowInfo(0, 24, 0.0, 4.6, 2.3)
    assert label_at(record, containing) == "waypoint_skip"
    assert label_at(record, after) == NORMAL
    assert label_at(record, before) == NORMAL


def test_continuous_anomaly_is_labelled_by_window_centre() -> None:
    plan = create_mission("survey", seed=1)
    record = MissionRecord(
        mission_id="m-test",
        plan=plan,
        anomaly=AnomalyRecord(kind="wind_gust", start_s=10.0, end_s=16.0, params={}),
        rows=[],
        split="test",
        duration_s=30.0,
        completed=True,
    )
    assert label_at(record, WindowInfo(0, 24, 9.9, 14.5, 12.2)) == "wind_gust"
    assert label_at(record, WindowInfo(0, 24, 13.5, 18.1, 15.8)) == "wind_gust"
    assert label_at(record, WindowInfo(0, 24, 16.1, 20.7, 18.4)) == NORMAL
