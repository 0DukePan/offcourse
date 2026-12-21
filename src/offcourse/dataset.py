"""Dataset generation, persistence and window labelling.

A dataset is a directory with a ``manifest.json`` and one telemetry CSV per
mission. The split is by **mission**, never by window, so a window from a
training flight can never leak into the test set through overlapping ticks.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from . import __version__
from .anomalies import make_anomaly
from .config import (
    ANOMALY_KINDS,
    DEFAULT_ANOMALY_PER_CLASS,
    DEFAULT_NORMAL_PER_KIND,
    DEFAULT_SEED,
    MISSION_KINDS,
    NORMAL,
    WINDOW_STRIDE,
    WINDOW_TICKS,
    SimConfig,
)
from .features import FEATURE_NAMES, WindowInfo, extract_windows
from .missions import MissionPlan, Waypoint, create_mission
from .sequences import SEQUENCE_CHANNELS, SEQUENCE_LENGTH, extract_sequences
from .simulator import SimulationResult, simulate_mission
from .telemetry import (
    TELEMETRY_COLUMNS,
    read_telemetry_csv,
    rows_to_arrays,
    write_telemetry_csv,
)

DATASET_FORMAT = "offcourse-dataset-v1"


@dataclass(frozen=True)
class MissionSpec:
    mission_id: str
    kind: str
    anomaly_kind: str | None
    mission_seed: int
    split: str


@dataclass(frozen=True)
class AnomalyRecord:
    kind: str
    start_s: float
    end_s: float
    params: dict[str, float]

    def as_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "start_s": round(float(self.start_s), 3),
            "end_s": round(float(self.end_s), 3),
            "params": {key: round(float(value), 4) for key, value in self.params.items()},
        }


@dataclass
class MissionRecord:
    mission_id: str
    plan: MissionPlan
    anomaly: AnomalyRecord | None
    rows: list[dict[str, float]]
    split: str
    duration_s: float
    completed: bool

    @property
    def kind(self) -> str:
        return self.plan.kind

    @property
    def seed(self) -> int:
        return self.plan.seed

    @property
    def anomaly_kind(self) -> str | None:
        return None if self.anomaly is None else self.anomaly.kind

    def columns(self) -> dict[str, np.ndarray]:
        return rows_to_arrays(self.rows, TELEMETRY_COLUMNS)

    def to_manifest_entry(self) -> dict[str, object]:
        entry = self.plan.to_dict()
        entry["split"] = self.split
        entry["duration_s"] = round(float(self.duration_s), 3)
        entry["ticks"] = len(self.rows)
        entry["completed"] = bool(self.completed)
        entry["telemetry"] = f"telemetry/{self.mission_id}.csv"
        entry["anomaly"] = None if self.anomaly is None else self.anomaly.as_dict()
        return entry


@dataclass
class WindowDataset:
    X: np.ndarray
    y: np.ndarray
    split: np.ndarray
    mission_id: np.ndarray
    mission_kind: np.ndarray
    start_s: np.ndarray
    end_s: np.ndarray
    center_s: np.ndarray
    feature_names: tuple[str, ...] = FEATURE_NAMES
    X_seq: np.ndarray | None = None

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def subset(self, split_name: str) -> "WindowDataset":
        return self.where(self.split == split_name)

    def where(self, mask: np.ndarray) -> "WindowDataset":
        mask = np.asarray(mask, dtype=bool)
        return WindowDataset(
            X=self.X[mask],
            y=self.y[mask],
            split=self.split[mask],
            mission_id=self.mission_id[mask],
            mission_kind=self.mission_kind[mask],
            start_s=self.start_s[mask],
            end_s=self.end_s[mask],
            center_s=self.center_s[mask],
            feature_names=self.feature_names,
            X_seq=None if self.X_seq is None else self.X_seq[mask],
        )

    def label_counts(self) -> dict[str, int]:
        values, counts = np.unique(self.y, return_counts=True)
        return {str(value): int(count) for value, count in zip(values, counts)}


@dataclass
class Dataset:
    root: Path
    manifest: dict[str, object]
    missions: list[MissionRecord]

    @property
    def train_missions(self) -> list[MissionRecord]:
        return [mission for mission in self.missions if mission.split == "train"]

    @property
    def test_missions(self) -> list[MissionRecord]:
        return [mission for mission in self.missions if mission.split == "test"]

    def mission(self, mission_id: str) -> MissionRecord:
        for record in self.missions:
            if record.mission_id == mission_id:
                return record
        raise KeyError(f"unknown mission id {mission_id!r}")

    def summary(self) -> dict[str, object]:
        mission_counts = {
            kind: sum(1 for m in self.missions if m.kind == kind) for kind in MISSION_KINDS
        }
        anomaly_counts = {
            kind: sum(1 for m in self.missions if m.anomaly_kind == kind)
            for kind in (NORMAL, *ANOMALY_KINDS)
        }
        return {
            "missions": len(self.missions),
            "train_missions": len(self.train_missions),
            "test_missions": len(self.test_missions),
            "ticks": sum(len(m.rows) for m in self.missions),
            "duration_s": round(sum(m.duration_s for m in self.missions), 2),
            "mission_kinds": mission_counts,
            "labels": anomaly_counts,
        }

    def window_dataset(
        self,
        window_ticks: int = WINDOW_TICKS,
        stride: int = WINDOW_STRIDE,
    ) -> WindowDataset:
        features: list[np.ndarray] = []
        sequences: list[np.ndarray] = []
        labels: list[str] = []
        splits: list[str] = []
        mission_ids: list[str] = []
        mission_kinds: list[str] = []
        starts: list[float] = []
        ends: list[float] = []
        centers: list[float] = []
        for record in self.missions:
            columns = record.columns()
            matrix, windows = extract_windows(columns, window_ticks, stride)
            seq_matrix = extract_sequences(columns, windows, SEQUENCE_LENGTH)
            for vector, seq, window in zip(matrix, seq_matrix, windows):
                features.append(vector)
                sequences.append(seq)
                labels.append(label_at(record, window))
                splits.append(record.split)
                mission_ids.append(record.mission_id)
                mission_kinds.append(record.kind)
                starts.append(window.start_s)
                ends.append(window.end_s)
                centers.append(window.center_s)
        if not features:
            return WindowDataset(
                X=np.empty((0, len(FEATURE_NAMES))),
                y=np.empty(0, dtype=object),
                split=np.empty(0, dtype=object),
                mission_id=np.empty(0, dtype=object),
                mission_kind=np.empty(0, dtype=object),
                start_s=np.empty(0, dtype=float),
                end_s=np.empty(0, dtype=float),
                center_s=np.empty(0, dtype=float),
                X_seq=np.empty((0, SEQUENCE_LENGTH, len(SEQUENCE_CHANNELS))),
            )
        return WindowDataset(
            X=np.vstack(features),
            y=np.asarray(labels, dtype=object),
            split=np.asarray(splits, dtype=object),
            mission_id=np.asarray(mission_ids, dtype=object),
            mission_kind=np.asarray(mission_kinds, dtype=object),
            start_s=np.asarray(starts, dtype=float),
            end_s=np.asarray(ends, dtype=float),
            center_s=np.asarray(centers, dtype=float),
            X_seq=np.stack(sequences, axis=0),
        )


def label_at(record: MissionRecord, window: WindowInfo) -> str:
    anomaly = record.anomaly
    if anomaly is None:
        return NORMAL
    if anomaly.kind == "waypoint_skip":
        # A discontinuity is an event: only windows that contain the jump (and
        # the immediate reaction around it) are anomalous. The later flight is
        # ordinary waypoint following on the remaining items.
        if window.start_s <= anomaly.start_s <= window.end_s:
            return anomaly.kind
        return NORMAL
    if anomaly.start_s <= window.center_s <= anomaly.end_s:
        return anomaly.kind
    return NORMAL


def _seed_for(seed: int, group_index: int, index: int) -> int:
    value = int(seed) * 100_000 + group_index * 1_000 + index
    return int(value % (2**31 - 1)) or 1


def _split_flags(count: int) -> list[bool]:
    """True marks held-out test missions; at least one train/test when count >= 2."""
    if count < 2:
        return [False] * count
    n_test = max(1, round(count * 0.3))
    if n_test >= count:
        n_test = count - 1
    if count >= 3:
        indices = {
            int(round((j + 0.5) * count / n_test - 0.5)) % count for j in range(n_test)
        }
        if len(indices) != n_test:
            indices = set(range(count - n_test, count))
    else:
        indices = {count - 1}
    return [index in indices for index in range(count)]


def build_mission_specs(
    seed: int = DEFAULT_SEED,
    normal_per_kind: int = DEFAULT_NORMAL_PER_KIND,
    anomaly_per_class: int = DEFAULT_ANOMALY_PER_CLASS,
) -> list[MissionSpec]:
    if normal_per_kind < 1 or anomaly_per_class < 1:
        raise ValueError("normal_per_kind and anomaly_per_class must be at least 1")

    specs: list[MissionSpec] = []
    for kind_idx, kind in enumerate(MISSION_KINDS):
        flags = _split_flags(normal_per_kind)
        for index in range(normal_per_kind):
            specs.append(
                MissionSpec(
                    mission_id=f"m{len(specs):03d}-normal-{kind}",
                    kind=kind,
                    anomaly_kind=None,
                    mission_seed=_seed_for(seed, kind_idx, index),
                    split="test" if flags[index] else "train",
                )
            )

    for anomaly_idx, anomaly_kind in enumerate(ANOMALY_KINDS):
        flags = _split_flags(anomaly_per_class)
        for index in range(anomaly_per_class):
            kind = MISSION_KINDS[index % len(MISSION_KINDS)]
            specs.append(
                MissionSpec(
                    mission_id=f"m{len(specs):03d}-{anomaly_kind}-{kind}",
                    kind=kind,
                    anomaly_kind=anomaly_kind,
                    mission_seed=_seed_for(seed, 100 + anomaly_idx, index),
                    split="test" if flags[index] else "train",
                )
            )
    return specs


def generate_mission(
    spec: MissionSpec,
    config: SimConfig | None = None,
) -> MissionRecord:
    cfg = config or SimConfig()
    plan = create_mission(spec.kind, spec.mission_seed, mission_id=spec.mission_id)
    nominal = simulate_mission(plan, None, cfg)

    if spec.anomaly_kind is None:
        return MissionRecord(
            mission_id=spec.mission_id,
            plan=plan,
            anomaly=None,
            rows=nominal.rows,
            split=spec.split,
            duration_s=nominal.duration_s,
            completed=nominal.completed,
        )

    anomaly_seed = spec.mission_seed + 7_919
    planned = make_anomaly(spec.anomaly_kind, nominal.duration_s, anomaly_seed)
    max_duration = nominal.duration_s + cfg.grace_after_anomaly_s
    result: SimulationResult = simulate_mission(
        plan, planned, cfg, max_duration_s=max_duration
    )
    duration = result.duration_s
    start_s = float(result.anomaly_start_s or 0.0)
    end_s = result.anomaly_end_s if result.anomaly_end_s is not None else duration
    end_s = max(start_s, min(float(end_s), duration))
    anomaly = AnomalyRecord(
        kind=spec.anomaly_kind,
        start_s=start_s,
        end_s=end_s,
        params=dict(planned.params),
    )
    return MissionRecord(
        mission_id=spec.mission_id,
        plan=plan,
        anomaly=anomaly,
        rows=result.rows,
        split=spec.split,
        duration_s=duration,
        completed=result.completed,
    )


def write_dataset(
    out_dir: str | Path,
    records: list[MissionRecord],
    seed: int = DEFAULT_SEED,
    config: SimConfig | None = None,
) -> Dataset:
    cfg = config or SimConfig()
    out = Path(out_dir)
    telemetry_dir = out / "telemetry"
    telemetry_dir.mkdir(parents=True, exist_ok=True)

    for record in records:
        write_telemetry_csv(telemetry_dir / f"{record.mission_id}.csv", record.rows)

    split_counts = {
        "train": sum(1 for record in records if record.split == "train"),
        "test": sum(1 for record in records if record.split == "test"),
    }
    manifest: dict[str, object] = {
        "format": DATASET_FORMAT,
        "tool": f"offcourse {__version__}",
        "seed": int(seed),
        "split": split_counts,
        "mission_kinds": list(MISSION_KINDS),
        "anomaly_kinds": list(ANOMALY_KINDS),
        "window": {"ticks": WINDOW_TICKS, "stride": WINDOW_STRIDE, "dt_s": cfg.dt_s},
        "platform": {
            "x": "east (m)",
            "y": "north (m)",
            "alt": "metres above launch",
        },
        "sim_config": asdict(cfg),
        "missions": [record.to_manifest_entry() for record in records],
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return Dataset(root=out, manifest=manifest, missions=records)


def load_dataset(path: str | Path) -> Dataset:
    root = Path(path)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"{manifest_path} not found; run `offcourse simulate` first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != DATASET_FORMAT:
        raise ValueError(
            f"unsupported dataset format {manifest.get('format')!r}; expected {DATASET_FORMAT}"
        )

    missions: list[MissionRecord] = []
    for entry in manifest["missions"]:
        mission_id = str(entry["id"])
        telemetry = read_telemetry_csv(root / str(entry["telemetry"]))
        anomaly = None
        if entry.get("anomaly"):
            raw = entry["anomaly"]
            anomaly = AnomalyRecord(
                kind=str(raw["kind"]),
                start_s=float(raw["start_s"]),
                end_s=float(raw["end_s"]),
                params={key: float(value) for key, value in raw.get("params", {}).items()},
            )
        waypoints = [
            Waypoint(x_m=float(w["x_m"]), y_m=float(w["y_m"]), alt_m=float(w["alt_m"]))
            for w in entry["waypoints"]
        ]
        plan = MissionPlan(
            mission_id=mission_id,
            kind=str(entry["kind"]),
            seed=int(entry["seed"]),
            waypoints=waypoints,
            cruise_speed_mps=float(entry["cruise_speed_mps"]),
        )
        missions.append(
            MissionRecord(
                mission_id=mission_id,
                plan=plan,
                anomaly=anomaly,
                rows=telemetry.rows,
                split=str(entry["split"]),
                duration_s=float(entry["duration_s"]),
                completed=bool(entry.get("completed", True)),
            )
        )
    return Dataset(root=root, manifest=manifest, missions=missions)


def generate_in_memory(
    seed: int = DEFAULT_SEED,
    normal_per_kind: int = DEFAULT_NORMAL_PER_KIND,
    anomaly_per_class: int = DEFAULT_ANOMALY_PER_CLASS,
    config: SimConfig | None = None,
) -> Dataset:
    """Generate a dataset in memory without writing telemetry CSV files.

    Used by validation loops and tests where persistence is unnecessary.
    """
    cfg = config or SimConfig()
    specs = build_mission_specs(seed, normal_per_kind, anomaly_per_class)
    records = [generate_mission(spec, cfg) for spec in specs]
    split_counts = {
        "train": sum(1 for record in records if record.split == "train"),
        "test": sum(1 for record in records if record.split == "test"),
    }
    manifest: dict[str, object] = {
        "format": DATASET_FORMAT,
        "tool": f"offcourse {__version__}",
        "seed": int(seed),
        "split": split_counts,
        "mission_kinds": list(MISSION_KINDS),
        "anomaly_kinds": list(ANOMALY_KINDS),
        "window": {"ticks": WINDOW_TICKS, "stride": WINDOW_STRIDE, "dt_s": cfg.dt_s},
        "missions": [record.to_manifest_entry() for record in records],
    }
    return Dataset(root=Path("."), manifest=manifest, missions=records)


def generate_dataset(
    out_dir: str | Path,
    seed: int = DEFAULT_SEED,
    normal_per_kind: int = DEFAULT_NORMAL_PER_KIND,
    anomaly_per_class: int = DEFAULT_ANOMALY_PER_CLASS,
    config: SimConfig | None = None,
    progress: Callable[[int, int, MissionSpec], None] | None = None,
) -> Dataset:
    """Generate, write and return a labelled dataset."""
    cfg = config or SimConfig()
    specs = build_mission_specs(seed, normal_per_kind, anomaly_per_class)
    records: list[MissionRecord] = []
    for index, spec in enumerate(specs, start=1):
        records.append(generate_mission(spec, cfg))
        if progress is not None:
            progress(index, len(specs), spec)
    return write_dataset(out_dir, records, seed=seed, config=cfg)
