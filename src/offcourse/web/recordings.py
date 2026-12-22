"""Dataset and CSV recording discovery, validation, safe upload storage."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from ..config import ANOMALY_KINDS
from ..telemetry import TELEMETRY_COLUMNS, read_telemetry_csv

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_TELEMETRY_ROWS = 200_000


def derive_waypoints_from_rows(rows: list[dict[str, float]]) -> list[list[float]] | None:
    """Derive a waypoint route from telemetry target columns (for manifest-less CSV)."""
    if not rows:
        return None
    first = rows[0]
    plan: list[list[float]] = [
        [round(float(first["x_m"]), 4), round(float(first["y_m"]), 4), round(float(first["alt_m"]), 4)]
    ]
    targets: dict[int, tuple[float, float, float]] = {}
    for row in rows:
        index = int(round(float(row["wp_index"])))
        if index >= 1:
            targets.setdefault(
                index,
                (round(float(row["wp_x_m"]), 4), round(float(row["wp_y_m"]), 4), round(float(row["wp_alt_m"]), 4)),
            )
    for index in sorted(targets):
        point = [targets[index][0], targets[index][1], targets[index][2]]
        if point != plan[-1]:
            plan.append(point)
    return plan if len(plan) >= 2 else None


def _recording_truth(
    raw: Any,
    origin: str,
) -> tuple[dict[str, Any] | None, bool]:
    if raw is None:
        return None, False
    if not isinstance(raw, dict) or raw.get("kind") not in ANOMALY_KINDS:
        return None, False
    start = float(raw["start_s"])
    end = float(raw["end_s"]) if raw.get("end_s") is not None else start
    return (
        {
            "kind": str(raw["kind"]),
            "start_s": start,
            "end_s": end,
            "origin": origin,
            "injected": True,
        },
        True,
    )


class RecordingStore:
    """Read dataset manifests and uploaded CSVs under one data directory."""

    def __init__(self, data_dir: str | Path | None = None) -> None:
        if data_dir is None:
            import os

            data_dir = os.environ.get("OFFCOURSE_DATA_DIR") or (Path.cwd() / "data")
        self.root = Path(data_dir).resolve()
        self.uploads_dir = self.root / "_uploads"

    # --- dataset discovery ------------------------------------------------

    def _dataset_roots(self) -> dict[str, Path]:
        roots: dict[str, Path] = {}
        if not self.root.exists():
            return roots
        if (self.root / "manifest.json").is_file():
            roots["root"] = self.root
        try:
            for child in sorted(self.root.iterdir()):
                if not child.is_dir() or child.name.startswith(".") or child.name == "_uploads":
                    continue
                manifest = child / "manifest.json"
                if manifest.is_file():
                    roots[child.name] = child
        except OSError:
            pass
        return roots

    def _read_manifest(self, root: Path) -> dict[str, Any] | None:
        try:
            manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if manifest.get("format") != "offcourse-dataset-v1":
            return None
        return manifest

    def list_recordings(self) -> list[dict[str, Any]]:
        entries: list[dict[str, Any]] = []
        for key, root in self._dataset_roots().items():
            manifest = self._read_manifest(root)
            if manifest is None:
                continue
            for mission in manifest.get("missions", []):
                mission_id = str(mission.get("id", ""))
                if not mission_id:
                    continue
                anomaly = mission.get("anomaly")
                truth = None
                truth_known = True
                injected = False
                if isinstance(anomaly, dict):
                    injected = True
                    truth = {
                        "kind": str(anomaly.get("kind")),
                        "start_s": float(anomaly.get("start_s", 0.0)),
                        "end_s": float(anomaly.get("end_s", 0.0)),
                        "origin": "dataset_manifest_simulation",
                        "injected": True,
                    }
                entries.append(
                    {
                        "id": f"dataset|{key}|{mission_id}",
                        "name": mission_id,
                        "source": "dataset",
                        "source_label": f"dataset {'root' if key == 'root' else key}",
                        "mission_kind": mission.get("kind"),
                        "split": mission.get("split"),
                        "ticks": int(mission.get("ticks", 0)),
                        "duration_s": float(mission.get("duration_s", 0.0)),
                        "truth": truth,
                        "truth_known": truth_known,
                        "truth_origin": "dataset_manifest_simulation",
                        "truth_injected": injected,
                        "has_physical_truth": False,
                    }
                )
        if self.uploads_dir.is_dir():
            for path in sorted(self.uploads_dir.glob("*.csv")):
                sidecar = self._read_sidecar(path)
                try:
                    telemetry = read_telemetry_csv(path)
                except (OSError, ValueError):
                    continue
                raw_truth, truth_known = _recording_truth(
                    sidecar.get("truth"), "sidecar_label_user_provided"
                )
                entries.append(
                    {
                        "id": f"upload|{path.name}",
                        "name": str(sidecar.get("original_name", path.name)),
                        "source": "upload",
                        "source_label": "uploaded CSV",
                        "mission_kind": None,
                        "split": None,
                        "ticks": len(telemetry.rows),
                        "duration_s": round(float(telemetry.duration_s), 3),
                        "truth": raw_truth,
                        "truth_known": truth_known,
                        "truth_origin": "sidecar_label_user_provided"
                        if truth_known
                        else None,
                        "truth_injected": bool(truth_known and raw_truth),
                        "has_physical_truth": False,
                    }
                )
        return entries

    # --- loading ----------------------------------------------------------

    def _read_sidecar(self, path: Path) -> dict[str, Any]:
        sidecar_path = path.with_suffix(".json")
        if not sidecar_path.is_file():
            return {}
        try:
            data = json.loads(sidecar_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _validate_upload_path(self, filename: str) -> Path:
        if Path(filename).name != filename:
            raise ValueError("invalid upload recording id")
        path = (self.uploads_dir / filename).resolve()
        if path.parent != self.uploads_dir or not path.is_file():
            raise FileNotFoundError(f"recording upload not found: {filename}")
        return path

    def load_recording(self, recording_id: str) -> dict[str, Any]:
        if recording_id.startswith("dataset|"):
            parts = recording_id.split("|", 2)
            if len(parts) != 3:
                raise ValueError("invalid dataset recording id")
            _prefix, key, mission_id = parts
            roots = self._dataset_roots()
            if key not in roots:
                raise FileNotFoundError(f"dataset root not found: {key}")
            root = roots[key]
            manifest = self._read_manifest(root)
            if manifest is None:
                raise FileNotFoundError(f"dataset manifest not readable: {key}")
            entry = next(
                (item for item in manifest.get("missions", []) if str(item.get("id")) == mission_id),
                None,
            )
            if entry is None:
                raise FileNotFoundError(f"mission not found in dataset: {mission_id}")
            telemetry_path = root / str(entry["telemetry"])
            telemetry = read_telemetry_csv(telemetry_path)
            rows = telemetry.rows
            plan_waypoints = [
                [float(w["x_m"]), float(w["y_m"]), float(w["alt_m"])]
                for w in entry.get("waypoints", [])
            ] or None
            anomaly = entry.get("anomaly")
            if isinstance(anomaly, dict):
                truth = {
                    "kind": str(anomaly.get("kind")),
                    "start_s": float(anomaly.get("start_s", 0.0)),
                    "end_s": float(anomaly.get("end_s", 0.0)),
                    "origin": "dataset_manifest_simulation",
                    "injected": True,
                }
                truth_known = True
            else:
                truth = {
                    "kind": None,
                    "start_s": None,
                    "end_s": None,
                    "origin": "dataset_manifest_simulation",
                    "injected": False,
                }
                truth_known = True
            return {
                "id": recording_id,
                "name": mission_id,
                "title": f"Recording · {mission_id}",
                "rows": rows,
                "plan_waypoints": plan_waypoints,
                "truth": truth,
                "truth_known": truth_known,
                "sim_truth_positions": None,
                "duration_s": round(float(telemetry.duration_s), 3),
                "source_description": (
                    "Dataset telemetry CSV replay. Ground-truth anomaly metadata comes from the "
                    "dataset manifest (simulated source); physical true trajectory is not stored in "
                    "dataset CSV telemetry and is unavailable."
                ),
                "metadata": {
                    "dataset": key,
                    "mission_kind": entry.get("kind"),
                    "seed": entry.get("seed"),
                    "split": entry.get("split"),
                    "telemetry_file": str(entry["telemetry"]),
                    "recorded_ticks": len(rows),
                },
            }
        if recording_id.startswith("upload|"):
            filename = recording_id.split("|", 1)[1]
            path = self._validate_upload_path(filename)
            telemetry = read_telemetry_csv(path)
            rows = telemetry.rows
            sidecar = self._read_sidecar(path)
            truth, truth_known = _recording_truth(
                sidecar.get("truth"), "sidecar_label_user_provided"
            )
            plan = derive_waypoints_from_rows(rows)
            return {
                "id": recording_id,
                "name": str(sidecar.get("original_name", path.name)),
                "title": f"Recording · {sidecar.get('original_name', path.name)}",
                "rows": rows,
                "plan_waypoints": plan,
                "truth": truth,
                "truth_known": truth_known,
                "sim_truth_positions": None,
                "duration_s": round(float(telemetry.duration_s), 3),
                "source_description": (
                    "Uploaded CSV telemetry replay. Raw telemetry has no ground-truth label unless "
                    "a trusted sidecar JSON supplies one; no simulator physical trajectory is "
                    "available. Never treat GPS measurements as physical ground truth."
                ),
                "metadata": {
                    "upload_file": path.name,
                    "original_name": sidecar.get("original_name", path.name),
                    "recorded_ticks": len(rows),
                    "derived_plan_waypoints": plan is not None,
                },
            }
        raise KeyError(f"unknown recording_id {recording_id!r}")

    # --- uploads ----------------------------------------------------------

    def save_upload(self, filename: str, content: bytes) -> dict[str, Any]:
        original = Path(filename or "upload.csv").name
        if not original.lower().endswith(".csv"):
            raise ValueError("recording upload must be a .csv file")
        if not content:
            raise ValueError("recording upload is empty")
        if len(content) > MAX_UPLOAD_BYTES:
            raise ValueError(
                f"recording upload exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit"
            )
        stored_name = f"{uuid.uuid4().hex}.csv"
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        path = self.uploads_dir / stored_name
        path.write_bytes(content)
        try:
            telemetry = read_telemetry_csv(path)
            if not telemetry.rows:
                raise ValueError("telemetry CSV contains no rows")
            if len(telemetry.rows) > MAX_TELEMETRY_ROWS:
                raise ValueError(f"telemetry CSV exceeds {MAX_TELEMETRY_ROWS} rows")
            times = [float(row["t_s"]) for row in telemetry.rows]
            if any(times[i] <= times[i - 1] for i in range(1, len(times))):
                raise ValueError("telemetry CSV t_s must be strictly increasing")
            sidecar = {
                "original_name": original,
                "size_bytes": len(content),
                "rows": len(telemetry.rows),
                "columns": list(TELEMETRY_COLUMNS),
            }
            path.with_suffix(".json").write_text(
                json.dumps(sidecar, indent=2) + "\n", encoding="utf-8"
            )
        except Exception:
            path.unlink(missing_ok=True)
            path.with_suffix(".json").unlink(missing_ok=True)
            raise
        matches = [entry for entry in self.list_recordings() if entry["id"] == f"upload|{stored_name}"]
        if not matches:
            return {
                "id": f"upload|{stored_name}",
                "name": original,
                "source": "upload",
                "source_label": "uploaded CSV",
                "mission_kind": None,
                "ticks": len(telemetry.rows),
                "duration_s": round(float(telemetry.duration_s), 3),
                "truth": None,
                "truth_known": False,
                "truth_origin": None,
                "truth_injected": False,
                "has_physical_truth": False,
            }
        return matches[0]
