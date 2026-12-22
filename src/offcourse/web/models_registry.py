"""Model bundle discovery, lazy loading and companion artifact metadata."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..adapters import SOURCE_MODES
from ..config import (
    ANOMALY_KINDS,
    DEFAULT_SEED,
    MISSION_KINDS,
    NORMAL,
)
from ..explanations import SCORE_DEFINITIONS
from ..models import ModelBundle, load_bundle
from ..alt_source import ALT_SHAPES, ALT_SOURCE_NAME


@dataclass
class LoadedModel:
    id: str
    path: Path
    bundle: ModelBundle
    info: dict[str, Any]

    @property
    def branches(self) -> dict[str, bool]:
        return {
            "supervised": True,
            "isolation_forest": True,
            "autoencoder": self.bundle.autoencoder is not None
            and self.bundle.autoencoder_threshold is not None,
            "temporal": self.bundle.temporal is not None
            and self.bundle.temporal_threshold is not None,
        }

    def thresholds(self) -> dict[str, float | None]:
        return {
            "supervised_default": 0.5,
            "isolation_forest": float(self.bundle.iforest_threshold),
            "autoencoder": None
            if self.bundle.autoencoder_threshold is None
            else float(self.bundle.autoencoder_threshold),
            "temporal": None
            if self.bundle.temporal_threshold is None
            else float(self.bundle.temporal_threshold),
        }

    def slim_info(self) -> dict[str, Any]:
        metadata = self.bundle.metadata or {}
        return {
            "id": self.id,
            "name": self.info.get("name", self.path.stem),
            "file": self.info.get("file"),
            "format": self.bundle.format,
            "window_ticks": self.bundle.window_ticks,
            "window_stride": self.bundle.window_stride,
            "classes": list(self.bundle.classes),
            "branches": self.branches,
            "thresholds": self.thresholds(),
            "normal_feature_stats_available": bool(
                metadata.get("normal_feature_stats")
            ),
            "metadata": {
                key: metadata.get(key)
                for key in (
                    "seed",
                    "train_windows",
                    "normal_train_windows",
                    "scaler_scope",
                )
                if key in metadata
            },
        }

    def detail_info(self) -> dict[str, Any]:
        detail = self.slim_info()
        companion = self.info
        detail["provenance"] = {
            "trained_by": companion.get("trained_by"),
            "training_pipeline": companion.get("training_pipeline"),
            "sha256": companion.get("sha256"),
            "version": companion.get("version"),
            "preprocessing": companion.get("preprocessing"),
            "limitations": companion.get("limitations"),
        }
        detail["feature_importance"] = companion.get("feature_importance", [])
        detail["training_summary"] = self._training_summary(companion.get("results"))
        detail["score_definitions"] = SCORE_DEFINITIONS
        return detail

    @staticmethod
    def _training_summary(results: dict[str, Any] | None) -> dict[str, Any] | None:
        if not isinstance(results, dict):
            return None
        models = results.get("models", {})
        supervised = models.get("supervised", {})
        summary: dict[str, Any] = {
            "seed": results.get("seed"),
            "data": {
                key: results.get("data", {}).get(key)
                for key in ("train_windows", "test_windows", "test_missions")
                if key in results.get("data", {})
            },
            "binary": supervised.get("binary"),
            "macro_f1": (supervised.get("multiclass") or {}).get("macro_f1"),
            "accuracy": (supervised.get("multiclass") or {}).get("accuracy"),
            "unsupervised": {},
        }
        for name, info in (models.get("unsupervised") or {}).items():
            metrics = info.get("metrics", {})
            summary["unsupervised"][name] = {
                "name": info.get("name"),
                "f1": metrics.get("f1"),
                "recall": metrics.get("recall"),
                "roc_auc": metrics.get("roc_auc"),
                "false_positive_rate": metrics.get("false_positive_rate"),
            }
        return summary


class ModelRegistry:
    """Scan a directory for offcourse `.joblib` bundles."""

    def __init__(self, model_dir: str | Path | None = None) -> None:
        if model_dir is None:
            import os

            env_dir = os.environ.get("OFFCOURSE_MODEL_DIR")
            if env_dir:
                model_dir = env_dir
            else:
                cwd = Path.cwd()
                for candidate in (
                    cwd / "artifacts" / "models",
                    cwd.parent / "artifacts" / "models",
                ):
                    if candidate.exists():
                        model_dir = candidate
                        break
                else:
                    model_dir = cwd / "artifacts" / "models"
        self.root = Path(model_dir).resolve()
        self._lock = threading.Lock()
        self._cache: dict[str, LoadedModel] = {}
        self._errors: dict[str, str] = {}

    def _discover_files(self) -> list[Path]:
        if not self.root.exists():
            return []
        return sorted(
            path
            for path in self.root.rglob("*.joblib")
            if not any(part.startswith(".") for part in path.parts)
            and path.is_file()
        )

    def _id_for(self, path: Path) -> str:
        relative = path.relative_to(self.root)
        if path.stem == "model":
            parent = relative.parent.as_posix()
            return parent if parent != "." else "model"
        return relative.with_suffix("").as_posix()

    def _companion_info(self, path: Path) -> dict[str, Any]:
        candidates = [
            path.parent / "model-info.json",
            path.with_suffix(".json"),
        ]
        for candidate in candidates:
            if candidate.is_file():
                try:
                    data = json.loads(candidate.read_text(encoding="utf-8"))
                    if isinstance(data, dict):
                        return data
                except (OSError, ValueError):
                    continue
        return {}

    def _load_path(self, path: Path) -> LoadedModel:
        model_id = self._id_for(path)
        bundle = load_bundle(path)
        info = self._companion_info(path)
        info.setdefault("file", path.relative_to(self.root).as_posix())
        info.setdefault("name", model_id)
        return LoadedModel(id=model_id, path=path, bundle=bundle, info=info)

    def list_models(self) -> list[dict[str, Any]]:
        entries: list[dict[str, Any]] = []
        with self._lock:
            self._errors.clear()
        for path in self._discover_files():
            model_id = self._id_for(path)
            try:
                with self._lock:
                    loaded = self._cache.get(model_id)
                    if loaded is None or loaded.path != path:
                        loaded = self._load_path(path)
                        self._cache[model_id] = loaded
                entries.append(loaded.slim_info())
            except Exception as error:  # invalid/unreadable bundle must not crash listing
                with self._lock:
                    self._errors[model_id] = f"{type(error).__name__}: {error}"
        return entries

    def get(self, model_id: str | None = None) -> LoadedModel:
        models = self.list_models()
        ids = [entry["id"] for entry in models]
        if not ids:
            details = f" ({self._errors})" if self._errors else ""
            raise FileNotFoundError(
                f"no model bundles found in {self.root}{details}; run `offcourse demo` or "
                "`python scripts/build_web_artifact.py`"
            )
        chosen = model_id
        if chosen is None or chosen == "":
            chosen = "default" if "default" in ids else ids[0]
        if chosen not in ids:
            raise KeyError(
                f"unknown model_id {chosen!r}; available: {', '.join(ids)}"
            )
        with self._lock:
            loaded = self._cache.get(chosen)
        if loaded is None:
            raise FileNotFoundError(f"model bundle disappeared: {chosen}")
        return loaded

    def detail(self, model_id: str) -> dict[str, Any]:
        return self.get(model_id).detail_info()


class ValidationStore:
    """Read committed scientific validation artifacts; never fabricates data."""

    def __init__(self, validation_file: str | Path | None = None) -> None:
        if validation_file is None:
            import os

            env_file = os.environ.get("OFFCOURSE_VALIDATION_FILE")
            if env_file:
                validation_file = env_file
            else:
                cwd = Path.cwd()
                for candidate in (
                    cwd / "docs" / "validation.json",
                    cwd.parent / "docs" / "validation.json",
                ):
                    if candidate.is_file():
                        validation_file = candidate
                        break
                else:
                    validation_file = cwd / "docs" / "validation.json"
        self.path = Path(validation_file).resolve()

    def payload(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {
                "available": False,
                "reason": f"validation artifact not found at {self.path.name}",
                "validation": None,
            }
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            return {
                "available": False,
                "reason": f"validation artifact could not be read: {error}",
                "validation": None,
            }
        return {
            "available": True,
            "reason": None,
            "file": self.path.name,
            "validation": data,
        }


def meta_payload() -> dict[str, Any]:
    from .. import __version__

    return {
        "version": __version__,
        "mission_kinds": list(MISSION_KINDS),
        "anomaly_kinds": list(ANOMALY_KINDS),
        "alt_shapes": list(ALT_SHAPES),
        "alt_source": ALT_SOURCE_NAME,
        "default_seed": DEFAULT_SEED,
        "normal_label": NORMAL,
        "source_modes": SOURCE_MODES,
        "score_definitions": SCORE_DEFINITIONS,
        "live_telemetry_available": False,
        "live_telemetry_note": (
            "No genuine live sensor/PX4 feed is connected. Simulation/independent sessions are "
            "precomputed simulator playback with online causal inference; recording sessions are "
            "telemetry replay."
        ),
    }
