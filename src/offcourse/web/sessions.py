"""Causal mission sessions: deterministic seek/rebuild, controls, WS publishing."""

from __future__ import annotations

import asyncio
import bisect
import copy
import uuid
from typing import Any

from ..adapters import PreparedMission, SOURCE_MODES
from ..event_metrics import SpanTracker, evaluate_event_detection
from ..explanations import SCORE_DEFINITIONS, build_explanation, operational_severity
from ..navigation import compute_navigation_metrics
from ..streaming import StreamingDetector
from ..telemetry import TELEMETRY_COLUMNS
from .models_registry import LoadedModel, ModelRegistry
from .recordings import RecordingStore
from .schemas import SessionControlRequest, SessionCreateRequest
from .sources import prepare_mission

MAX_TELEMETRY_HISTORY = 5000
MAX_PREDICTIONS = 2000
MAX_SUBSCRIBER_QUEUE = 1024
MAX_SESSIONS = 30

UNSUPERVISED_BRANCHES = ("isolation_forest", "autoencoder", "temporal")


class MissionSession:
    """One mission replay/stream with causal online inference and deterministic controls."""

    def __init__(
        self,
        session_id: str,
        prepared: PreparedMission,
        model: LoadedModel,
        config: dict[str, Any],
    ) -> None:
        if not prepared.rows:
            raise ValueError("prepared mission has no telemetry rows")
        self.id = session_id
        self.prepared = prepared
        self.model = model
        self.bundle = model.bundle
        self.model_info = model.slim_info()
        self.config_payload = copy.deepcopy(config)
        self.speed = float(config.get("speed", 1.0))
        self.threshold = float(config.get("threshold", 0.5))
        self.autoplay = bool(config.get("autoplay", True))
        self._rows = prepared.rows
        self._times = [float(row["t_s"]) for row in self._rows]
        self._true_positions = (
            prepared.sim_truth_positions if prepared.has_physical_truth else None
        )
        self._plan_waypoints = copy.deepcopy(prepared.plan_waypoints)
        self._truth_known = bool(prepared.truth_known)
        self._truth_events: list[dict[str, Any]] = []
        if self._truth_known and prepared.truth and prepared.truth.get("injected"):
            truth = prepared.truth
            if truth.get("kind") is not None and truth.get("start_s") is not None:
                end_s = truth.get("end_s")
                self._truth_events = [
                    {
                        "kind": truth["kind"],
                        "start_s": float(truth["start_s"]),
                        "end_s": float(end_s) if end_s is not None else float(truth["start_s"]),
                    }
                ]
        self._truth_public = self._build_truth_public()

        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._seq = 0
        self._generation = 0
        self._task: asyncio.Task[Any] | None = None
        self._resume_event = asyncio.Event()
        self._resume_event.set()
        self._paused = not self.autoplay
        self._status = "running" if self.autoplay else "paused"
        self._summary: dict[str, Any] | None = None
        self._last_error: str | None = None
        self._reset_inference_state()

    # ------------------------------------------------------------------
    # State setup/reset
    # ------------------------------------------------------------------

    def _available_branch_keys(self) -> list[str]:
        branches: list[str] = ["isolation_forest"]
        if self.bundle.autoencoder is not None and self.bundle.autoencoder_threshold is not None:
            branches.append("autoencoder")
        if self.bundle.temporal is not None and self.bundle.temporal_threshold is not None:
            branches.append("temporal")
        return branches

    def _branch_threshold(self, branch: str) -> float | None:
        if branch == "isolation_forest":
            return float(self.bundle.iforest_threshold)
        if branch == "autoencoder":
            return (
                None
                if self.bundle.autoencoder_threshold is None
                else float(self.bundle.autoencoder_threshold)
            )
        if branch == "temporal":
            return (
                None
                if self.bundle.temporal_threshold is None
                else float(self.bundle.temporal_threshold)
            )
        return None

    def _reset_inference_state(self) -> None:
        self._detector = StreamingDetector(self.bundle, threshold=self.threshold)
        self._branch_keys = self._available_branch_keys()
        self._branch_trackers = {
            branch: SpanTracker(label="anomaly") for branch in self._branch_keys
        }
        self._history: list[dict[str, Any]] = []
        self._predictions: list[dict[str, Any]] = []
        self._spans: list[dict[str, Any]] = []
        self._model_spans: dict[str, list[dict[str, Any]]] = {}
        self._model_metrics: dict[str, dict[str, Any]] = {}
        self._event_metrics: dict[str, Any] | None = None
        self._navigation: dict[str, Any] | None = None
        self._current_index = -1
        self._current_entry: dict[str, Any] | None = None
        self._event_sequence = 0
        self._branch_window_counts: dict[str, int] = {
            "supervised": 0,
            **{branch: 0 for branch in self._branch_keys},
        }
        self._summary = None
        self._last_error = None

    # ------------------------------------------------------------------
    # Truth markers (separate metadata; never passed to the detector)
    # ------------------------------------------------------------------

    def _build_truth_public(self) -> dict[str, Any] | None:
        if not self._truth_known or self.prepared.truth is None:
            return None
        truth = copy.deepcopy(self.prepared.truth)
        truth["truth_known"] = True
        if truth.get("injected") and truth.get("start_s") is not None:
            start_s = float(truth["start_s"])
            end_raw = truth.get("end_s")
            end_s = float(end_raw) if end_raw is not None else start_s
            middle = 0.5 * (start_s + end_s) if end_s > start_s else start_s
            idx = bisect.bisect_right(self._times, middle + 1e-6) - 1
            idx = max(0, min(idx, len(self._rows) - 1))
            row = self._rows[idx]
            physical = (
                self._true_positions[idx]
                if self._true_positions is not None and idx < len(self._true_positions)
                else None
            )
            if physical is not None:
                truth["anchor"] = {
                    "tick": idx,
                    "t_s": round(float(row["t_s"]), 3),
                    "x_m": round(float(physical[0]), 3),
                    "y_m": round(float(physical[1]), 3),
                    "alt_m": round(float(physical[2]), 3),
                    "coordinate_source": "simulator_physical_truth",
                    "measured_gps_position": {
                        "x_m": round(float(row["x_m"]), 3),
                        "y_m": round(float(row["y_m"]), 3),
                        "alt_m": round(float(row["alt_m"]), 3),
                    },
                }
            else:
                truth["anchor"] = {
                    "tick": idx,
                    "t_s": round(float(row["t_s"]), 3),
                    "x_m": round(float(row["x_m"]), 3),
                    "y_m": round(float(row["y_m"]), 3),
                    "alt_m": round(float(row["alt_m"]), 3),
                    "coordinate_source": "recorded_telemetry_position_truth_label",
                    "measured_gps_position": None,
                }
        return truth

    # ------------------------------------------------------------------
    # Anchor/enrichment helpers
    # ------------------------------------------------------------------

    def _anchor_for_index(self, index: int) -> dict[str, Any]:
        idx = max(0, min(int(index), len(self._rows) - 1))
        row = self._rows[idx]
        anchor: dict[str, Any] = {
            "tick": idx,
            "t_s": round(float(row["t_s"]), 3),
            "x_m": round(float(row["x_m"]), 3),
            "y_m": round(float(row["y_m"]), 3),
            "alt_m": round(float(row["alt_m"]), 3),
            "coordinate_source": "measured_gps_telemetry",
            "sim_truth_position": None,
        }
        if self._true_positions is not None and idx < len(self._true_positions):
            tx, ty, tz = self._true_positions[idx]
            anchor["sim_truth_position"] = {
                "x_m": round(float(tx), 3),
                "y_m": round(float(ty), 3),
                "alt_m": round(float(tz), 3),
            }
        return anchor

    def _anchor_for_time(self, time_s: float, upto_index: int) -> dict[str, Any]:
        limit = max(0, min(int(upto_index), len(self._rows) - 1))
        idx = bisect.bisect_right(self._times, float(time_s) + 1e-6, 0, limit + 1) - 1
        if idx < 0:
            idx = 0
        return self._anchor_for_index(idx)

    def _enrich_spans(
        self, raw_spans: list[dict[str, Any]], branch: str, upto_index: int
    ) -> list[dict[str, Any]]:
        threshold = self._branch_threshold(branch)
        enriched: list[dict[str, Any]] = []
        for raw in raw_spans:
            span = copy.deepcopy(raw)
            detected_time = float(
                span.get("first_detected_s", span.get("end_s", span.get("start_s", 0.0)))
            )
            span["anchor"] = self._anchor_for_time(detected_time, upto_index)
            span["model"] = branch
            if branch == "supervised":
                span["threshold"] = round(float(self.threshold), 5)
                span["severity"] = operational_severity(
                    span.get("max_anomaly_prob"),
                    persistence_windows=int(span.get("windows", 1)),
                    is_detection=True,
                )
            else:
                span["threshold"] = None if threshold is None else round(float(threshold), 5)
                if threshold is not None and threshold > 0:
                    span["max_score_ratio"] = round(
                        float(span.get("max_score", 0.0)) / float(threshold), 5
                    )
                    span["mean_score_ratio"] = round(
                        float(span.get("mean_score", 0.0)) / float(threshold), 5
                    )
                else:
                    span["max_score_ratio"] = None
                    span["mean_score_ratio"] = None
            enriched.append(span)
        return enriched

    def _refresh_analytics(self, upto_index: int | None = None) -> None:
        limit = self._current_index if upto_index is None else upto_index
        spans = self._enrich_spans(self._detector.spans(), "supervised", limit)
        model_spans: dict[str, list[dict[str, Any]]] = {"supervised": spans}
        for branch, tracker in self._branch_trackers.items():
            model_spans[branch] = self._enrich_spans(tracker.spans(), branch, limit)
        truths = self._truth_events if self._truth_known else None
        model_metrics: dict[str, dict[str, Any]] = {}
        for branch, branch_spans in model_spans.items():
            model_metrics[branch] = evaluate_event_detection(
                truths,
                branch_spans,
                truth_known=self._truth_known,
                category_aware=(branch == "supervised"),
            )
        self._spans = spans
        self._model_spans = model_spans
        self._model_metrics = model_metrics
        self._event_metrics = model_metrics.get("supervised")

    # ------------------------------------------------------------------
    # Deterministic causal tick consumption
    # ------------------------------------------------------------------

    def _advance_one(self, index: int) -> tuple[dict[str, Any], dict[str, Any] | None]:
        row = self._rows[index]
        previous = self._rows[index - 1] if index > 0 else None
        truth_pos = (
            self._true_positions[index]
            if self._true_positions is not None and index < len(self._true_positions)
            else None
        )
        # 1. Causal inference sees ONLY this newly arrived measured row.
        event = self._detector.feed(row)

        # 2. Display/navigation metrics are computed after inference; sim truth
        #    is included only as an explicitly labeled simulation-only error.
        navigation = compute_navigation_metrics(
            row,
            self._plan_waypoints,
            previous_row=previous,
            sim_truth_position=truth_pos,
        )
        entry: dict[str, Any] = {
            "tick": int(index),
            "t_s": round(float(row["t_s"]), 3),
            "row": {column: float(row[column]) for column in TELEMETRY_COLUMNS},
            "sim_truth_position": (
                None
                if truth_pos is None
                else {
                    "x_m": round(float(truth_pos[0]), 3),
                    "y_m": round(float(truth_pos[1]), 3),
                    "alt_m": round(float(truth_pos[2]), 3),
                }
            ),
            "navigation": navigation,
        }
        self._history.append(entry)
        if len(self._history) > MAX_TELEMETRY_HISTORY:
            del self._history[: len(self._history) - MAX_TELEMETRY_HISTORY]
        self._current_index = index
        self._current_entry = entry
        self._navigation = navigation

        if event is None:
            return entry, None

        for branch, tracker in self._branch_trackers.items():
            payload = event["detectors"].get(branch)
            if payload is not None:
                tracker.update(
                    event["window_start_s"],
                    event["window_end_s"],
                    bool(payload.get("detected")),
                    score=payload.get("anomaly_score"),
                )
        for branch, payload in event["detectors"].items():
            if branch in self._branch_window_counts and payload.get("detected"):
                self._branch_window_counts[branch] += 1

        active = self._detector.active_span
        persistence = (
            int(active.get("windows", 1))
            if event["detected"] and active is not None and active.get("label") == event["label"]
            else 1
        )
        window_start_index = max(0, index - self._detector.window_ticks + 1)
        window_rows = self._rows[window_start_index:index + 1]
        explanation = build_explanation(
            label=event["label"],
            window_rows=window_rows,
            bundle_metadata=self.bundle.metadata,
            plan_waypoints=self._plan_waypoints,
            anomaly_score=event["anomaly_prob"],
            confidence=event["confidence"],
            persistence_windows=persistence,
            class_probabilities=event["detectors"]["supervised"].get("probabilities"),
            is_detection=bool(event["detected"]),
        )
        enriched = dict(event)
        enriched["event_index"] = self._event_sequence
        enriched["explanation"] = explanation
        enriched["severity"] = explanation["severity"]
        enriched["anchor"] = self._anchor_for_index(index)
        enriched["window_ticks"] = self._detector.window_ticks
        self._event_sequence += 1
        self._predictions.append(enriched)
        if len(self._predictions) > MAX_PREDICTIONS:
            del self._predictions[: len(self._predictions) - MAX_PREDICTIONS]

        self._refresh_analytics(upto_index=index)
        prediction_payload = {
            "prediction": copy.deepcopy(enriched),
            "spans": self._spans,
            "model_spans": self._model_spans,
            "model_metrics": self._model_metrics,
            "event_metrics": self._event_metrics,
        }
        return entry, prediction_payload

    # ------------------------------------------------------------------
    # Snapshot / summary / messages
    # ------------------------------------------------------------------

    def _build_summary(self) -> dict[str, Any]:
        detector_summary = self._detector.summary()
        return {
            "status": "completed",
            "session_id": self.id,
            "source": self.prepared.source,
            "source_mode": self.prepared.source_mode,
            "model_id": self.model.id,
            "ticks": len(self._rows),
            "duration_s": self.prepared.duration_s,
            "telemetry_history_retained": len(self._history),
            "scored_windows": int(detector_summary["scored_windows"]),
            "detected_windows": int(detector_summary["detected_windows"]),
            "detected_spans": len(self._spans),
            "model_window_detections": copy.deepcopy(self._branch_window_counts),
            "model_span_counts": {
                branch: len(spans) for branch, spans in self._model_spans.items()
            },
            "model_metrics": copy.deepcopy(self._model_metrics),
            "event_metrics": copy.deepcopy(self._event_metrics),
            "truth_known": self._truth_known,
            "truth_injected": bool(self._truth_events),
            "truth": copy.deepcopy(self._truth_public),
            "retained_predictions": len(self._predictions),
            "score_definitions": SCORE_DEFINITIONS,
            "limitations": [
                "Synthetic or replayed telemetry; not real-flight validation.",
                "Telemetry source mode: " + self.prepared.source_mode,
                "Supervised anomaly probability and confidence are uncalibrated model outputs.",
                "Operational severity is a heuristic display value.",
                "Motors are normalized motor output (0-1), not RPM.",
            ],
        }

    def snapshot(self) -> dict[str, Any]:
        current_t = (
            round(float(self._rows[self._current_index]["t_s"]), 3)
            if 0 <= self._current_index < len(self._rows)
            else 0.0
        )
        return copy.deepcopy(
            {
                "session_id": self.id,
                "title": self.prepared.title,
                "source": self.prepared.source,
                "source_mode": self.prepared.source_mode,
                "source_description": self.prepared.source_description,
                "source_mode_note": SOURCE_MODES.get(
                    self.prepared.source_mode, self.prepared.source_mode
                ),
                "metadata": copy.deepcopy(self.prepared.metadata),
                "config": copy.deepcopy(self.config_payload),
                "model": copy.deepcopy(self.model_info),
                "plan_waypoints": self._plan_waypoints,
                "has_physical_truth": self._true_positions is not None,
                "truth": self._truth_public,
                "truth_known": self._truth_known,
                "status": self._status,
                "paused": self._paused,
                "speed": self.speed,
                "threshold": self.threshold,
                "tick": int(self._current_index),
                "tick_count": len(self._rows),
                "t_s": current_t,
                "duration_s": self.prepared.duration_s,
                "generation": self._generation,
                "last_seq": self._seq,
                "telemetry_history": self._history,
                "predictions": self._predictions,
                "current_telemetry": self._current_entry,
                "navigation": self._navigation,
                "spans": self._spans,
                "model_spans": self._model_spans,
                "model_metrics": self._model_metrics,
                "event_metrics": self._event_metrics,
                "summary": self._summary,
                "last_error": self._last_error,
                "score_definitions": SCORE_DEFINITIONS,
                "telemetry_buffer_limits": {
                    "max_telemetry_history": MAX_TELEMETRY_HISTORY,
                    "max_predictions": MAX_PREDICTIONS,
                },
            }
        )

    def list_summary(self) -> dict[str, Any]:
        return {
            "session_id": self.id,
            "title": self.prepared.title,
            "source": self.prepared.source,
            "source_mode": self.prepared.source_mode,
            "model_id": self.model.id,
            "status": self._status,
            "paused": self._paused,
            "speed": self.speed,
            "tick": self._current_index,
            "tick_count": len(self._rows),
            "duration_s": self.prepared.duration_s,
            "detected_spans": len(self._spans),
            "summary_available": self._summary is not None,
        }

    def snapshot_message(self) -> dict[str, Any]:
        return {
            "type": "snapshot",
            "seq": self._seq,
            "generation": self._generation,
            "session_id": self.id,
            "data": self.snapshot(),
        }

    def _control_payload(self) -> dict[str, Any]:
        return {
            "status": self._status,
            "paused": self._paused,
            "speed": self.speed,
            "threshold": self.threshold,
            "tick": self._current_index,
            "tick_count": len(self._rows),
            "generation": self._generation,
            "summary_available": self._summary is not None,
        }

    def _send_envelope(self, envelope: dict[str, Any]) -> None:
        for queue in list(self._subscribers):
            try:
                if queue.full():
                    try:
                        queue.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                queue.put_nowait(envelope)
            except Exception:
                self._subscribers.discard(queue)

    def _publish(self, message_type: str, data: Any) -> None:
        self._seq += 1
        self._send_envelope(
            {
                "type": message_type,
                "seq": self._seq,
                "generation": self._generation,
                "session_id": self.id,
                "data": data,
            }
        )

    def _publish_snapshot(self, message_type: str) -> dict[str, Any]:
        self._seq += 1
        snapshot = self.snapshot()
        snapshot["last_seq"] = self._seq
        envelope = {
            "type": message_type,
            "seq": self._seq,
            "generation": self._generation,
            "session_id": self.id,
            "data": snapshot,
        }
        self._send_envelope(envelope)
        return snapshot

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=MAX_SUBSCRIBER_QUEUE)
        self._subscribers.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscribers.discard(queue)

    @property
    def subscriber_count(self) -> int:
        return len(self._subscribers)

    # ------------------------------------------------------------------
    # Lifecycle and controls
    # ------------------------------------------------------------------

    async def start(self) -> None:
        if self.autoplay:
            self._paused = False
            self._resume_event.set()
            self._status = "running"
            self._ensure_task(0)
        else:
            self._paused = True
            self._resume_event.clear()
            self._status = "paused"

    def _ensure_task(self, start_index: int) -> None:
        if self._task is not None and not self._task.done():
            return
        self._task = asyncio.create_task(
            self._run_loop(start_index, self._generation), name=f"offcourse-session-{self.id}"
        )

    async def _cancel_task(self) -> None:
        task = self._task
        self._task = None
        if task is None or task.done():
            return
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        except Exception:
            pass

    async def _wait_sim_dt(self, sim_dt: float, generation: int) -> bool:
        if sim_dt <= 0.0:
            return generation == self._generation and self._status != "stopped"
        loop = asyncio.get_running_loop()
        remaining = float(sim_dt)
        last_wall = loop.time()
        while remaining > 1e-9:
            if generation != self._generation or self._status == "stopped":
                return False
            if self._paused:
                await self._resume_event.wait()
                if generation != self._generation:
                    return False
                last_wall = loop.time()
                continue
            current_speed = max(self.speed, 0.05)
            step = min(0.03, remaining / current_speed)
            await asyncio.sleep(max(step, 0.001))
            now = loop.time()
            elapsed_wall = now - last_wall
            last_wall = now
            if generation != self._generation or self._status == "stopped":
                return False
            if not self._paused:
                remaining -= elapsed_wall * self.speed
        return True

    async def _run_loop(self, start_index: int, generation: int) -> None:
        try:
            if start_index > 0:
                if start_index < len(self._rows):
                    sim_dt = max(0.0, self._times[start_index] - self._times[start_index - 1])
                    if not await self._wait_sim_dt(sim_dt, generation):
                        return
            for index in range(start_index, len(self._rows)):
                if generation != self._generation:
                    return
                while self._paused and generation == self._generation:
                    await self._resume_event.wait()
                if generation != self._generation:
                    return
                entry, prediction = self._advance_one(index)
                if generation != self._generation:
                    return
                self._publish("telemetry", entry)
                if prediction is not None:
                    self._publish("prediction", prediction)
                if index + 1 < len(self._rows):
                    sim_dt = max(0.0, self._times[index + 1] - self._times[index])
                    if not await self._wait_sim_dt(sim_dt, generation):
                        return
            if generation != self._generation:
                return
            self._finalize_state()
            self._publish(
                "mission_complete",
                {
                    "summary": self._summary,
                    "spans": self._spans,
                    "model_spans": self._model_spans,
                    "model_metrics": self._model_metrics,
                    "event_metrics": self._event_metrics,
                    "truth": self._truth_public,
                    "truth_known": self._truth_known,
                },
            )
        except asyncio.CancelledError:
            return
        except Exception as error:  # keep server alive, report cleanly
            self._last_error = f"{type(error).__name__}: {error}"
            self._status = "error"
            self._paused = True
            self._publish("error", {"code": "session_error", "message": self._last_error})

    def _finalize_state(self) -> None:
        self._detector.finish()
        for tracker in self._branch_trackers.values():
            tracker.finish()
        self._refresh_analytics(upto_index=max(0, self._current_index))
        self._status = "completed"
        self._paused = False
        self._resume_event.set()
        self._summary = self._build_summary()

    async def pause(self) -> dict[str, Any]:
        if self._status in ("completed", "stopped", "error"):
            raise ValueError(f"cannot pause a {self._status} session")
        if self._paused:
            return self.snapshot()
        self._paused = True
        self._status = "paused"
        self._resume_event.clear()
        self._publish("control", self._control_payload())
        return self.snapshot()

    async def resume(self) -> dict[str, Any]:
        if self._status in ("completed", "stopped", "error"):
            raise ValueError(f"cannot resume a {self._status} session")
        if not self._paused:
            return self.snapshot()
        self._paused = False
        self._status = "running"
        self._resume_event.set()
        if self._task is None or self._task.done():
            if self._current_index + 1 < len(self._rows):
                self._ensure_task(self._current_index + 1)
            elif self._current_index >= len(self._rows) - 1:
                self._finalize_state()
        self._publish("control", self._control_payload())
        return self.snapshot()

    async def set_speed(self, speed: float) -> dict[str, Any]:
        if self._status in ("completed", "stopped", "error"):
            raise ValueError(f"cannot change speed on a {self._status} session")
        value = float(speed)
        if not 0.05 <= value <= 32.0:
            raise ValueError("speed must lie in [0.05, 32.0]")
        self.speed = value
        self._publish("control", self._control_payload())
        return self.snapshot()

    async def restart(self) -> dict[str, Any]:
        await self._cancel_task()
        self._generation += 1
        self._reset_inference_state()
        self._paused = not self.autoplay
        self._status = "running" if self.autoplay else "paused"
        if self.autoplay:
            self._resume_event.set()
        else:
            self._resume_event.clear()
        snapshot = self._publish_snapshot("session_reset")
        if self.autoplay:
            self._ensure_task(0)
        return snapshot

    def _target_index(self, tick: int | None, t_s: float | None) -> int:
        count = len(self._rows)
        if tick is not None:
            index = int(tick)
            if index < 0 or index >= count:
                raise ValueError(f"tick must lie in [0, {count - 1}]")
            return index
        if t_s is not None:
            value = float(t_s)
            if value < self._times[0] - 1e-9 or value > self._times[-1] + 1e-9:
                raise ValueError(
                    f"t_s must lie in [{self._times[0]}, {self._times[-1]}]"
                )
            index = bisect.bisect_right(self._times, value + 1e-9) - 1
            return max(0, min(index, count - 1))
        raise ValueError("seek requires tick or t_s")

    def _rebuild_prefix(self, target_index: int) -> None:
        self._reset_inference_state()
        for index in range(0, target_index + 1):
            self._advance_one(index)
        self._current_index = target_index
        self._current_entry = self._history[-1] if self._history else None

    async def seek(self, tick: int | None = None, t_s: float | None = None) -> dict[str, Any]:
        if self._status in ("stopped", "error"):
            raise ValueError(f"cannot seek a {self._status} session")
        target = self._target_index(tick, t_s)
        was_running = self._status == "running"
        await self._cancel_task()
        self._generation += 1
        self._rebuild_prefix(target)
        if target >= len(self._rows) - 1:
            self._finalize_state()
            snapshot = self._publish_snapshot("session_reset")
            return snapshot
        self._paused = not was_running
        self._status = "running" if was_running else "paused"
        if was_running:
            self._resume_event.set()
        else:
            self._resume_event.clear()
        snapshot = self._publish_snapshot("session_reset")
        if was_running:
            self._ensure_task(target + 1)
        return snapshot

    async def stop(self) -> dict[str, Any]:
        await self._cancel_task()
        self._generation += 1
        self._status = "stopped"
        self._paused = True
        self._resume_event.clear()
        self._publish("control", self._control_payload())
        return self.snapshot()

    async def apply_control(self, control: SessionControlRequest) -> dict[str, Any]:
        action = control.action
        if action == "pause":
            return await self.pause()
        if action == "resume":
            return await self.resume()
        if action == "restart":
            return await self.restart()
        if action == "seek":
            return await self.seek(tick=control.tick, t_s=control.t_s)
        if action == "speed":
            if control.speed is None:
                raise ValueError("speed action requires speed")
            return await self.set_speed(control.speed)
        if action == "stop":
            return await self.stop()
        raise ValueError(f"unknown control action {action!r}")


class SessionManager:
    """Own all mission sessions and wire model registry / recording store."""

    def __init__(
        self,
        registry: ModelRegistry,
        recording_store: RecordingStore,
    ) -> None:
        self.registry = registry
        self.recording_store = recording_store
        self._sessions: dict[str, MissionSession] = {}
        self._order: list[str] = []

    def create_session(self, request: SessionCreateRequest) -> MissionSession:
        if len(self._sessions) >= MAX_SESSIONS:
            self._evict_oldest()
        config = request.model_dump()
        model = self.registry.get(request.model_id)
        prepared = prepare_mission(config, self.recording_store)
        session_id = uuid.uuid4().hex[:12]
        session = MissionSession(session_id, prepared, model, config)
        self._sessions[session_id] = session
        self._order.append(session_id)
        return session

    def _evict_oldest(self) -> None:
        for session_id in list(self._order):
            session = self._sessions.get(session_id)
            if session is not None and session._status in ("completed", "stopped", "error"):
                self._order.remove(session_id)
                del self._sessions[session_id]
                return
        # If every session is still active, refuse silently by dropping the oldest completed mix.
        oldest = self._order.pop(0)
        self._sessions.pop(oldest, None)

    def get(self, session_id: str) -> MissionSession:
        session = self._sessions.get(session_id)
        if session is None:
            raise KeyError(f"session not found: {session_id}")
        return session

    def list_sessions(self) -> list[dict[str, Any]]:
        return [
            self._sessions[session_id].list_summary()
            for session_id in self._order
            if session_id in self._sessions
        ]

    async def delete(self, session_id: str) -> None:
        session = self.get(session_id)
        await session.stop()
        self._sessions.pop(session_id, None)
        if session_id in self._order:
            self._order.remove(session_id)

    async def shutdown(self) -> None:
        for session in list(self._sessions.values()):
            await session._cancel_task()
        self._sessions.clear()
        self._order.clear()
