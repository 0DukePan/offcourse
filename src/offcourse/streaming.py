"""Causal, tick-by-tick streaming anomaly detection.

``StreamingDetector`` buffers the most recent telemetry rows, computes the
same 57-feature window vector (and the LSTM sequence tensor) used offline,
and emits one prediction every ``stride`` ticks. Nothing about future ticks is
used, so the same code path runs against a live simulator feed, a replayed
recording, or a future MAVLink/PX4 adapter.
"""

from __future__ import annotations

import copy
from collections import deque
from typing import Any, Mapping

import numpy as np

from .config import NORMAL
from .features import window_feature_vector
from .models import ModelBundle, predict_windows
from .sequences import latest_sequence
from .telemetry import TELEMETRY_COLUMNS


class StreamingDetector:
    """Causal window scorer with supervised detection and span tracking."""

    def __init__(
        self,
        bundle: ModelBundle,
        threshold: float = 0.5,
        window_ticks: int | None = None,
        stride: int | None = None,
    ) -> None:
        if not 0.0 <= float(threshold) <= 1.0:
            raise ValueError("threshold must lie in [0, 1]")
        self.bundle = bundle
        self.threshold = float(threshold)
        self.window_ticks = int(window_ticks if window_ticks is not None else bundle.window_ticks)
        self.stride = int(stride if stride is not None else bundle.window_stride)
        if self.window_ticks < 2:
            raise ValueError("window_ticks must be at least 2")
        if self.stride < 1:
            raise ValueError("stride must be at least 1")
        self._buffer: deque[dict[str, float]] = deque(maxlen=self.window_ticks)
        self.ticks_seen = 0
        self.last_scored_tick: int | None = None
        self.events: list[dict[str, Any]] = []
        self._closed_spans: list[dict[str, Any]] = []
        self._active_span: dict[str, Any] | None = None
        self._active_prob_sum = 0.0

    def reset(self) -> None:
        self._buffer.clear()
        self.ticks_seen = 0
        self.last_scored_tick = None
        self.events = []
        self._closed_spans = []
        self._active_span = None
        self._active_prob_sum = 0.0

    def _finalise_active(self, ongoing: bool) -> None:
        if self._active_span is None:
            return
        span = dict(self._active_span)
        windows = max(1, int(span["windows"]))
        span["mean_anomaly_prob"] = self._active_prob_sum / windows
        span["ongoing"] = ongoing
        if ongoing:
            self._active_span = span
        else:
            self._closed_spans.append(span)
            self._active_span = None
            self._active_prob_sum = 0.0

    def feed(self, row: Mapping[str, float]) -> dict[str, Any] | None:
        """Consume one telemetry tick; return a prediction event when scored."""
        missing = [column for column in TELEMETRY_COLUMNS if column not in row]
        if missing:
            raise ValueError(f"telemetry row missing columns: {', '.join(missing[:4])}")
        self._buffer.append({column: float(row[column]) for column in TELEMETRY_COLUMNS})
        self.ticks_seen += 1
        if len(self._buffer) < self.window_ticks:
            return None
        if (self.ticks_seen - self.window_ticks) % self.stride != 0:
            return None

        columns = {
            column: np.asarray([entry[column] for entry in self._buffer], dtype=float)
            for column in TELEMETRY_COLUMNS
        }
        vector = window_feature_vector(columns).reshape(1, -1)
        X_seq = None
        if self.bundle.temporal is not None:
            X_seq = latest_sequence(
                columns,
                self.window_ticks,
                self.bundle.temporal.sequence_length,
            )
        prediction = predict_windows(self.bundle, vector, X_seq)
        predicted = str(prediction["predicted"][0])
        anomaly_prob = float(prediction["anomaly_prob"][0])
        detected = predicted != NORMAL and anomaly_prob >= self.threshold
        start_s = float(columns["t_s"][0])
        end_s = float(columns["t_s"][-1])
        self.last_scored_tick = self.ticks_seen

        probability_map = {
            str(label): round(float(probability), 6)
            for label, probability in zip(self.bundle.classes, prediction["proba"][0])
        }

        def _score_payload(score: float, threshold: float, detected_flag: bool) -> dict[str, Any]:
            ratio = None if threshold <= 0.0 else round(float(score) / float(threshold), 5)
            return {
                "anomaly_score": round(float(score), 5),
                "threshold": round(float(threshold), 5),
                "score_threshold_ratio": ratio,
                "detected": bool(detected_flag),
            }

        detectors: dict[str, Any] = {
            "supervised": {
                "name": "HistGradientBoostingClassifier (supervised)",
                "label": predicted,
                "anomaly_score": round(anomaly_prob, 5),
                "confidence": round(float(prediction["confidence"][0]), 5),
                "threshold": round(self.threshold, 5),
                "detected": bool(detected),
                "probabilities": probability_map,
            },
            "isolation_forest": {
                "name": "Isolation Forest (normal-only)",
                **_score_payload(
                    float(prediction["iforest_score"][0]),
                    float(self.bundle.iforest_threshold),
                    bool(prediction["iforest_anomaly"][0]),
                ),
            },
        }
        if "autoencoder_score" in prediction and self.bundle.autoencoder_threshold is not None:
            detectors["autoencoder"] = {
                "name": "MLP autoencoder reconstruction error (normal-only)",
                **_score_payload(
                    float(prediction["autoencoder_score"][0]),
                    float(self.bundle.autoencoder_threshold),
                    bool(prediction["autoencoder_anomaly"][0]),
                ),
            }
        if "temporal_score" in prediction and self.bundle.temporal_threshold is not None:
            detectors["temporal"] = {
                "name": "LSTM autoencoder reconstruction error (normal-only)",
                **_score_payload(
                    float(prediction["temporal_score"][0]),
                    float(self.bundle.temporal_threshold),
                    bool(prediction["temporal_anomaly"][0]),
                ),
            }

        event: dict[str, Any] = {
            "tick": int(self.ticks_seen),
            "window_start_s": round(start_s, 3),
            "window_end_s": round(end_s, 3),
            "label": predicted,
            "anomaly_prob": round(anomaly_prob, 5),
            "confidence": round(float(prediction["confidence"][0]), 5),
            "detected": bool(detected),
            "isolation_forest_anomaly": bool(prediction["iforest_anomaly"][0]),
            "detectors": detectors,
        }
        if "autoencoder_anomaly" in prediction:
            event["autoencoder_anomaly"] = bool(prediction["autoencoder_anomaly"][0])
        if "temporal_anomaly" in prediction:
            event["temporal_anomaly"] = bool(prediction["temporal_anomaly"][0])

        if detected:
            active = self._active_span
            if active is not None and active["label"] != predicted:
                self._finalise_active(ongoing=False)
                active = None
            if active is None:
                self._active_span = {
                    "label": predicted,
                    "start_s": round(start_s, 3),
                    "end_s": round(end_s, 3),
                    "windows": 1,
                    "max_anomaly_prob": anomaly_prob,
                    "mean_anomaly_prob": anomaly_prob,
                    "first_detected_s": round(end_s, 3),
                    "ongoing": True,
                }
                self._active_prob_sum = anomaly_prob
            else:
                active["end_s"] = round(max(float(active["end_s"]), end_s), 3)
                active["windows"] = int(active["windows"]) + 1
                active["max_anomaly_prob"] = max(float(active["max_anomaly_prob"]), anomaly_prob)
                self._active_prob_sum += anomaly_prob
                self._active_span = active
        else:
            self._finalise_active(ongoing=False)

        event["active_span"] = self.has_active_span
        self.events.append(event)
        return event

    @property
    def has_active_span(self) -> bool:
        return self._active_span is not None

    @property
    def active_span(self) -> dict[str, Any] | None:
        return copy.deepcopy(self._active_span) if self._active_span is not None else None

    def spans(self) -> list[dict[str, Any]]:
        """All detected spans, with the ongoing one marked ``ongoing``."""
        spans = copy.deepcopy(self._closed_spans)
        if self._active_span is not None:
            span = dict(self._active_span)
            windows = max(1, int(span["windows"]))
            span["mean_anomaly_prob"] = self._active_prob_sum / windows
            span["ongoing"] = True
            spans.append(span)
        for span in spans:
            span["mean_anomaly_prob"] = round(float(span.get("mean_anomaly_prob", 0.0)), 4)
            span["max_anomaly_prob"] = round(float(span.get("max_anomaly_prob", 0.0)), 4)
        return spans

    def finish(self) -> None:
        """Flush any active span once the stream ends."""
        self._finalise_active(ongoing=False)

    def summary(self) -> dict[str, Any]:
        return {
            "ticks_seen": self.ticks_seen,
            "scored_windows": len(self.events),
            "detected_windows": sum(1 for event in self.events if event["detected"]),
            "spans": len(self.spans()),
        }
