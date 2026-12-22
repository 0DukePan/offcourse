"""Event-level detection metrics and per-model span tracking.

Windows are scored at a fixed stride; a detected *span* merges consecutive flagged
windows into one event. These helpers turn causal window flags into spans and
compare spans against ground-truth anomaly intervals. Ground truth is only ever
used here for evaluation—not by the inference pipeline.
"""

from __future__ import annotations

import copy
from typing import Any, Callable, Mapping, Sequence


class SpanTracker:
    """Merge consecutive detected windows into spans for one model branch.

    Used for unsupervised branches (Isolation Forest, autoencoders), which emit
    a boolean anomaly flag per causal window but no fault category. The
    supervised branch uses :class:`offcourse.streaming.StreamingDetector` spans.
    """

    def __init__(self, label: str = "anomaly") -> None:
        self.label = label
        self._closed: list[dict[str, Any]] = []
        self._active: dict[str, Any] | None = None
        self._active_score_sum = 0.0
        self._active_windows = 0

    def reset(self) -> None:
        self._closed = []
        self._active = None
        self._active_score_sum = 0.0
        self._active_windows = 0

    def _finalise(self, ongoing: bool) -> None:
        if self._active is None:
            return
        span = dict(self._active)
        span["windows"] = int(self._active_windows)
        span["mean_score"] = round(self._active_score_sum / max(1, self._active_windows), 5)
        span["ongoing"] = bool(ongoing)
        if ongoing:
            self._active = span
        else:
            self._closed.append(span)
            self._active = None
            self._active_score_sum = 0.0
            self._active_windows = 0

    def update(
        self,
        window_start_s: float,
        window_end_s: float,
        flagged: bool,
        score: float | None = None,
        label: str | None = None,
    ) -> list[dict[str, Any]]:
        score_value = float(score) if score is not None else 0.0
        if flagged:
            span_label = label or self.label
            if self._active is not None and self._active["label"] != span_label:
                self._finalise(ongoing=False)
            if self._active is None:
                self._active = {
                    "label": span_label,
                    "start_s": round(float(window_start_s), 3),
                    "end_s": round(float(window_end_s), 3),
                    "windows": 1,
                    "max_score": round(score_value, 5),
                    "mean_score": round(score_value, 5),
                    "first_detected_s": round(float(window_end_s), 3),
                    "ongoing": True,
                }
                self._active_score_sum = score_value
                self._active_windows = 1
            else:
                self._active["end_s"] = round(
                    max(float(self._active["end_s"]), float(window_end_s)), 3
                )
                self._active["max_score"] = max(float(self._active["max_score"]), score_value)
                self._active["max_score"] = round(float(self._active["max_score"]), 5)
                self._active_windows += 1
                self._active_score_sum += score_value
                self._active["windows"] = self._active_windows
            self._active["mean_score"] = round(
                self._active_score_sum / max(1, self._active_windows), 5
            )
        else:
            self._finalise(ongoing=False)
        return self.spans()

    def finish(self) -> None:
        self._finalise(ongoing=False)
        if self._active is not None:
            self._finalise(ongoing=False)

    def spans(self) -> list[dict[str, Any]]:
        spans = copy.deepcopy(self._closed)
        if self._active is not None:
            active = copy.deepcopy(self._active)
            active["mean_score"] = round(
                self._active_score_sum / max(1, self._active_windows), 5
            )
            active["ongoing"] = True
            spans.append(active)
        return spans


def _span_overlaps(span: Mapping[str, Any], truth: Mapping[str, Any]) -> tuple[bool, float]:
    span_start = float(span.get("start_s", 0.0))
    span_end = float(span.get("end_s", span_start))
    truth_start = float(truth.get("start_s", 0.0))
    truth_end_raw = truth.get("end_s")
    truth_end = float(truth_end_raw) if truth_end_raw is not None else truth_start
    if truth_end <= truth_start:
        truth_end = truth_start + 1e-6
    overlap = max(0.0, min(span_end, truth_end) - max(span_start, truth_start))
    return (span_end > truth_start and span_start < truth_end), float(overlap)


def evaluate_event_detection(
    truths: Sequence[Mapping[str, Any]] | None,
    spans: Sequence[Mapping[str, Any]] | None,
    truth_known: bool = True,
    category_aware: bool = True,
) -> dict[str, Any]:
    """Compare merged detection spans against ground-truth anomaly events.

    Matching is one-to-one by positive time overlap, preferring a category match
    and then the earliest detection. Every extra span (including duplicates that
    overlap an already matched truth) counts as a false-positive span; every
    unmatched truth counts as a missed event.

    Detection latency is defined as ``first_detected_s - truth.start_s`` where
    ``first_detected_s`` is the end timestamp of the first causal window that
    opened the matching span (i.e. the moment that window became available).
    Negative latency means the causal window ended before the injected start.
    """
    span_list = [copy.deepcopy(dict(span)) for span in (spans or [])]
    if not truth_known or truths is None:
        return {
            "available": False,
            "reason": "ground truth is not available for this source",
            "truth_events": None,
            "detected_spans": len(span_list),
            "matched_events": None,
            "event_precision": None,
            "event_recall": None,
            "event_f1": None,
            "category_accuracy": None,
            "false_positive_spans": None,
            "missed_events": None,
            "detection_latencies_s": [],
            "mean_detection_latency_s": None,
            "median_detection_latency_s": None,
        }
    truth_list = [dict(truth) for truth in (truths or [])]
    unmatched_spans = set(range(len(span_list)))
    matches: list[dict[str, Any]] = []
    unmatched_truths: list[int] = []

    for truth_index, truth in enumerate(truth_list):
        truth_kind = truth.get("kind")
        candidates: list[tuple[int, bool, float, float, float]] = []
        for span_index in sorted(unmatched_spans):
            span = span_list[span_index]
            overlaps, overlap_s = _span_overlaps(span, truth)
            if not overlaps:
                continue
            category_match = (
                bool(truth_kind is not None and span.get("label") == truth_kind)
                if category_aware
                else None
            )
            first_detected = float(
                span.get("first_detected_s", span.get("end_s", span.get("start_s", 0.0)))
            )
            candidates.append(
                (
                    span_index,
                    bool(category_match) if category_aware else False,
                    first_detected,
                    float(span.get("start_s", 0.0)),
                    overlap_s,
                )
            )
        if not candidates:
            unmatched_truths.append(truth_index)
            continue
        # Prefer category match when category-aware, then earliest detection,
        # then earliest span start.
        candidates.sort(
            key=lambda item: (
                (not item[1]) if category_aware else False,
                item[2],
                item[3],
                item[0],
            )
        )
        span_index, _preferred_category, first_detected, _span_start, overlap_s = candidates[0]
        unmatched_spans.discard(span_index)
        span = span_list[span_index]
        truth_start = float(truth.get("start_s", 0.0))
        latency = round(first_detected - truth_start, 3)
        matched_category: bool | None = None
        if category_aware and truth_kind is not None:
            matched_category = bool(span.get("label") == truth_kind)
        matches.append(
            {
                "truth_index": truth_index,
                "span_index": span_index,
                "truth_kind": truth_kind,
                "span_label": span.get("label"),
                "category_match": matched_category,
                "latency_s": latency,
                "overlap_s": round(float(overlap_s), 3),
                "first_detected_s": round(first_detected, 3),
                "truth_start_s": round(truth_start, 3),
            }
        )

    matched_count = len(matches)
    span_count = len(span_list)
    truth_count = len(truth_list)
    fp_count = len(unmatched_spans)
    fn_count = len(unmatched_truths)
    precision = matched_count / span_count if span_count > 0 else 0.0
    recall = matched_count / truth_count if truth_count > 0 else None
    if recall is None:
        f1 = None
    elif precision + recall > 0:
        f1 = 2.0 * precision * recall / (precision + recall)
    else:
        f1 = 0.0
    category_matches = [match for match in matches if match["category_match"] is not None]
    category_accuracy = (
        sum(1 for match in category_matches if match["category_match"]) / len(category_matches)
        if category_matches
        else None
    )
    latencies = [float(match["latency_s"]) for match in matches]
    if latencies:
        latencies_sorted = sorted(latencies)
        mid = len(latencies_sorted) // 2
        median_latency = (
            latencies_sorted[mid]
            if len(latencies_sorted) % 2 == 1
            else 0.5 * (latencies_sorted[mid - 1] + latencies_sorted[mid])
        )
        mean_latency = sum(latencies) / len(latencies)
    else:
        median_latency = None
        mean_latency = None

    def _span_summary(index: int) -> dict[str, Any]:
        span = span_list[index]
        return {
            "span_index": index,
            "label": span.get("label"),
            "start_s": span.get("start_s"),
            "end_s": span.get("end_s"),
            "windows": span.get("windows"),
            "first_detected_s": span.get("first_detected_s"),
        }

    return {
        "available": True,
        "reason": None,
        "truth_events": truth_count,
        "detected_spans": span_count,
        "matched_events": matched_count,
        "event_precision": round(float(precision), 5),
        "event_recall": None if recall is None else round(float(recall), 5),
        "event_f1": None if f1 is None else round(float(f1), 5),
        "category_accuracy": (
            None if category_accuracy is None else round(float(category_accuracy), 5)
        ),
        "false_positive_spans": int(fp_count),
        "missed_events": int(fn_count),
        "detection_latencies_s": [round(value, 3) for value in latencies],
        "mean_detection_latency_s": (
            None if mean_latency is None else round(float(mean_latency), 3)
        ),
        "median_detection_latency_s": (
            None if median_latency is None else round(float(median_latency), 3)
        ),
        "matches": matches,
        "unmatched_spans": [_span_summary(index) for index in sorted(unmatched_spans)],
        "unmatched_truths": [
            {
                "truth_index": index,
                "kind": truth_list[index].get("kind"),
                "start_s": truth_list[index].get("start_s"),
                "end_s": truth_list[index].get("end_s"),
            }
            for index in unmatched_truths
        ],
        "definitions": {
            "match": "positive time overlap; one-to-one greedy, category match preferred when category_aware, then earliest detection",
            "category_aware": bool(category_aware),
            "latency_s": "first_detected_s - truth.start_s; first_detected_s is the end time of the first causal window opening the matching span",
            "false_positive_spans": "detected spans that do not match a truth event (including duplicate overlaps)",
            "missed_events": "truth events without an overlapping detected span",
            "event_precision": "matched_events / detected_spans (0 when no spans)",
            "event_recall": "matched_events / truth_events (null when no truth events)",
        },
    }
