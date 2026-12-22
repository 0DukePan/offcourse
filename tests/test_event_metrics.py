from __future__ import annotations

import pytest

from offcourse.event_metrics import SpanTracker, evaluate_event_detection


def test_span_tracker_merges_and_closes_flagged_windows() -> None:
    tracker = SpanTracker()
    tracker.update(0.0, 4.8, flagged=False, score=0.1)
    tracker.update(1.2, 6.0, flagged=True, score=1.5)
    tracker.update(2.4, 7.2, flagged=True, score=2.5)
    assert len(tracker.spans()) == 1
    active = tracker.spans()[0]
    assert active["ongoing"] is True
    assert active["start_s"] == 1.2 and active["end_s"] == 7.2
    assert active["windows"] == 2 and active["max_score"] == 2.5
    assert active["mean_score"] == 2.0 and active["first_detected_s"] == 6.0
    tracker.update(3.6, 8.4, flagged=False)
    tracker.finish()
    spans = tracker.spans()
    assert len(spans) == 1 and spans[0]["ongoing"] is False
    assert spans[0]["first_detected_s"] == 6.0
    # A second event opens after the first closes.
    tracker.update(10.0, 14.8, flagged=True, score=3.0)
    tracker.finish()
    spans = tracker.spans()
    assert len(spans) == 2 and spans[1]["windows"] == 1
    tracker.reset()
    assert tracker.spans() == []


def test_span_tracker_label_change_closes_old_span() -> None:
    tracker = SpanTracker(label="a")
    tracker.update(0.0, 4.8, flagged=True, score=1.0, label="gps_spoofing")
    tracker.update(1.2, 6.0, flagged=True, score=1.0, label="wind_gust")
    spans = tracker.spans()
    assert len(spans) == 2
    assert spans[0]["label"] == "gps_spoofing" and spans[0]["ongoing"] is False
    assert spans[1]["label"] == "wind_gust" and spans[1]["ongoing"] is True


def test_event_metrics_missing_truth_is_explicit() -> None:
    result = evaluate_event_detection(None, [{"label": "x", "start_s": 0, "end_s": 5}])
    assert result["available"] is False
    assert result["event_precision"] is None
    assert "ground truth" in result["reason"]


def test_event_metrics_perfect_match_and_latency() -> None:
    truth = [{"kind": "gps_spoofing", "start_s": 10.0, "end_s": 18.0}]
    spans = [
        {
            "label": "gps_spoofing",
            "start_s": 8.0,
            "end_s": 20.0,
            "windows": 5,
            "first_detected_s": 12.8,
        }
    ]
    result = evaluate_event_detection(truth, spans)
    assert result["available"] is True
    assert result["matched_events"] == 1
    assert result["event_precision"] == 1.0
    assert result["event_recall"] == 1.0
    assert result["event_f1"] == 1.0
    assert result["category_accuracy"] == 1.0
    assert result["false_positive_spans"] == 0
    assert result["missed_events"] == 0
    assert result["detection_latencies_s"] == [2.8]
    assert result["mean_detection_latency_s"] == 2.8


def test_event_metrics_false_alarm_miss_category_mismatch_and_duplicate() -> None:
    truths = [{"kind": "gps_spoofing", "start_s": 10.0, "end_s": 18.0}]
    # Category mismatch span + duplicate overlapping span => one match, one FP.
    spans = [
        {"label": "wind_gust", "start_s": 12.0, "end_s": 20.0, "first_detected_s": 14.0},
        {"label": "gps_spoofing", "start_s": 13.0, "end_s": 19.0, "first_detected_s": 11.0},
    ]
    result = evaluate_event_detection(truths, spans)
    assert result["matched_events"] == 1
    assert result["false_positive_spans"] == 1
    assert result["missed_events"] == 0
    assert result["event_precision"] == 0.5
    assert result["event_recall"] == 1.0
    # Category-aware matching prefers gps_spoofing even if detected later.
    assert result["matches"][0]["span_label"] == "gps_spoofing"
    assert result["category_accuracy"] == 1.0

    missed = evaluate_event_detection(truths, [{"label": "gps_spoofing", "start_s": 20.0, "end_s": 22.0, "first_detected_s": 22.0}])
    assert missed["matched_events"] == 0
    assert missed["missed_events"] == 1
    assert missed["false_positive_spans"] == 1
    assert missed["event_recall"] == 0.0
    assert missed["detection_latencies_s"] == []


def test_event_metrics_known_no_anomaly_counts_false_positives() -> None:
    result = evaluate_event_detection([], [{"label": "wind_gust", "start_s": 1.0, "end_s": 5.0, "first_detected_s": 5.0}])
    assert result["available"] is True
    assert result["truth_events"] == 0
    assert result["matched_events"] == 0
    assert result["event_precision"] == 0.0
    assert result["event_recall"] is None
    assert result["event_f1"] is None
    assert result["false_positive_spans"] == 1
    assert result["missed_events"] == 0
    empty = evaluate_event_detection([], [])
    assert empty["available"] is True and empty["detected_spans"] == 0


def test_event_metrics_negative_latency_when_early_window_opens_before_truth_start() -> None:
    truth = [{"kind": "waypoint_skip", "start_s": 10.0, "end_s": 12.5}]
    spans = [{"label": "waypoint_skip", "start_s": 5.4, "end_s": 12.0, "first_detected_s": 9.0}]
    result = evaluate_event_detection(truth, spans)
    assert result["matched_events"] == 1
    assert result["detection_latencies_s"] == [-1.0]
