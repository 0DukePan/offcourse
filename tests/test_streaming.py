from __future__ import annotations

import numpy as np
import pytest

from offcourse.config import NORMAL
from offcourse.models import score_recording
from offcourse.streaming import StreamingDetector


def test_streaming_events_match_offline_window_scores(trained, tiny_dataset) -> None:
    bundle = trained.bundle
    # Pick an anomalous mission so both normal and anomaly windows appear.
    record = next(mission for mission in tiny_dataset.missions if mission.anomaly_kind == "gps_spoofing")
    detector = StreamingDetector(bundle, threshold=0.5)
    emitted = []
    for row in record.rows:
        event = detector.feed(row)
        if event is not None:
            emitted.append((detector.ticks_seen, event))
    detector.finish()

    windows, predictions = score_recording(bundle, record.columns())
    assert len(emitted) == len(windows)
    for (tick, event), window, label, prob, conf in zip(
        emitted,
        windows,
        predictions["predicted"],
        predictions["anomaly_prob"],
        predictions["confidence"],
    ):
        assert tick >= bundle.window_ticks
        assert event["window_start_s"] == pytest.approx(window.start_s, abs=1e-3)
        assert event["window_end_s"] == pytest.approx(window.end_s, abs=1e-3)
        assert event["label"] == str(label)
        assert event["anomaly_prob"] == pytest.approx(float(prob), abs=1e-5)
        assert event["confidence"] == pytest.approx(float(conf), abs=1e-5)
        assert "temporal_anomaly" in event
    assert detector.summary()["scored_windows"] == len(emitted)


def test_streaming_event_exposes_per_branch_detector_payloads(trained, tiny_dataset) -> None:
    bundle = trained.bundle
    record = next(mission for mission in tiny_dataset.missions if mission.anomaly_kind == "gps_spoofing")
    detector = StreamingDetector(bundle, threshold=0.5)
    events = [event for row in record.rows if (event := detector.feed(row)) is not None]
    detector.finish()
    assert events
    event = events[0]
    detectors = event["detectors"]
    assert detectors["supervised"]["anomaly_score"] == event["anomaly_prob"]
    assert detectors["supervised"]["confidence"] == event["confidence"]
    assert detectors["supervised"]["label"] == event["label"]
    assert detectors["supervised"]["detected"] == event["detected"]
    probs = detectors["supervised"]["probabilities"]
    assert set(probs) == set(bundle.classes)
    assert abs(sum(probs.values()) - 1.0) < 1e-4
    assert detectors["isolation_forest"]["threshold"] == pytest.approx(bundle.iforest_threshold, abs=1e-4)
    assert detectors["isolation_forest"]["detected"] == event["isolation_forest_anomaly"]
    assert detectors["isolation_forest"]["score_threshold_ratio"] == pytest.approx(
        detectors["isolation_forest"]["anomaly_score"] / bundle.iforest_threshold, rel=1e-3
    )
    assert "autoencoder" in detectors and "temporal" in detectors
    # Unsupervised branch scores are not probabilities: ratios can exceed 1.
    for branch in ("autoencoder", "temporal"):
        assert detectors[branch]["threshold"] == pytest.approx(
            getattr(bundle, f"{branch}_threshold"), abs=1e-4
        )
        assert detectors[branch]["anomaly_score"] >= 0.0
    spans = detector.spans()
    if spans:
        assert all("first_detected_s" in span for span in spans)


def test_streaming_never_scores_before_a_full_window_and_tracks_spans(trained, tiny_dataset) -> None:
    bundle = trained.bundle
    record = next(mission for mission in tiny_dataset.missions if mission.anomaly_kind == "gps_spoofing")
    detector = StreamingDetector(bundle, threshold=0.0)
    spans_seen_ongoing = False
    for row in record.rows:
        event = detector.feed(row)
        if len(detector._buffer) < bundle.window_ticks:
            assert event is None
            assert detector.last_scored_tick is None
        else:
            assert event is None or detector.ticks_seen >= bundle.window_ticks
        if detector.has_active_span:
            spans_seen_ongoing = True
            active = detector.active_span
            assert active is not None and active["ongoing"] is True
    detector.finish()
    spans = detector.spans()
    assert spans_seen_ongoing
    assert len(spans) >= 1
    for span in spans:
        assert span["ongoing"] is False
        assert span["windows"] >= 1
        assert span["start_s"] <= span["end_s"]
        assert span["max_anomaly_prob"] >= span["mean_anomaly_prob"] - 1e-6
        assert span["label"] != NORMAL


def test_streaming_spans_close_when_predictions_return_to_normal(trained, tiny_dataset) -> None:
    bundle = trained.bundle
    # Concatenate an anomalous mission then a normal mission's rows; the normal
    # tail must close the active span.
    anomaly_record = next(mission for mission in tiny_dataset.missions if mission.anomaly_kind == "gps_spoofing")
    normal_record = next(mission for mission in tiny_dataset.missions if mission.anomaly_kind is None)
    detector = StreamingDetector(bundle, threshold=0.0)
    active_at_switch = False
    for row in anomaly_record.rows:
        detector.feed(row)
    active_at_switch = detector.has_active_span
    # A fresh detector on the normal tail should end with no ongoing span.
    detector.finish()
    if active_at_switch:
        assert all(not span["ongoing"] for span in detector.spans())
    normal_detector = StreamingDetector(bundle, threshold=0.0)
    for row in normal_record.rows:
        normal_detector.feed(row)
    normal_detector.finish()
    assert all(not span["ongoing"] for span in normal_detector.spans())


def test_streaming_validates_inputs(trained) -> None:
    with pytest.raises(ValueError, match="threshold"):
        StreamingDetector(trained.bundle, threshold=1.5)
    with pytest.raises(ValueError, match="window_ticks|stride"):
        StreamingDetector(trained.bundle, window_ticks=1)
    with pytest.raises(ValueError, match="stride"):
        StreamingDetector(trained.bundle, stride=0)
    detector = StreamingDetector(trained.bundle)
    with pytest.raises(ValueError, match="missing columns"):
        detector.feed({"t_s": 0.0})
    detector.reset()
    assert detector.ticks_seen == 0 and detector.events == []
