from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from offcourse.models import load_bundle, save_bundle
from offcourse.web.app import create_app
from offcourse.web.sessions import MAX_SUBSCRIBER_QUEUE

REPO = Path(__file__).resolve().parents[1]
MODEL_DIR = REPO / "artifacts" / "models"
VALIDATION_FILE = REPO / "docs" / "validation.json"


def _create(client: TestClient, **overrides) -> dict:
    payload = {
        "source": "simulation",
        "mission_kind": "orbit",
        "anomaly_kind": "gps_spoofing",
        "seed": 20261220,
        "model_id": "default",
        "speed": 8.0,
        "autoplay": False,
    }
    payload.update(overrides)
    response = client.post("/api/sessions", json=payload)
    assert response.status_code == 200, response.text
    return response.json()


def test_seek_by_time_maps_to_latest_row_with_t_s_at_or_before_target(tmp_path: Path) -> None:
    app = create_app(model_dir=MODEL_DIR, data_dir=tmp_path, validation_file=VALIDATION_FILE)
    with TestClient(app) as client:
        session = _create(client)
        sid = session["session_id"]
        session_obj = client.app.state.manager.get(sid)
        times = session_obj._times
        assert len(times) > 50
        target = 40
        between = 0.5 * (times[target] + times[target + 1])

        resp = client.post(
            f"/api/sessions/{sid}/control", json={"action": "seek", "t_s": between}
        )
        assert resp.status_code == 200, resp.text
        state = resp.json()
        assert state["tick"] == target
        assert state["t_s"] == pytest.approx(round(times[target], 3), abs=1e-3)
        assert state["status"] == "paused"

        # Exact row time, and immediately above the next row time, follow
        # `latest row with t_s <= target` (bisect_right), not interpolation.
        exact = client.post(
            f"/api/sessions/{sid}/control", json={"action": "seek", "t_s": times[target]}
        ).json()
        assert exact["tick"] == target
        next_row = client.post(
            f"/api/sessions/{sid}/control",
            json={"action": "seek", "t_s": times[target + 1] + 1e-4},
        ).json()
        assert next_row["tick"] == target + 1

        # Deterministic: the same time target reproduces the same tick and prefix.
        again = client.post(
            f"/api/sessions/{sid}/control", json={"action": "seek", "t_s": between}
        ).json()
        assert again["tick"] == state["tick"]
        assert again["predictions"] == state["predictions"]
        assert again["telemetry_history"] == state["telemetry_history"]

        out_of_range = client.post(
            f"/api/sessions/{sid}/control",
            json={"action": "seek", "t_s": times[-1] + 5.0},
        )
        assert out_of_range.status_code == 400
        before_start = client.post(
            f"/api/sessions/{sid}/control",
            json={"action": "seek", "t_s": times[0] - 5.0},
        )
        assert before_start.status_code == 400
        missing_target = client.post(
            f"/api/sessions/{sid}/control", json={"action": "seek"}
        )
        assert missing_target.status_code == 400
        assert client.delete(f"/api/sessions/{sid}").status_code == 200


def test_bundle_without_optional_branches_is_reported_honestly(tmp_path: Path) -> None:
    model_root = tmp_path / "models"
    bundle = load_bundle(MODEL_DIR / "default" / "model.joblib")
    minimal = replace(
        bundle,
        autoencoder=None,
        autoencoder_threshold=None,
        temporal=None,
        temporal_threshold=None,
    )
    save_bundle(model_root / "minimal" / "model.joblib", minimal)
    broken = model_root / "broken" / "model.joblib"
    broken.parent.mkdir(parents=True, exist_ok=True)
    broken.write_bytes(b"this is not a joblib model bundle")

    app = create_app(
        model_dir=model_root,
        data_dir=tmp_path / "data",
        validation_file=tmp_path / "missing-validation.json",
    )
    with TestClient(app) as client:
        listing = client.get("/api/models").json()
        assert [entry["id"] for entry in listing["models"]] == ["minimal"]
        assert "broken" in listing["errors"]
        entry = listing["models"][0]
        assert entry["branches"] == {
            "supervised": True,
            "isolation_forest": True,
            "autoencoder": False,
            "temporal": False,
        }
        assert entry["thresholds"]["autoencoder"] is None
        assert entry["thresholds"]["temporal"] is None
        detail = client.get("/api/models/minimal").json()
        assert detail["feature_importance"] == []
        assert detail["training_summary"] is None
        assert detail["normal_feature_stats_available"] is True

        session = _create(client, model_id="minimal", anomaly_kind="gps_spoofing")
        sid = session["session_id"]
        assert session["model"]["branches"] == entry["branches"]
        final = client.post(
            f"/api/sessions/{sid}/control",
            json={"action": "seek", "tick": session["tick_count"] - 1},
        ).json()
        assert final["status"] == "completed"
        assert set(final["model_spans"]) == {"supervised", "isolation_forest"}
        assert set(final["model_metrics"]) == {"supervised", "isolation_forest"}
        assert set(final["summary"]["model_metrics"]) == {"supervised", "isolation_forest"}
        assert set(final["summary"]["model_window_detections"]) == {
            "supervised",
            "isolation_forest",
        }
        assert final["predictions"]
        for prediction in final["predictions"]:
            assert set(prediction["detectors"]) == {"supervised", "isolation_forest"}
            assert "autoencoder_anomaly" not in prediction
            assert "temporal_anomaly" not in prediction
        html_report = client.get(f"/api/sessions/{sid}/report?format=html")
        assert html_report.status_code == 200
        assert "LSTM autoencoder" not in html_report.text
        assert "MLP autoencoder" not in html_report.text
        assert "Isolation Forest" in html_report.text
        assert client.delete(f"/api/sessions/{sid}").status_code == 200


def test_bounded_subscriber_queue_drops_oldest_and_ws_disconnect_unsubscribes(
    tmp_path: Path,
) -> None:
    app = create_app(model_dir=MODEL_DIR, data_dir=tmp_path, validation_file=VALIDATION_FILE)
    with TestClient(app) as client:
        session = _create(client)
        sid = session["session_id"]
        session_obj = client.app.state.manager.get(sid)
        assert session_obj.subscriber_count == 0

        queue = session_obj.subscribe()
        assert session_obj.subscriber_count == 1
        for index in range(MAX_SUBSCRIBER_QUEUE + 5):
            session_obj._publish("telemetry", {"index": index})
        assert queue.qsize() == MAX_SUBSCRIBER_QUEUE
        first = queue.get_nowait()
        assert first["seq"] == 6
        assert first["data"]["index"] == 5
        session_obj.unsubscribe(queue)
        assert session_obj.subscriber_count == 0

        # WebSocket subscribe/unsubscribe lifecycle on disconnect.
        with client.websocket_connect(f"/ws/sessions/{sid}") as websocket:
            initial = websocket.receive_json()
            assert initial["type"] == "snapshot"
            assert session_obj.subscriber_count == 1
        deadline = time.time() + 3.0
        while time.time() < deadline and session_obj.subscriber_count != 0:
            time.sleep(0.02)
        assert session_obj.subscriber_count == 0

        # Deleting a session stops its background task and removes it.
        assert client.delete(f"/api/sessions/{sid}").status_code == 200
        assert session_obj._task is None or session_obj._task.done()
        assert client.get(f"/api/sessions/{sid}").status_code == 404

        missing = client.websocket_connect("/ws/sessions/does-not-exist")
        with missing as websocket:
            error = websocket.receive_json()
            assert error["type"] == "error"
            assert error["data"]["code"] == "session_not_found"
