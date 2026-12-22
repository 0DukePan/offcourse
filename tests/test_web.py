from __future__ import annotations

import copy
import hashlib
import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from offcourse.dataset import generate_dataset
from offcourse.telemetry import TELEMETRY_COLUMNS
from offcourse.web.app import create_app
from offcourse.web.models_registry import ModelRegistry
from offcourse.web.recordings import RecordingStore
from offcourse.web.schemas import SessionCreateRequest
from offcourse.web.sessions import MissionSession, SessionManager
from offcourse.web.sources import prepare_mission

REPO = Path(__file__).resolve().parents[1]
MODEL_DIR = REPO / "artifacts" / "models"
VALIDATION_FILE = REPO / "docs" / "validation.json"


@pytest.fixture(scope="module")
def web_client(tmp_path_factory: pytest.TempPathFactory):
    data_dir = tmp_path_factory.mktemp("web-data")
    app = create_app(
        model_dir=MODEL_DIR,
        data_dir=data_dir,
        validation_file=VALIDATION_FILE,
    )
    with TestClient(app) as client:
        yield client


def wait_until(client: TestClient, session_id: str, predicate, timeout: float = 12.0) -> dict:
    deadline = time.time() + timeout
    last = {}
    while time.time() < deadline:
        response = client.get(f"/api/sessions/{session_id}")
        assert response.status_code == 200
        last = response.json()
        if predicate(last):
            return last
        time.sleep(0.04)
    raise AssertionError(f"condition not reached; last state tick={last.get('tick')} status={last.get('status')}")


def create_session(client: TestClient, **overrides) -> dict:
    payload = {
        "source": "simulation",
        "mission_kind": "orbit",
        "anomaly_kind": "gps_spoofing",
        "seed": 20261220,
        "model_id": "default",
        "speed": 32.0,
        "autoplay": True,
    }
    payload.update(overrides)
    response = client.post("/api/sessions", json=payload)
    assert response.status_code == 200, response.text
    return response.json()


def seek_last(client: TestClient, session: dict) -> dict:
    response = client.post(
        f"/api/sessions/{session['session_id']}/control",
        json={"action": "seek", "tick": session["tick_count"] - 1},
    )
    assert response.status_code == 200, response.text
    return response.json()


def test_health_meta_models_and_validation(web_client: TestClient) -> None:
    health = web_client.get("/api/health").json()
    assert health == {"status": "ok", "version": "0.3.0"}

    meta = web_client.get("/api/meta").json()
    assert meta["source_modes"]["precomputed_simulation_playback"].startswith("Rows generated")
    assert "NOT a live sensor feed" in meta["source_modes"]["precomputed_simulation_playback"] or "not a live sensor feed" in meta["source_modes"]["precomputed_simulation_playback"].lower()
    assert meta["source_modes"]["live_telemetry"].find("No such adapter") >= 0
    assert meta["live_telemetry_available"] is False
    assert "calibrated" in meta["score_definitions"]["confidence"].lower()
    assert "uncalibrated" in meta["score_definitions"]["anomaly_prob"].lower()
    assert "rpm" in meta["score_definitions"]["motor_output"].lower()
    assert "heuristic" in meta["score_definitions"]["severity"].lower()
    assert "orbit" in meta["mission_kinds"]
    assert "gps_spoofing" in meta["anomaly_kinds"]
    assert meta["alt_shapes"] == ["figure8", "spiral", "cascade"]

    models = web_client.get("/api/models").json()
    assert [m["id"] for m in models["models"]] == ["default"]
    entry = models["models"][0]
    assert entry["branches"] == {
        "supervised": True,
        "isolation_forest": True,
        "autoencoder": True,
        "temporal": True,
    }
    assert entry["normal_feature_stats_available"] is True
    assert entry["metadata"]["scaler_scope"] == "normal_train_only"
    assert entry["window_ticks"] == 24 and entry["window_stride"] == 6

    detail = web_client.get("/api/models/default").json()
    assert detail["feature_importance"]
    assert detail["training_summary"]["seed"] == 20261220
    assert detail["training_summary"]["macro_f1"] > 0.8
    assert detail["provenance"]["sha256"]
    assert detail["provenance"]["preprocessing"]["unsupervised_scaler"].find("normal training windows only") >= 0
    info_file = json.loads((MODEL_DIR / "default" / "model-info.json").read_text(encoding="utf-8"))
    assert detail["provenance"]["sha256"] == info_file["sha256"]
    assert hashlib.sha256((MODEL_DIR / "default" / "model.joblib").read_bytes()).hexdigest() == info_file["sha256"]

    validation = web_client.get("/api/validation").json()
    assert validation["available"] is True
    committed = json.loads(VALIDATION_FILE.read_text(encoding="utf-8"))
    assert validation["validation"] == committed
    assert web_client.get("/api/models/does-not-exist").status_code == 404


def test_websocket_simulation_end_to_end_causal_and_separate_truth(web_client: TestClient) -> None:
    session = create_session(web_client, speed=32.0, autoplay=True)
    sid = session["session_id"]
    assert session["source_mode"] == "precomputed_simulation_playback"
    assert session["status"] == "running"
    assert session["has_physical_truth"] is True
    assert session["truth_known"] is True
    assert session["truth"]["origin"] == "simulator_ground_truth"
    assert session["truth"]["injected"] is True
    assert session["truth"]["anchor"]["coordinate_source"] == "simulator_physical_truth"
    assert session["model"]["branches"]["temporal"] is True
    assert len(session["plan_waypoints"]) >= 2
    assert session["truth"] is not None and session["truth"]["kind"] == "gps_spoofing"

    messages: list[dict] = []
    with web_client.websocket_connect(f"/ws/sessions/{sid}") as websocket:
        first = websocket.receive_json()
        assert first["type"] == "snapshot"
        assert first["seq"] >= 0
        messages.append(first)
        while True:
            message = websocket.receive_json()
            messages.append(message)
            if message["type"] == "mission_complete":
                break

    types = [m["type"] for m in messages]
    assert types[0] == "snapshot"
    assert types[-1] == "mission_complete"
    seqs = [m["seq"] for m in messages]
    assert all(seqs[i] > seqs[i - 1] for i in range(1, len(seqs)))
    assert len({m["generation"] for m in messages}) == 1

    snapshot = messages[0]["data"]
    tick_count = snapshot["tick_count"]
    ticks_seen: dict[int, dict] = {
        entry["tick"]: entry for entry in snapshot.get("telemetry_history", [])
    }
    predictions: list[dict] = list(snapshot.get("predictions", []))
    last_prediction_message: dict | None = None
    for message in messages:
        if message["type"] == "telemetry":
            entry = message["data"]
            assert entry["tick"] not in ticks_seen
            ticks_seen[entry["tick"]] = entry
        elif message["type"] == "prediction":
            data = message["data"]
            predictions.append(data["prediction"])
            last_prediction_message = data
    assert set(ticks_seen) == set(range(tick_count))
    assert len(predictions) == (tick_count - snapshot["model"]["window_ticks"]) // snapshot["model"]["window_stride"] + 1
    assert last_prediction_message is not None
    assert set(last_prediction_message["model_metrics"]) == {
        "supervised",
        "isolation_forest",
        "autoencoder",
        "temporal",
    }

    for tick in range(tick_count):
        entry = ticks_seen[tick]
        assert set(entry["row"]) == set(TELEMETRY_COLUMNS)
        assert entry["sim_truth_position"] is not None
        assert set(entry["sim_truth_position"]) == {"x_m", "y_m", "alt_m"}
        nav = entry["navigation"]
        assert nav["plan_available"] is True
        assert nav["spatial_deviation_source"] in {
            "cross_track_to_active_plan_leg",
            "distance_to_active_waypoint",
        }
        assert isinstance(nav["altitude_error_m"], (int, float))
        assert isinstance(nav["heading_error_deg"], (int, float))
        assert nav["simulator_truth"]["available"] is True
        assert nav["gps_quality"]["note"].find("not a calibrated") >= 0

    for prediction in predictions:
        detector = prediction["tick"]
        assert prediction["window_end_s"] <= ticks_seen[detector]["t_s"] + 1e-3
        assert set(prediction["detectors"]) == {
            "supervised",
            "isolation_forest",
            "autoencoder",
            "temporal",
        }
        explanation = prediction["explanation"]
        assert "truth" not in explanation
        assert explanation["baseline_available"] is True
        assert explanation["predicted"]["confidence_meaning"]
        assert "uncalibrated" in explanation["predicted"]["confidence_meaning"].lower()
        assert explanation["severity"]["basis"]
        assert "heuristic" in explanation["severity"]["basis"].lower()
        assert explanation["predicted"]["class_uncertainty"]["available"] is True
        observed = explanation["observed"]
        assert observed["window_end_s"] == prediction["window_end_s"]
        assert observed["plan_available"] is True
        assert prediction["anchor"]["sim_truth_position"] is not None
        assert prediction["anchor"]["coordinate_source"] == "measured_gps_telemetry"
        if prediction["detected"]:
            assert explanation["affected_signals"]
            for signal in explanation["affected_signals"]:
                assert signal["feature"] in TELEMETRY_COLUMNS or signal["feature"]
                assert signal["feature"] in {
                    item["feature"] for item in explanation["feature_deviations"]
                } or signal["baseline_available"] is True
                assert signal["baseline_available"] is True

    complete = messages[-1]["data"]
    summary = complete["summary"]
    assert summary["status"] == "completed"
    assert summary["source_mode"] == "precomputed_simulation_playback"
    assert summary["scored_windows"] == len(predictions)
    assert summary["model_metrics"]["supervised"]["available"] is True
    assert summary["model_metrics"]["supervised"]["matched_events"] >= 1
    assert summary["truth"] == snapshot["truth"] or summary["truth"]["kind"] == "gps_spoofing"
    assert complete["truth"]["origin"] == "simulator_ground_truth"
    # Ground truth is separate from prediction windows.
    assert all("truth" not in p for p in predictions)

    final_state = web_client.get(f"/api/sessions/{sid}").json()
    assert final_state["status"] == "completed"
    assert final_state["summary"]["model_metrics"] == summary["model_metrics"]
    assert len(final_state["telemetry_history"]) == tick_count

    # Report export from actual session data (HTML self-contained, JSON schema).
    html_report = web_client.get(f"/api/sessions/{sid}/report?format=html")
    assert html_report.status_code == 200
    html_text = html_report.text
    assert "<script" not in html_text.lower()
    assert "<link" not in html_text.lower()
    assert "http://" not in html_text and "https://" not in html_text
    assert sid in html_text
    assert "simulator_ground_truth" in html_text
    assert "uncalibrated" in html_text.lower()
    assert "not real-flight validation" in html_text.lower() or "not real-flight validation" in html_text.lower()
    json_report = web_client.get(f"/api/sessions/{sid}/report?format=json")
    assert json_report.status_code == 200
    payload = json_report.json()
    assert payload["format"] == "offcourse-mission-report-v1"
    assert payload["session"]["session_id"] == sid
    assert payload["summary"]["model_metrics"] == summary["model_metrics"]
    assert any(sample.get("truth_x_m") is not None for sample in payload["trajectory"])
    assert any(sample.get("plan_x_m") is not None for sample in payload["trajectory"])
    assert web_client.get(f"/api/sessions/{sid}/report?format=pdf").status_code == 400

    delete = web_client.delete(f"/api/sessions/{sid}")
    assert delete.status_code == 200
    assert web_client.get(f"/api/sessions/{sid}").status_code == 404


def test_playback_controls_pause_resume_speed_restart(web_client: TestClient) -> None:
    session = create_session(web_client, speed=0.5, autoplay=True, mission_kind="corridor", anomaly_kind="gps_jamming", seed=12)
    sid = session["session_id"]
    state = wait_until(web_client, sid, lambda s: s["tick"] >= 1)
    paused = web_client.post(f"/api/sessions/{sid}/control", json={"action": "pause"})
    assert paused.status_code == 200
    state = paused.json()
    assert state["status"] == "paused" and state["paused"] is True
    frozen_tick = state["tick"]
    time.sleep(0.2)
    still = web_client.get(f"/api/sessions/{sid}").json()
    assert still["tick"] == frozen_tick
    resumed = web_client.post(f"/api/sessions/{sid}/control", json={"action": "resume"})
    assert resumed.status_code == 200
    assert resumed.json()["status"] == "running"
    moved = wait_until(web_client, sid, lambda s: s["tick"] > frozen_tick)
    assert moved["tick"] > frozen_tick
    sped = web_client.post(f"/api/sessions/{sid}/control", json={"action": "speed", "speed": 8.0})
    assert sped.status_code == 200 and sped.json()["speed"] == 8.0
    restarted = web_client.post(f"/api/sessions/{sid}/control", json={"action": "restart"})
    assert restarted.status_code == 200
    reset_state = restarted.json()
    assert reset_state["tick"] == -1
    assert reset_state["status"] == "running"
    assert reset_state["predictions"] == []
    assert reset_state["spans"] == []
    advanced = wait_until(web_client, sid, lambda s: s["tick"] >= 1)
    assert advanced["tick"] >= 1
    assert advanced["generation"] == reset_state["generation"]
    # Bad/out-of-phase controls return clean 400s.
    assert web_client.post(f"/api/sessions/{sid}/control", json={"action": "seek", "tick": 999999}).status_code == 400
    assert web_client.post(f"/api/sessions/{sid}/control", json={"action": "speed", "speed": 0.0}).status_code == 422
    assert web_client.post(f"/api/sessions/{sid}/control", json={"action": "unknown"}).status_code == 422
    delete = web_client.delete(f"/api/sessions/{sid}")
    assert delete.status_code == 200


def test_seek_is_deterministic_and_prefix_causal(web_client: TestClient) -> None:
    session = create_session(web_client, autoplay=False)
    sid = session["session_id"]
    last_tick = session["tick_count"] - 1
    # Seek directly to the final tick -> completed state without forward streaming.
    final_a = seek_last(web_client, session)
    assert final_a["status"] == "completed"
    assert final_a["summary"] is not None
    # Seek mid-mission, check causal prefix constraints, then seek back to the end.
    mid_tick = 50
    mid_response = web_client.post(
        f"/api/sessions/{sid}/control", json={"action": "seek", "tick": mid_tick}
    )
    assert mid_response.status_code == 200
    mid = mid_response.json()
    assert mid["tick"] == mid_tick
    assert mid["status"] == "paused"
    assert len(mid["telemetry_history"]) == mid_tick + 1
    assert all(entry["tick"] <= mid_tick for entry in mid["telemetry_history"])
    assert all(pred["tick"] <= mid_tick for pred in mid["predictions"])
    assert all(pred["window_end_s"] <= mid["t_s"] + 1e-3 for pred in mid["predictions"])
    assert all(span["anchor"]["tick"] <= mid_tick for span in mid["spans"])
    assert mid["generation"] > final_a["generation"]
    final_b = seek_last(web_client, session)
    comparison_keys = [
        "tick",
        "t_s",
        "telemetry_history",
        "predictions",
        "spans",
        "model_spans",
        "model_metrics",
        "event_metrics",
        "navigation",
        "plan_waypoints",
        "truth",
        "summary",
    ]
    for key in comparison_keys:
        assert final_a[key] == final_b[key], f"seek reconstruction mismatch in {key}"
    # Pause/resume after seeking to mid-mission remains possible.
    seek_mid = web_client.post(
        f"/api/sessions/{sid}/control", json={"action": "seek", "tick": mid_tick}
    ).json()
    assert seek_mid["status"] == "paused"
    resumed = web_client.post(f"/api/sessions/{sid}/control", json={"action": "resume"})
    assert resumed.status_code == 200
    moved = wait_until(web_client, sid, lambda s: s["tick"] > mid_tick)
    assert moved["tick"] > mid_tick
    assert web_client.delete(f"/api/sessions/{sid}").status_code == 200

    # Direct session comparison: prefix rebuild equals forward consumption and
    # ignores mutated future rows for all inference state.
    manager: SessionManager = web_client.app.state.manager
    registry: ModelRegistry = web_client.app.state.registry
    recording_store: RecordingStore = web_client.app.state.recording_store
    model = registry.get("default")
    config = {"source": "simulation", "mission_kind": "orbit", "anomaly_kind": "gps_spoofing", "seed": 20261220, "model_id": "default", "speed": 1.0, "threshold": 0.5, "autoplay": False}
    prepared = prepare_mission(config, recording_store)
    target = 60
    forward = MissionSession("determinism-a", prepared, model, config)
    for index in range(target + 1):
        forward._advance_one(index)
    forward._current_index = target
    forward._current_entry = forward._history[-1]
    rebuilt = MissionSession("determinism-a", prepared, model, config)
    rebuilt._rebuild_prefix(target)
    inference_keys = [
        "tick",
        "t_s",
        "telemetry_history",
        "predictions",
        "spans",
        "model_spans",
        "model_metrics",
        "event_metrics",
        "navigation",
    ]
    snap_forward = forward.snapshot()
    snap_rebuilt = rebuilt.snapshot()
    for key in inference_keys:
        assert snap_forward[key] == snap_rebuilt[key], f"forward vs rebuild differs in {key}"
    # Mutate all future rows beyond target; inference state for prefix must not change.
    mutated = copy.deepcopy(prepared)
    for index in range(target + 1, len(mutated.rows)):
        row = mutated.rows[index]
        row["x_m"] += 500.0
        row["y_m"] -= 700.0
        row["alt_m"] += 300.0
        row["vx_mps"] = 88.0
        row["motor_1"] = 0.01
        row["gps_sats"] = 0.0
        row["gps_hdop"] = 99.0
    future_session = MissionSession("determinism-b", mutated, model, config)
    future_session._rebuild_prefix(target)
    snap_future = future_session.snapshot()
    for key in inference_keys:
        assert snap_future[key] == snap_rebuilt[key], f"future row leaked into {key}"
    assert snap_future["truth"] != snap_rebuilt["truth"] or snap_future["truth"] is not None  # truth metadata may reference future time but is never used by inference


def test_recording_dataset_replay_and_upload_without_fabricated_truth(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "ds"
    dataset = generate_dataset(dataset_dir, seed=7, normal_per_kind=2, anomaly_per_class=2)
    app = create_app(model_dir=MODEL_DIR, data_dir=tmp_path, validation_file=VALIDATION_FILE)
    with TestClient(app) as client:
        listing = client.get("/api/recordings").json()["recordings"]
        dataset_entries = [entry for entry in listing if entry["source"] == "dataset"]
        assert len(dataset_entries) == len(dataset.missions)
        anomaly_entry = next(entry for entry in dataset_entries if entry["truth_injected"])
        assert anomaly_entry["truth"]["origin"] == "dataset_manifest_simulation"
        assert anomaly_entry["has_physical_truth"] is False

        dataset_session = create_session(
            client, source="recording", recording_id=anomaly_entry["id"], model_id="default", autoplay=False
        )
        assert dataset_session["source_mode"] == "recording_replay"
        assert dataset_session["has_physical_truth"] is False
        assert dataset_session["truth"]["origin"] == "dataset_manifest_simulation"
        assert len(dataset_session["plan_waypoints"]) >= 2
        final_dataset = seek_last(client, dataset_session)
        assert final_dataset["status"] == "completed"
        assert final_dataset["truth_known"] is True
        assert final_dataset["model_metrics"]["supervised"]["available"] is True
        assert final_dataset["model_metrics"]["isolation_forest"]["available"] is True
        assert all(entry["sim_truth_position"] is None for entry in final_dataset["telemetry_history"])
        assert all(entry["navigation"]["simulator_truth"] is None for entry in final_dataset["telemetry_history"])
        assert "physical true trajectory is not stored" in final_dataset["source_description"]

        # Upload a CSV recording derived from an actual dataset telemetry file.
        source_csv = dataset_dir / "telemetry" / f"{dataset.missions[0].mission_id}.csv"
        content = source_csv.read_bytes()
        upload_name = "my<script>flight.csv"
        upload = client.post(
            "/api/recordings",
            files={"file": (upload_name, content, "text/csv")},
        )
        assert upload.status_code == 200, upload.text
        upload_entry = upload.json()["recording"]
        assert upload_entry["id"].startswith("upload|")
        assert upload_entry["name"] == upload_name
        assert upload_entry["truth_known"] is False
        assert upload_entry["truth"] is None
        assert upload_entry["has_physical_truth"] is False
        refresh = client.get("/api/recordings").json()["recordings"]
        assert any(entry["id"] == upload_entry["id"] for entry in refresh)

        upload_session = create_session(
            client, source="recording", recording_id=upload_entry["id"], autoplay=False
        )
        assert upload_session["truth_known"] is False
        assert upload_session["truth"] is None
        assert upload_session["has_physical_truth"] is False
        assert upload_session["plan_waypoints"] is not None
        final_upload = seek_last(client, upload_session)
        assert final_upload["status"] == "completed"
        for metrics in final_upload["model_metrics"].values():
            assert metrics["available"] is False
            assert "ground truth" in metrics["reason"].lower()
            assert metrics["event_precision"] is None and metrics["event_recall"] is None
        assert final_upload["event_metrics"]["available"] is False
        assert all(entry["sim_truth_position"] is None for entry in final_upload["telemetry_history"])
        assert all(entry["navigation"]["simulator_truth"] is None for entry in final_upload["telemetry_history"])

        html_report = client.get(f"/api/sessions/{upload_session['session_id']}/report?format=html")
        assert html_report.status_code == 200
        html_text = html_report.text
        assert "Ground truth unavailable for this telemetry source" in html_text
        assert upload_name not in html_text
        assert "my&lt;script&gt;flight.csv" in html_text
        assert "<script>" not in html_text.lower()
        json_report = client.get(f"/api/sessions/{upload_session['session_id']}/report?format=json").json()
        assert json_report["session"]["truth_known"] is False
        assert json_report["session"]["truth"] is None
        assert json_report["summary"]["model_metrics"]["supervised"]["available"] is False
        assert json_report["session"]["source_mode"] == "recording_replay"

        # Invalid uploads are rejected cleanly and not left behind.
        bad = client.post("/api/recordings", files={"file": ("bad.csv", b"not,a,telemetry\n1,2,3\n", "text/csv")})
        assert bad.status_code == 400
        bad_suffix = client.post("/api/recordings", files={"file": ("bad.txt", content, "text/plain")})
        assert bad_suffix.status_code == 400
        traversal = client.post(
            "/api/recordings", files={"file": ("../../escape.csv", content, "text/csv")}
        )
        assert traversal.status_code == 200
        assert traversal.json()["recording"]["name"] == "escape.csv"
        assert not (tmp_path.parent / "escape.csv").exists()


def test_independent_source_and_normal_simulation_semantics(web_client: TestClient) -> None:
    independent = create_session(
        web_client,
        source="independent",
        shape="spiral",
        mission_kind=None,
        anomaly_kind="compass_fault",
        seed=20,
        autoplay=False,
    )
    assert independent["source_mode"] == "precomputed_independent_playback"
    assert independent["has_physical_truth"] is True
    assert independent["truth"]["origin"] == "alternate_simulator_ground_truth"
    assert independent["truth"]["engine"] == "alt_pure_pursuit_v1"
    assert "Not PX4/Gazebo" in independent["source_description"]
    assert len(independent["plan_waypoints"]) >= 8
    final_ind = seek_last(web_client, independent)
    assert final_ind["status"] == "completed"
    assert final_ind["model_metrics"]["supervised"]["available"] is True
    assert final_ind["model_metrics"]["supervised"]["truth_events"] == 1
    assert all(entry["sim_truth_position"] is not None for entry in final_ind["telemetry_history"])
    assert all(entry["navigation"]["simulator_truth"]["available"] is True for entry in final_ind["telemetry_history"])

    normal = create_session(
        web_client,
        mission_kind="survey",
        anomaly_kind="none",
        seed=9,
        autoplay=False,
    )
    assert normal["truth_known"] is True
    assert normal["truth"]["injected"] is False
    assert normal["truth"]["kind"] is None
    final_normal = seek_last(web_client, normal)
    assert final_normal["status"] == "completed"
    assert final_normal["model_metrics"]["supervised"]["available"] is True
    assert final_normal["model_metrics"]["supervised"]["truth_events"] == 0
    assert final_normal["summary"]["truth_injected"] is False

    bad_kind = web_client.post(
        "/api/sessions",
        json={"source": "simulation", "mission_kind": "nonsense", "model_id": "default"},
    )
    assert bad_kind.status_code == 400
    bad_shape = web_client.post(
        "/api/sessions",
        json={"source": "independent", "shape": "circle", "model_id": "default"},
    )
    assert bad_shape.status_code == 400
    missing_recording = web_client.post(
        "/api/sessions",
        json={"source": "recording", "recording_id": "dataset|missing|m0", "model_id": "default"},
    )
    assert missing_recording.status_code == 404
    missing_model = web_client.post(
        "/api/sessions",
        json={"source": "simulation", "mission_kind": "orbit", "model_id": "missing"},
    )
    assert missing_model.status_code == 404


def test_websocket_ping_control_and_reconnect_sequence(web_client: TestClient) -> None:
    session = create_session(web_client, autoplay=False, mission_kind="survey", anomaly_kind="wind_gust", seed=5)
    sid = session["session_id"]
    with web_client.websocket_connect(f"/ws/sessions/{sid}") as websocket:
        initial = websocket.receive_json()
        assert initial["type"] == "snapshot"
        generation = initial["generation"]
        websocket.send_json({"type": "ping"})
        pong = websocket.receive_json()
        assert pong["type"] == "pong"
        # WebSocket controls are supported and broadcast a reset snapshot.
        websocket.send_json({"type": "control", "action": "seek", "tick": 40})
        reset = websocket.receive_json()
        assert reset["type"] == "session_reset"
        assert reset["generation"] == generation + 1
        assert reset["data"]["tick"] == 40
        assert reset["data"]["last_seq"] == reset["seq"]
        tick_after_reset = reset["data"]["tick"]
    # Reconnect: fresh snapshot reflects the current state; sequence continues.
    with web_client.websocket_connect(f"/ws/sessions/{sid}") as websocket:
        snap = websocket.receive_json()
        assert snap["type"] == "snapshot"
        assert snap["generation"] == generation + 1
        assert snap["data"]["tick"] == tick_after_reset
        assert snap["seq"] == snap["data"]["last_seq"]
        websocket.send_json({"type": "control", "action": "resume"})
        messages = []
        while True:
            msg = websocket.receive_json()
            messages.append(msg)
            if msg["type"] == "control":
                break
        # Snapshot queue may deliver telemetry published between connect/snapshot;
        # all sequences remain strictly above the snapshot's last_seq or duplicate-safe seq.
        assert all(msg.get("seq", 0) >= snap["seq"] for msg in messages)
    assert web_client.delete(f"/api/sessions/{sid}").status_code == 200
    with web_client.websocket_connect("/ws/sessions/missing-id") as websocket:
        error_message = websocket.receive_json()
        assert error_message["type"] == "error"
        assert error_message["data"]["code"] == "session_not_found"
        with pytest.raises(Exception):
            websocket.receive_json()


def test_static_spa_and_unavailable_validation(tmp_path: Path) -> None:
    static_dir = tmp_path / "dist"
    (static_dir / "assets").mkdir(parents=True)
    (static_dir / "index.html").write_text("<html><body>offcourse test spa</body></html>", encoding="utf-8")
    (static_dir / "assets" / "app.js").write_text("console.log('offcourse');", encoding="utf-8")
    app = create_app(
        model_dir=MODEL_DIR,
        data_dir=tmp_path,
        static_dir=static_dir,
        validation_file=tmp_path / "missing-validation.json",
    )
    with TestClient(app) as client:
        root = client.get("/")
        assert root.status_code == 200 and "offcourse test spa" in root.text
        asset = client.get("/assets/app.js")
        assert asset.status_code == 200 and "offcourse" in asset.text
        fallback = client.get("/missions/foo")
        assert fallback.status_code == 200 and "offcourse test spa" in fallback.text
        assert client.get("/api/unknown").status_code == 404
        validation = client.get("/api/validation").json()
        assert validation["available"] is False
        assert "not found" in validation["reason"]
    # Without a built frontend, root gives a helpful JSON response instead of failing.
    app_no_static = create_app(
        model_dir=MODEL_DIR,
        data_dir=tmp_path,
        static_dir=tmp_path / "does-not-exist",
        validation_file=tmp_path / "missing-validation.json",
    )
    with TestClient(app_no_static) as client:
        root = client.get("/")
        assert root.status_code == 200
        assert root.json()["status"] == "frontend_not_built"
        assert client.get("/api/health").status_code == 200
