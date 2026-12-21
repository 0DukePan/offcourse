from __future__ import annotations

import json
import threading
import urllib.request

import pytest

from offcourse.cli import main
from offcourse.config import ANOMALY_KINDS
from offcourse.dashboard_page import render_dashboard_html
from offcourse.live import (
    LiveSession,
    build_live_mission,
    create_dashboard_server,
    run_live,
)
from offcourse.models import save_bundle


def test_build_live_mission_supports_anomaly_modes() -> None:
    scenario = build_live_mission(seed=11, mission_kind="survey", anomaly_kind="gps_spoofing")
    assert scenario["plan"].kind == "survey"
    result = scenario["result"]
    truth = scenario["truth"]
    assert truth is not None
    assert truth["kind"] == "gps_spoofing"
    assert 0.0 < truth["start_s"] < truth["end_s"] <= result.duration_s
    assert len(result.rows) == len(result.true_x_m) == len(result.true_y_m)

    nominal = build_live_mission(seed=11, mission_kind="corridor", anomaly_kind="none")
    assert nominal["truth"] is None
    assert nominal["result"].anomaly is None

    random_scenario = build_live_mission(seed=11, mission_kind="orbit", anomaly_kind="random")
    assert random_scenario["truth"]["kind"] in ANOMALY_KINDS
    assert random_scenario["truth"]["kind"] == ANOMALY_KINDS[11 % len(ANOMALY_KINDS)]

    with pytest.raises(ValueError, match="unknown anomaly"):
        build_live_mission(seed=11, mission_kind="orbit", anomaly_kind="not_a_real_fault")


def test_dashboard_html_is_self_contained() -> None:
    html = render_dashboard_html()
    assert "OFFCOURSE / LIVE TELEMETRY" not in html  # CSS uppercases it, markup is lowercase
    assert "offcourse / live telemetry" in html
    assert 'id="scene"' in html and 'id="timeline"' in html
    assert 'fetch("/api/state"' in html
    assert "<script src" not in html and "<link" not in html
    assert "http://" not in html and "https://" not in html
    assert "camera" in html and "drawScene" in html


def test_live_server_serves_dashboard_and_state() -> None:
    scenario = build_live_mission(seed=11, mission_kind="orbit", anomaly_kind="none")
    plan = scenario["plan"]
    result = scenario["result"]
    session = LiveSession(
        meta={
            "mission_id": plan.mission_id,
            "mission_kind": plan.kind,
            "seed": 11,
            "threshold": 0.5,
            "window_ticks": 24,
            "window_stride": 6,
            "dt_s": 0.2,
        },
        waypoints=plan.waypoints,
        truth=scenario["truth"],
        duration_s=result.duration_s,
    )
    session.update(float_row(result.rows[0]), spans=[], true_position=(0.0, 0.0, 30.0))
    server = create_dashboard_server(session, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(base + "/", timeout=5) as response:
            html = response.read().decode("utf-8")
            assert response.status == 200
            assert "text/html" in response.headers["Content-Type"]
        assert "drawScene" in html
        with urllib.request.urlopen(base + "/api/state", timeout=5) as response:
            payload = json.loads(response.read().decode("utf-8"))
            assert response.status == 200
            assert payload["status"] == "running"
            assert payload["meta"]["mission_kind"] == "orbit"
            assert payload["tick"] == 1
            assert len(payload["path"]) == 1
            assert payload["current"]["alt_m"] > 0
        with urllib.request.urlopen(base + "/api/health", timeout=5) as response:
            assert json.loads(response.read().decode("utf-8")) == {"status": "ok"}
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(base + "/missing", timeout=5)
        assert error.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def float_row(row: dict[str, float]) -> dict[str, float]:
    return dict(row)


def test_run_live_end_to_end_with_ephemeral_port(trained, tmp_path) -> None:
    model_path = tmp_path / "model.joblib"
    save_bundle(model_path, trained.bundle)
    messages: list[str] = []
    snapshot = run_live(
        model_path,
        host="127.0.0.1",
        port=0,
        mission_kind="survey",
        anomaly_kind="gps_spoofing",
        seed=19,
        speed=2000.0,
        threshold=0.5,
        open_browser=False,
        linger=0.0,
        print_fn=messages.append,
    )
    assert snapshot["status"] == "finished"
    assert snapshot["summary"]["ticks"] == len(snapshot["path"]) == len(snapshot["true_path"])
    assert snapshot["summary"]["scored_windows"] > 0
    assert len(snapshot["events"]) == snapshot["summary"]["scored_windows"]
    assert snapshot["current"] is not None
    assert snapshot["url"].startswith("http://127.0.0.1:")
    assert any("dashboard" in message for message in messages)
    assert any("mission complete" in message for message in messages)


def test_live_cli_rejects_invalid_speed(trained, tmp_path, capsys) -> None:
    model_path = tmp_path / "model.joblib"
    save_bundle(model_path, trained.bundle)
    exit_code = main(
        [
            "live",
            "--model",
            str(model_path),
            "--port",
            "0",
            "--speed",
            "0",
        ]
    )
    assert exit_code == 2
    assert "speed must be positive" in capsys.readouterr().err
