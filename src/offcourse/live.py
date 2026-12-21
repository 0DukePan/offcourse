"""Real-time mission streaming with a browser-based 3D dashboard.

The simulator produces telemetry at 5 Hz; this module replays those ticks in
wall-clock time (or a chosen speed multiplier), feeds them one at a time into
``StreamingDetector``, and serves a self-contained live dashboard over HTTP.
Only the standard library HTTP server is used; all HTML/CSS/JS is embedded.
"""

from __future__ import annotations

import copy
import json
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

from .anomalies import make_anomaly
from .config import ANOMALY_KINDS, DEFAULT_SEED, MISSION_KINDS, SimConfig
from .dashboard_page import render_dashboard_html
from .missions import MissionPlan, Waypoint, create_mission
from .models import load_bundle
from .simulator import SimulationResult, simulate_mission
from .streaming import StreamingDetector


def build_live_mission(
    seed: int = DEFAULT_SEED,
    mission_kind: str = "orbit",
    anomaly_kind: str = "random",
    config: SimConfig | None = None,
) -> dict[str, Any]:
    """Build a deterministic mission, optionally with one injected anomaly."""
    cfg = config or SimConfig()
    plan = create_mission(mission_kind, seed=seed)
    nominal = simulate_mission(plan, None, config=cfg)

    chosen_kind: str | None
    if anomaly_kind in (None, "none"):
        chosen_kind = None
    elif anomaly_kind == "random":
        chosen_kind = ANOMALY_KINDS[int(seed) % len(ANOMALY_KINDS)]
    elif anomaly_kind in ANOMALY_KINDS:
        chosen_kind = anomaly_kind
    else:
        raise ValueError(
            f"unknown anomaly {anomaly_kind!r}; expected random, none, or one of "
            + ", ".join(ANOMALY_KINDS)
        )

    anomaly = None
    if chosen_kind is not None:
        anomaly = make_anomaly(chosen_kind, nominal.duration_s, int(seed) + 7919)
    max_duration = nominal.duration_s + 4.0 if anomaly is not None else None
    result = simulate_mission(plan, anomaly, config=cfg, max_duration_s=max_duration)
    truth = None
    if result.anomaly is not None:
        truth = {
            "kind": result.anomaly.kind,
            "start_s": round(float(result.anomaly_start_s or 0.0), 3),
            "end_s": round(float(result.anomaly_end_s or result.duration_s), 3),
        }
    return {
        "plan": plan,
        "nominal": nominal,
        "result": result,
        "truth": truth,
        "config": cfg,
    }


def _current_row(row: dict[str, float]) -> dict[str, float]:
    current: dict[str, float] = {
        key: round(float(row[key]), 4)
        for key in (
            "t_s",
            "x_m",
            "y_m",
            "alt_m",
            "vx_mps",
            "vy_mps",
            "vz_mps",
            "heading_deg",
            "roll_deg",
            "pitch_deg",
            "airspeed_mps",
            "gps_sats",
            "gps_hdop",
            "battery_pct",
            "battery_v",
            "wp_index",
        )
    }
    motors = [float(row[f"motor_{index}"]) for index in range(1, 5)]
    current["speed_mps"] = round(float((row["vx_mps"] ** 2 + row["vy_mps"] ** 2) ** 0.5), 3)
    current["wp_distance_m"] = round(
        float(((row["wp_x_m"] - row["x_m"]) ** 2 + (row["wp_y_m"] - row["y_m"]) ** 2) ** 0.5),
        3,
    )
    current["motor_spread"] = round(max(motors) - min(motors), 4)
    current["motor_min"] = round(min(motors), 4)
    return current


class LiveSession:
    """Thread-safe state snapshot shared by the replay loop and HTTP handler."""

    def __init__(
        self,
        meta: dict[str, Any],
        waypoints: list[Waypoint],
        truth: dict[str, Any] | None,
        duration_s: float,
    ) -> None:
        self._lock = threading.Lock()
        self._state: dict[str, Any] = {
            "meta": meta,
            "status": "running",
            "tick": 0,
            "t_s": 0.0,
            "duration_s": round(float(duration_s), 3),
            "plan": {
                "waypoints": [
                    [round(float(point.x_m), 3), round(float(point.y_m), 3), round(float(point.alt_m), 3)]
                    for point in waypoints
                ]
            },
            "path": [],
            "true_path": [],
            "current": None,
            "events": [],
            "spans": [],
            "truth": truth,
            "summary": None,
        }

    def update(
        self,
        row: dict[str, float],
        event: dict[str, Any] | None = None,
        spans: list[dict[str, Any]] | None = None,
        true_position: tuple[float, float, float] | None = None,
    ) -> None:
        with self._lock:
            self._state["tick"] = int(self._state["tick"]) + 1
            self._state["t_s"] = round(float(row["t_s"]), 3)
            self._state["path"].append(
                [
                    round(float(row["t_s"]), 3),
                    round(float(row["x_m"]), 3),
                    round(float(row["y_m"]), 3),
                    round(float(row["alt_m"]), 3),
                    round(float(row["heading_deg"]), 2),
                ]
            )
            if true_position is not None:
                self._state["true_path"].append(
                    [round(float(value), 3) for value in true_position]
                )
            self._state["current"] = _current_row(row)
            if event is not None:
                self._state["events"].append(copy.deepcopy(event))
                if len(self._state["events"]) > 1500:
                    del self._state["events"][:-1500]
            if spans is not None:
                self._state["spans"] = copy.deepcopy(spans)

    def finish(
        self,
        summary: dict[str, Any],
        spans: list[dict[str, Any]] | None = None,
    ) -> None:
        with self._lock:
            self._state["status"] = "finished"
            self._state["summary"] = copy.deepcopy(summary)
            if spans is not None:
                self._state["spans"] = copy.deepcopy(spans)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._state)


class _DashboardHandler(BaseHTTPRequestHandler):
    session: LiveSession
    server_version = "offcourse-live/1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _respond(self, code: int, content_type: str, body: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 - stdlib handler API
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._respond(200, "text/html; charset=utf-8", render_dashboard_html().encode("utf-8"))
            return
        if path == "/api/state":
            body = json.dumps(
                self.session.snapshot(),
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
            self._respond(200, "application/json; charset=utf-8", body)
            return
        if path == "/api/health":
            self._respond(200, "application/json; charset=utf-8", b'{"status":"ok"}')
            return
        if path == "/favicon.ico":
            self.send_response(204)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self._respond(404, "text/plain; charset=utf-8", b"not found")


class _DashboardServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def create_dashboard_server(
    session: LiveSession,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> _DashboardServer:
    handler = type(
        "OffcourseLiveHandler",
        (_DashboardHandler,),
        {"session": session},
    )
    return _DashboardServer((host, int(port)), handler)


def _summarize_mission(
    result: SimulationResult,
    detector: StreamingDetector,
    spans: list[dict[str, Any]],
) -> dict[str, Any]:
    base = detector.summary()
    return {
        "ticks": len(result.rows),
        "scored_windows": int(base["scored_windows"]),
        "detected_windows": int(base["detected_windows"]),
        "spans": len(spans),
        "duration_s": round(float(result.duration_s), 3),
    }


def run_live(
    model_path: str | Path,
    host: str = "127.0.0.1",
    port: int = 8765,
    mission_kind: str = "orbit",
    anomaly_kind: str = "random",
    seed: int = DEFAULT_SEED,
    speed: float = 1.0,
    threshold: float = 0.5,
    open_browser: bool = False,
    linger: float = 0.0,
    config: SimConfig | None = None,
    print_fn: Callable[[str], Any] = print,
) -> dict[str, Any]:
    """Replay a mission tick by tick and serve the live dashboard."""
    if speed <= 0.0:
        raise ValueError("speed must be positive")
    if linger < 0.0:
        raise ValueError("linger must be non-negative")
    if mission_kind not in MISSION_KINDS:
        raise ValueError(
            f"unknown mission kind {mission_kind!r}; expected one of {', '.join(MISSION_KINDS)}"
        )
    bundle = load_bundle(model_path)
    scenario = build_live_mission(
        seed=seed,
        mission_kind=mission_kind,
        anomaly_kind=anomaly_kind,
        config=config,
    )
    plan: MissionPlan = scenario["plan"]
    result: SimulationResult = scenario["result"]
    truth = scenario["truth"]
    dt = float(scenario["config"].dt_s)
    meta = {
        "mission_id": plan.mission_id,
        "mission_kind": plan.kind,
        "seed": int(seed),
        "injected_anomaly": truth["kind"] if truth else None,
        "threshold": float(threshold),
        "window_ticks": int(bundle.window_ticks),
        "window_stride": int(bundle.window_stride),
        "dt_s": dt,
        "speed": float(speed),
        "temporal_enabled": bundle.temporal is not None,
        "autoencoder_enabled": bundle.autoencoder is not None,
    }
    session = LiveSession(
        meta=meta,
        waypoints=plan.waypoints,
        truth=truth,
        duration_s=result.duration_s,
    )
    detector = StreamingDetector(bundle, threshold=threshold)
    try:
        server = create_dashboard_server(session, host=host, port=port)
    except OSError as error:
        raise ValueError(f"could not bind dashboard on {host}:{port}: {error}") from error
    actual_port = int(server.server_address[1])
    display_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    url = f"http://{display_host}:{actual_port}/"
    thread = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.05},
        daemon=True,
        name="offcourse-live-http",
    )
    thread.start()
    print_fn(
        f"offcourse live | {plan.mission_id} | anomaly={truth['kind'] if truth else 'none'} | "
        f"seed={seed} | threshold={threshold:.2f} | speed={speed:g}x"
    )
    print_fn(f"dashboard {url}")
    if open_browser:
        webbrowser.open(url)

    interval = dt / float(speed)
    started = time.perf_counter()
    was_active = False
    finished_cleanly = False
    try:
        for index, row in enumerate(result.rows):
            target = started + index * interval
            remaining = target - time.perf_counter()
            if remaining > 0.0:
                time.sleep(remaining)
            event = detector.feed(row)
            true_position = (
                float(result.true_x_m[index]),
                float(result.true_y_m[index]),
                float(result.true_alt_m[index]),
            )
            spans_now = detector.spans()
            session.update(
                row,
                event=event,
                spans=spans_now,
                true_position=true_position,
            )
            if event is not None:
                active = detector.has_active_span
                if active and not was_active:
                    print_fn(
                        f"  t={event['window_end_s']:6.1f}s  detected {event['label']}  "
                        f"anomaly_prob={event['anomaly_prob']:.2f}"
                    )
                elif not active and was_active:
                    print_fn(f"  t={event['window_end_s']:6.1f}s  anomaly span closed")
                was_active = active
        detector.finish()
        spans = detector.spans()
        summary = _summarize_mission(result, detector, spans)
        session.finish(summary=summary, spans=spans)
        finished_cleanly = True
        print_fn(
            f"mission complete | {summary['ticks']} ticks | {summary['scored_windows']} windows | "
            f"{summary['spans']} span(s) detected"
        )
        for span in spans:
            print_fn(
                f"  span {span['start_s']:6.1f}s -> {span['end_s']:6.1f}s  {span['label']}  "
                f"max p={span['max_anomaly_prob']:.2f}  ({span['windows']} windows)"
            )
        if linger > 0.0:
            time.sleep(linger)
    except KeyboardInterrupt:
        detector.finish()
        spans = detector.spans()
        summary = _summarize_mission(result, detector, spans)
        summary["interrupted"] = True
        session.finish(summary=summary, spans=spans)
        print_fn("interrupted — partial dashboard state kept")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)
    snapshot = session.snapshot()
    if not finished_cleanly and not snapshot.get("summary", {}).get("interrupted"):
        return snapshot
    snapshot["url"] = url
    return snapshot
