#!/usr/bin/env python3
"""Capture the live 3D dashboard to a PNG with headless Edge or Chrome.

The mission is replayed causally through ``StreamingDetector`` up to a tick in
the middle of an ongoing detected span, then served by the real dashboard HTTP
server and screenshotted. This gives a deterministic, reproducible snapshot of
the live UI without relying on wall-clock timing during the browser launch.

Usage:
  python scripts/capture_live_dashboard.py --model offcourse-demo/model.joblib
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from offcourse.config import ANOMALY_KINDS, DEFAULT_SEED, MISSION_KINDS  # noqa: E402
from offcourse.live import (  # noqa: E402
    LiveSession,
    build_live_mission,
    create_dashboard_server,
)
from offcourse.models import load_bundle  # noqa: E402
from offcourse.streaming import StreamingDetector  # noqa: E402

BROWSER_CANDIDATES = (
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    "/usr/bin/microsoft-edge",
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
)


def find_browser(explicit: str | None) -> Path:
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise SystemExit(f"browser not found: {path}")
        return path
    for candidate in BROWSER_CANDIDATES:
        if Path(candidate).is_file():
            return Path(candidate)
    for name in ("msedge", "google-chrome", "chromium", "chromium-browser", "chrome"):
        found = shutil.which(name)
        if found:
            return Path(found)
    raise SystemExit("no Edge/Chrome browser found; pass --browser /path/to/browser")


def pick_capture_scenario(bundle, seed: int, mission_kind: str | None, anomaly_kind: str | None):
    kinds = [mission_kind] if mission_kind else list(MISSION_KINDS)
    anomalies = [anomaly_kind] if anomaly_kind else list(ANOMALY_KINDS)
    for kind in kinds:
        for anomaly in anomalies:
            if anomaly not in ANOMALY_KINDS:
                continue
            scenario = build_live_mission(seed=seed, mission_kind=kind, anomaly_kind=anomaly)
            result = scenario["result"]
            detector = StreamingDetector(bundle, threshold=0.5)
            active_ticks: list[int] = []
            for index, row in enumerate(result.rows):
                detector.feed(row)
                if detector.has_active_span:
                    active_ticks.append(index)
            if len(active_ticks) >= 8:
                target = active_ticks[len(active_ticks) * 2 // 3]
                scenario["target_tick"] = target
                return scenario
    raise SystemExit(
        "no mission/anomaly combination produced a stable detected span with this model; "
        "try --mission-kind/--anomaly or use the full offcourse demo model"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="offcourse-demo/model.joblib", help="trained model bundle")
    parser.add_argument("--out", default="docs/live-dashboard.png", help="output PNG path")
    parser.add_argument("--mission-kind", choices=MISSION_KINDS, default=None)
    parser.add_argument("--anomaly", choices=ANOMALY_KINDS, default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--browser", default=None, help="path to Edge/Chrome executable")
    parser.add_argument("--window-size", default="1600,1120")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.is_file():
        raise SystemExit(f"model bundle not found: {model_path} (run `offcourse demo` first)")
    browser = find_browser(args.browser)
    bundle = load_bundle(model_path)
    scenario = pick_capture_scenario(bundle, args.seed, args.mission_kind, args.anomaly)
    plan = scenario["plan"]
    result = scenario["result"]
    truth = scenario["truth"]
    config = scenario["config"]
    target_tick = int(scenario["target_tick"])
    dt = float(config.dt_s)

    meta = {
        "mission_id": plan.mission_id,
        "mission_kind": plan.kind,
        "seed": int(args.seed),
        "injected_anomaly": truth["kind"] if truth else None,
        "threshold": float(args.threshold),
        "window_ticks": int(bundle.window_ticks),
        "window_stride": int(bundle.window_stride),
        "dt_s": dt,
        "speed": 1.0,
        "temporal_enabled": bundle.temporal is not None,
        "autoencoder_enabled": bundle.autoencoder is not None,
    }
    session = LiveSession(
        meta=meta,
        waypoints=plan.waypoints,
        truth=truth,
        duration_s=result.duration_s,
    )
    detector = StreamingDetector(bundle, threshold=args.threshold)
    for index, row in enumerate(result.rows[: target_tick + 1]):
        event = detector.feed(row)
        session.update(
            row,
            event=event,
            spans=detector.spans(),
            true_position=(
                float(result.true_x_m[index]),
                float(result.true_y_m[index]),
                float(result.true_alt_m[index]),
            ),
        )
    snapshot = session.snapshot()
    if not snapshot["spans"]:
        raise SystemExit("reached target tick without a detected span")

    output_path = Path(args.out).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="offcourse-capture-") as profile:
        server = create_dashboard_server(session, host="127.0.0.1", port=0)
        port = int(server.server_address[1])
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        thread.start()
        try:
            url = f"http://127.0.0.1:{port}/"
            command = [
                str(browser),
                "--headless=new",
                "--disable-gpu",
                "--hide-scrollbars",
                "--no-first-run",
                "--no-default-browser-check",
                f"--user-data-dir={profile}",
                f"--window-size={args.window_size}",
                "--force-device-scale-factor=1",
                "--virtual-time-budget=4000",
                f"--screenshot={output_path}",
                url,
            ]
            started = time.perf_counter()
            completed = subprocess.run(command, capture_output=True, text=True, timeout=90)
            if completed.returncode != 0 or not output_path.is_file():
                raise SystemExit(
                    f"browser capture failed (exit {completed.returncode}): {completed.stderr[-600:]}"
                )
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)

    print(
        f"captured {plan.mission_id} ({plan.kind}, {truth['kind'] if truth else 'none'}) "
        f"at tick {snapshot['tick']} / t={snapshot['t_s']:.1f}s in "
        f"{time.perf_counter() - started:.1f}s"
    )
    print(f"authoritative spans: {snapshot['spans']}")
    print(f"wrote {output_path} ({output_path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
