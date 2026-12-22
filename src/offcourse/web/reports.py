"""Mission report export (JSON + self-contained HTML) from actual session state."""

from __future__ import annotations

import copy
import html
import json
import math
from typing import Any, Sequence

from ..explanations import SCORE_DEFINITIONS
from ..telemetry import TELEMETRY_COLUMNS

SAFETY_CAVEAT = (
    "This report was generated from offcourse telemetry and model outputs. Simulation/independent "
    "sources are precomputed simulator playback with online causal inference, not live sensor feeds. "
    "Recordings are CSV replay. Synthetic/simulator metrics are not real-flight validation, and model "
    "confidence/anomaly scores are uncalibrated unless explicitly stated."
)


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, float)):
        number = float(value)
        if not math.isfinite(number):
            return "—"
        if abs(number - round(number)) < 1e-9:
            return str(int(round(number)))
        return f"{number:.{digits}f}"
    return html.escape(str(value))


def build_report_payload(
    snapshot: dict[str, Any],
    trajectory: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build the JSON export; include actual data, never invented metrics."""
    summary = snapshot.get("summary")
    payload: dict[str, Any] = {
        "format": "offcourse-mission-report-v1",
        "caveat": SAFETY_CAVEAT,
        "session": {
            "session_id": snapshot.get("session_id"),
            "title": snapshot.get("title"),
            "source": snapshot.get("source"),
            "source_mode": snapshot.get("source_mode"),
            "source_description": snapshot.get("source_description"),
            "source_mode_note": snapshot.get("source_mode_note"),
            "metadata": snapshot.get("metadata"),
            "config": snapshot.get("config"),
            "model": snapshot.get("model"),
            "plan_waypoints": snapshot.get("plan_waypoints"),
            "has_physical_truth": snapshot.get("has_physical_truth"),
            "truth_known": snapshot.get("truth_known"),
            "truth": snapshot.get("truth"),
            "status": snapshot.get("status"),
            "tick": snapshot.get("tick"),
            "tick_count": snapshot.get("tick_count"),
            "t_s": snapshot.get("t_s"),
            "duration_s": snapshot.get("duration_s"),
            "speed": snapshot.get("speed"),
            "threshold": snapshot.get("threshold"),
        },
        "summary": summary,
        "spans": snapshot.get("spans", []),
        "model_spans": snapshot.get("model_spans", {}),
        "model_metrics": snapshot.get("model_metrics", {}),
        "event_metrics": snapshot.get("event_metrics"),
        "predictions": snapshot.get("predictions", []),
        "telemetry_history": snapshot.get("telemetry_history", []),
        "trajectory": list(trajectory or []),
        "score_definitions": SCORE_DEFINITIONS,
        "telemetry_columns": list(TELEMETRY_COLUMNS),
        "limitations": [
            "No real-flight validation is claimed.",
            "Ground truth (when available) is stored separately and never passed to inference.",
            "Supervised anomaly probability and confidence are uncalibrated model outputs; operational severity is a heuristic.",
            "Motors are normalized output 0–1, not RPM.",
        ],
    }
    return payload


def _svg_trajectory(trajectory: Sequence[dict[str, Any]]) -> str:
    if not trajectory:
        return "<p class='muted'>No retained trajectory samples available.</p>"
    xs: list[float] = []
    ys: list[float] = []
    for sample in trajectory:
        for key in ("x_m", "y_m", "truth_x_m", "truth_y_m"):
            value = sample.get(key)
            if value is not None and math.isfinite(float(value)):
                if key.endswith("x_m"):
                    xs.append(float(value))
                else:
                    ys.append(float(value))
    if not xs or not ys:
        return "<p class='muted'>No trajectory coordinates available.</p>"
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span = max(max_x - min_x, max_y - min_y, 1.0)
    pad = span * 0.08
    min_x -= pad; max_x += pad; min_y -= pad; max_y += pad
    width, height = 820.0, 340.0

    def project(x: float, y: float) -> tuple[float, float]:
        px = 26.0 + (x - min_x) / (max_x - min_x) * (width - 52.0)
        py = height - 24.0 - (y - min_y) / (max_y - min_y) * (height - 48.0)
        return px, py

    def path_of(points: list[tuple[float, float]]) -> str:
        if not points:
            return ""
        commands = []
        for index, (x, y) in enumerate(points):
            px, py = project(x, y)
            commands.append(f"{'M' if index == 0 else 'L'}{px:.1f},{py:.1f}")
        return " ".join(commands)

    planned = sample_polyline(trajectory, "plan_x_m", "plan_y_m")
    measured = sample_polyline(trajectory, "x_m", "y_m")
    physical = sample_polyline(trajectory, "truth_x_m", "truth_y_m")
    parts = [
        f"<svg viewBox='0 0 {width:.0f} {height:.0f}' role='img' aria-label='trajectory preview' class='traj'>",
        "<rect x='0' y='0' width='100%' height='100%' fill='#070c14'/>",
    ]
    if planned:
        parts.append(
            f"<path d='{path_of(planned)}' fill='none' stroke='#22d3ee' stroke-width='1.8' stroke-dasharray='7 5'/>"
        )
    if physical:
        parts.append(
            f"<path d='{path_of(physical)}' fill='none' stroke='#34d399' stroke-width='2.1'/>"
        )
    if measured:
        parts.append(
            f"<path d='{path_of(measured)}' fill='none' stroke='#a78bfa' stroke-width='1.8' stroke-dasharray='2 4'/>"
        )
    # Mark detection anchors on the measured track.
    for sample in trajectory:
        if sample.get("detection_anchor"):
            px, py = project(float(sample["x_m"]), float(sample["y_m"]))
            parts.append(
                f"<circle cx='{px:.1f}' cy='{py:.1f}' r='3.6' fill='#ef4444' stroke='#0b1118' stroke-width='1'/>"
            )
    if sample_is_truth_point(trajectory):
        for sample in trajectory:
            if sample.get("truth_marker"):
                tx = sample.get("truth_x_m")
                ty = sample.get("truth_y_m")
                if tx is None:
                    tx, ty = sample.get("x_m"), sample.get("y_m")
                if tx is not None and ty is not None:
                    px, py = project(float(tx), float(ty))
                    parts.append(
                        f"<path d='M{px:.1f},{py - 6:.1f} L{px + 6:.1f},{py:.1f} L{px:.1f},{py + 6:.1f} L{px - 6:.1f},{py:.1f} Z' "
                        "fill='#f59e0b' stroke='#0b1118' stroke-width='1'/>"
                    )
    parts.append("</svg>")
    return "".join(parts)


def sample_polyline(
    trajectory: Sequence[dict[str, Any]], x_key: str, y_key: str
) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    for sample in trajectory:
        x = sample.get(x_key)
        y = sample.get(y_key)
        if x is None or y is None:
            continue
        if not (math.isfinite(float(x)) and math.isfinite(float(y))):
            continue
        points.append((float(x), float(y)))
    return points


def sample_is_truth_point(trajectory: Sequence[dict[str, Any]]) -> bool:
    return any(sample.get("truth_marker") for sample in trajectory)


def _metric_row(name: str, metrics: dict[str, Any] | None) -> str:
    if not metrics:
        return f"<tr><td>{html.escape(name)}</td><td colspan='8' class='muted'>unavailable</td></tr>"
    if metrics.get("available") is False:
        return (
            f"<tr><td>{html.escape(name)}</td><td colspan='8' class='muted'>"
            f"{html.escape(str(metrics.get('reason', 'ground truth unavailable')))}</td></tr>"
        )
    return (
        f"<tr><td>{html.escape(name)}</td>"
        f"<td>{_fmt(metrics.get('detected_spans'))}</td>"
        f"<td>{_fmt(metrics.get('matched_events'))}</td>"
        f"<td>{_fmt(metrics.get('false_positive_spans'))}</td>"
        f"<td>{_fmt(metrics.get('missed_events'))}</td>"
        f"<td>{_fmt(metrics.get('event_precision'))}</td>"
        f"<td>{_fmt(metrics.get('event_recall'))}</td>"
        f"<td>{_fmt(metrics.get('event_f1'))}</td>"
        f"<td>{_fmt(metrics.get('mean_detection_latency_s'), 2)} s</td></tr>"
    )


def render_mission_report_html(
    snapshot: dict[str, Any],
    trajectory: Sequence[dict[str, Any]] | None = None,
) -> str:
    """Self-contained HTML report with inline CSS/SVG and no scripts/external assets."""
    summary = snapshot.get("summary") or {}
    truth = snapshot.get("truth")
    truth_known = bool(snapshot.get("truth_known"))
    spans = snapshot.get("spans", [])
    model_spans = snapshot.get("model_spans", {})
    model_metrics = summary.get("model_metrics") or snapshot.get("model_metrics") or {}
    predictions = snapshot.get("predictions", [])
    detected_predictions = [p for p in predictions if p.get("detected")]
    esc = html.escape

    span_rows = []
    for index, span in enumerate(spans):
        severity = span.get("severity") or {}
        span_rows.append(
            "<tr>"
            f"<td>{index}</td><td>{esc(str(span.get('label')))}</td>"
            f"<td>{_fmt(span.get('start_s'), 2)}–{_fmt(span.get('end_s'), 2)} s</td>"
            f"<td>{_fmt(span.get('windows'))}</td>"
            f"<td>{_fmt(span.get('first_detected_s'), 2)} s</td>"
            f"<td>{_fmt(span.get('max_anomaly_prob'))}</td>"
            f"<td>{esc(str(severity.get('level', '—')))}</td>"
            "</tr>"
        )
    if not span_rows:
        span_rows.append("<tr><td colspan='7' class='muted'>No supervised detection spans.</td></tr>")

    model_span_rows = []
    for branch, branch_spans in model_spans.items():
        model_span_rows.append(
            f"<tr><td>{esc(str(branch))}</td><td>{len(branch_spans)}</td>"
            f"<td>{esc(', '.join(str(s.get('label')) for s in branch_spans) or '—')}</td></tr>"
        )
    if not model_span_rows:
        model_span_rows.append("<tr><td colspan='3' class='muted'>No model spans computed.</td></tr>")

    model_metric_rows = [
        _metric_row(branch, metrics) for branch, metrics in model_metrics.items()
    ]
    if not model_metric_rows:
        model_metric_rows.append(
            "<tr><td colspan='9' class='muted'>No event metrics computed.</td></tr>"
        )

    prediction_rows = []
    for prediction in detected_predictions[:200]:
        explanation = prediction.get("explanation") or {}
        signals = explanation.get("affected_signals") or []
        top = ", ".join(
            f"{item.get('signal')}={_fmt(item.get('value'), 2)}" for item in signals[:3]
        )
        flags = prediction.get("detectors") or {}
        unsup_flags = ", ".join(
            f"{branch}:{'1' if payload.get('detected') else '0'}"
            for branch, payload in flags.items()
            if branch != "supervised"
        )
        prediction_rows.append(
            "<tr>"
            f"<td>{_fmt(prediction.get('window_start_s'), 2)}–{_fmt(prediction.get('window_end_s'), 2)} s</td>"
            f"<td>{esc(str(prediction.get('label')))}</td>"
            f"<td>{_fmt(prediction.get('anomaly_prob'))}</td>"
            f"<td>{_fmt(prediction.get('confidence'))}</td>"
            f"<td>{esc(str((prediction.get('severity') or {}).get('level', '—')))}</td>"
            f"<td>{esc(unsup_flags)}</td>"
            f"<td>{esc(top or '—')}</td>"
            "</tr>"
        )
    if not prediction_rows:
        prediction_rows.append(
            "<tr><td colspan='7' class='muted'>No detected prediction windows retained.</td></tr>"
        )

    if not truth_known:
        truth_html = "<p class='muted'>Ground truth unavailable for this telemetry source; event-level truth metrics are not computed.</p>"
    elif truth is None:
        truth_html = "<p class='muted'>Ground truth unavailable.</p>"
    elif truth.get("injected"):
        anchor = truth.get("anchor") or {}
        truth_html = (
            f"<p><strong>{esc(str(truth.get('kind')))}</strong> · "
            f"{_fmt(truth.get('start_s'), 2)}–{_fmt(truth.get('end_s'), 2)} s · "
            f"origin: <code>{esc(str(truth.get('origin')))}</code></p>"
            f"<p class='muted'>Simulator/manifest ground-truth label (separate from ML predictions). "
            f"Anchor: t={_fmt(anchor.get('t_s'), 2)} s, "
            f"({_fmt(anchor.get('x_m'), 1)}, {_fmt(anchor.get('y_m'), 1)}, {_fmt(anchor.get('alt_m'), 1)}) m; "
            f"coordinate source: {esc(str(anchor.get('coordinate_source', '—')))}.</p>"
        )
    else:
        truth_html = (
            f"<p>No anomaly injected in this mission. Origin: "
            f"<code>{esc(str(truth.get('origin', '—')))}</code>.</p>"
        )

    source_mode = str(snapshot.get("source_mode", "—"))
    title = esc(str(snapshot.get("title", "Mission report")))
    session_id = esc(str(snapshot.get("session_id", "—")))
    model_name = esc(str((snapshot.get("model") or {}).get("name", (snapshot.get("model") or {}).get("id", "—"))))
    status = esc(str(summary.get("status", snapshot.get("status", "—"))))
    ticks = summary.get("ticks", snapshot.get("tick_count"))
    windows = summary.get("scored_windows", "—")
    detected_spans = summary.get("detected_spans", len(spans))
    duration = summary.get("duration_s", snapshot.get("duration_s"))
    svg = _svg_trajectory(trajectory or [])

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>offcourse mission report · {session_id}</title>
<style>
:root {{ --bg:#06090f; --panel:#0b1118; --line:#1c2633; --text:#dbe5f1; --muted:#8192a6;
  --cyan:#22d3ee; --green:#34d399; --violet:#a78bfa; --red:#ef4444; --amber:#f59e0b; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--text); font:13px/1.55 "Segoe UI",system-ui,sans-serif; }}
main {{ max-width:1100px; margin:0 auto; padding:28px 22px 48px; }}
header {{ border-bottom:1px solid var(--line); padding-bottom:14px; margin-bottom:18px; }}
.kicker {{ font-family:ui-monospace,Consolas,monospace; font-size:10px; letter-spacing:.16em; text-transform:uppercase; color:var(--muted); }}
h1 {{ margin:4px 0 6px; font-size:22px; font-weight:650; letter-spacing:-.01em; }}
h2 {{ font-size:14px; margin:26px 0 10px; font-weight:600; }}
.sub {{ color:var(--muted); font-family:ui-monospace,Consolas,monospace; font-size:11px; }}
.badges {{ display:flex; flex-wrap:wrap; gap:7px; margin-top:10px; }}
.badge {{ border:1px solid var(--line); border-radius:6px; padding:4px 8px; font-family:ui-monospace,Consolas,monospace; font-size:10px; color:#c5d3e4; background:var(--panel); }}
.warn {{ border:1px solid rgba(245,158,11,.35); background:rgba(245,158,11,.07); color:#e9c77b; border-radius:8px; padding:10px 12px; font-size:11.5px; margin:14px 0; }}
.cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:9px; margin:14px 0; }}
.card {{ border:1px solid var(--line); background:var(--panel); border-radius:8px; padding:9px 11px; }}
.card span {{ display:block; font-family:ui-monospace,Consolas,monospace; font-size:9px; letter-spacing:.1em; text-transform:uppercase; color:var(--muted); }}
.card strong {{ display:block; margin-top:3px; font-family:ui-monospace,Consolas,monospace; font-size:16px; }}
table {{ width:100%; border-collapse:collapse; font-size:11.5px; margin:8px 0 14px; }}
th,td {{ text-align:left; border-bottom:1px solid var(--line); padding:6px 7px; vertical-align:top; }}
th {{ font-family:ui-monospace,Consolas,monospace; font-size:9.5px; letter-spacing:.08em; text-transform:uppercase; color:var(--muted); font-weight:500; }}
td.muted, .muted {{ color:var(--muted); }}
code {{ font-family:ui-monospace,Consolas,monospace; color:#cbd5e1; font-size:11px; }}
.traj {{ width:100%; height:auto; border:1px solid var(--line); border-radius:8px; display:block; }}
.legend {{ display:flex; flex-wrap:wrap; gap:12px; font-family:ui-monospace,Consolas,monospace; font-size:10px; color:#becbdb; margin:8px 0 4px; }}
.sw {{ display:inline-block; width:14px; height:0; border-top:2px solid currentColor; margin-right:5px; vertical-align:middle; }}
.sw.dashed {{ border-top-style:dashed; }} .sw.dotted {{ border-top-style:dotted; }}
footer {{ border-top:1px solid var(--line); margin-top:28px; padding-top:12px; color:var(--muted); font-family:ui-monospace,Consolas,monospace; font-size:10px; }}
</style>
</head>
<body>
<main>
<header>
  <div class="kicker">offcourse · mission report export</div>
  <h1>{title}</h1>
  <div class="sub">session {session_id} · model {model_name} · status {status}</div>
  <div class="badges">
    <span class="badge">source mode: {esc(source_mode)}</span>
    <span class="badge">telemetry source: {esc(str(snapshot.get('source', '—')))}</span>
    <span class="badge">truth known: {_fmt(truth_known)}</span>
    <span class="badge">physical truth path: {_fmt(bool(snapshot.get('has_physical_truth')))}</span>
  </div>
</header>
<div class="warn">{esc(SAFETY_CAVEAT)} {esc(str(snapshot.get('source_mode_note', '')))}</div>
<div class="cards">
  <div class="card"><span>ticks</span><strong>{_fmt(ticks)}</strong></div>
  <div class="card"><span>duration</span><strong>{_fmt(duration, 1)} s</strong></div>
  <div class="card"><span>scored windows</span><strong>{_fmt(windows)}</strong></div>
  <div class="card"><span>detected spans</span><strong>{_fmt(detected_spans)}</strong></div>
  <div class="card"><span>threshold</span><strong>{_fmt(snapshot.get('threshold'), 2)}</strong></div>
</div>

<h2>Trajectory preview</h2>
<div class="legend">
  <span><span class="sw dashed" style="color:var(--cyan)"></span>planned route</span>
  <span><span class="sw" style="color:var(--green)"></span>simulator physical truth path (when available)</span>
  <span><span class="sw dotted" style="color:var(--violet)"></span>measured GPS path</span>
  <span><span class="sw" style="color:var(--red)"></span>detection anchor</span>
  <span><span class="sw" style="color:var(--amber)"></span>ground-truth marker (when available)</span>
</div>
{svg}

<h2>Ground truth vs ML predictions</h2>
{truth_html}
<div class="muted" style="font-size:11px">Ground truth is displayed separately and is never an input to the causal detector.</div>

<h2>Per-model event-level comparison (held-out within this session)</h2>
<table>
  <thead><tr><th>Model branch</th><th>Spans</th><th>Matched</th><th>FP spans</th><th>Missed</th><th>Precision</th><th>Recall</th><th>F1</th><th>Mean latency</th></tr></thead>
  <tbody>{''.join(model_metric_rows)}</tbody>
</table>
<div class="muted" style="font-size:11px">Unsupervised branches emit anomaly spans without fault categories; category accuracy applies only to supervised spans. Latency is measured in mission time from injected anomaly start to the end of the first matching causal window.</div>

<h2>Supervised detection spans</h2>
<table>
  <thead><tr><th>#</th><th>Label</th><th>Window span</th><th>Windows</th><th>First detected</th><th>Max anomaly score</th><th>Severity (heuristic)</th></tr></thead>
  <tbody>{''.join(span_rows)}</tbody>
</table>

<h2>Model spans &amp; retained detection windows</h2>
<table><thead><tr><th>Branch</th><th>Spans</th><th>Labels</th></tr></thead><tbody>{''.join(model_span_rows)}</tbody></table>
<table>
  <thead><tr><th>Window</th><th>Predicted label</th><th>Anomaly score</th><th>Confidence</th><th>Severity</th><th>Unsupervised votes</th><th>Top affected signals (value)</th></tr></thead>
  <tbody>{''.join(prediction_rows)}</tbody>
</table>

<h2>Score terminology</h2>
<table><tbody>
  <tr><td>confidence</td><td>{esc(SCORE_DEFINITIONS['confidence'])}</td></tr>
  <tr><td>anomaly_prob / anomaly score</td><td>{esc(SCORE_DEFINITIONS['anomaly_prob'])}</td></tr>
  <tr><td>unsupervised score</td><td>{esc(SCORE_DEFINITIONS['unsupervised_score'])}</td></tr>
  <tr><td>severity</td><td>{esc(SCORE_DEFINITIONS['severity'])}</td></tr>
  <tr><td>motors</td><td>{esc(SCORE_DEFINITIONS['motor_output'])}</td></tr>
</tbody></table>

<footer>
  Generated locally from live session state · self-contained report · no scripts · no external assets.
</footer>
</main>
</body>
</html>
"""


def report_json_bytes(snapshot: dict[str, Any], trajectory: Sequence[dict[str, Any]] | None = None) -> bytes:
    return (
        json.dumps(build_report_payload(snapshot, trajectory), indent=2) + "\n"
    ).encode("utf-8")


def trajectory_for_report(session: Any, max_points: int = 1500) -> list[dict[str, Any]]:
    """Build trajectory export data from actual prepared rows (downsampled for preview)."""
    rows = session._rows
    true_positions = session._true_positions
    plan = session._plan_waypoints or []
    # Carry the planned route in the first point list? SVG expects per-sample
    # plan_x_m columns; we instead emit plan as repeated list isn't ideal, so
    # distribute plan points as separate samples with only plan coordinates.
    points: list[dict[str, Any]] = []
    for point in plan:
        points.append(
            {
                "t_s": None,
                "plan_x_m": float(point[0]),
                "plan_y_m": float(point[1]),
                "plan_alt_m": float(point[2]),
            }
        )
    step = max(1, len(rows) // max_points)
    indices = list(range(0, len(rows), step))
    if rows and indices[-1] != len(rows) - 1:
        indices.append(len(rows) - 1)
    # Detection anchors: first detected window of each supervised span.
    anchors: set[int] = set()
    truth_anchor_idx = None
    truth = session._truth_public or {}
    if truth.get("injected") and isinstance(truth.get("anchor"), dict):
        truth_anchor_idx = int(truth["anchor"].get("tick", -1))
    for span in session._spans:
        first = span.get("first_detected_s")
        if first is not None:
            idx = _nearest_index(session._times, float(first))
            anchors.add(idx)
    for index in indices:
        row = rows[index]
        sample: dict[str, Any] = {
            "t_s": round(float(row["t_s"]), 3),
            "x_m": float(row["x_m"]),
            "y_m": float(row["y_m"]),
            "alt_m": float(row["alt_m"]),
            "truth_x_m": None,
            "truth_y_m": None,
            "truth_alt_m": None,
            "detection_anchor": index in anchors,
            "truth_marker": truth_anchor_idx == index,
        }
        if true_positions is not None and index < len(true_positions):
            tx, ty, tz = true_positions[index]
            sample["truth_x_m"] = float(tx)
            sample["truth_y_m"] = float(ty)
            sample["truth_alt_m"] = float(tz)
        points.append(sample)
    # Ensure truth anchor is present even if not in sampled indices.
    if (
        truth_anchor_idx is not None
        and 0 <= truth_anchor_idx < len(rows)
        and truth_anchor_idx not in indices
    ):
        row = rows[truth_anchor_idx]
        sample = {
            "t_s": round(float(row["t_s"]), 3),
            "x_m": float(row["x_m"]),
            "y_m": float(row["y_m"]),
            "alt_m": float(row["alt_m"]),
            "truth_x_m": None,
            "truth_y_m": None,
            "truth_alt_m": None,
            "detection_anchor": False,
            "truth_marker": True,
        }
        if true_positions is not None and truth_anchor_idx < len(true_positions):
            tx, ty, tz = true_positions[truth_anchor_idx]
            sample["truth_x_m"] = float(tx)
            sample["truth_y_m"] = float(ty)
            sample["truth_alt_m"] = float(tz)
        points.append(sample)
    return points


def _nearest_index(times: Sequence[float], target: float) -> int:
    import bisect

    index = bisect.bisect_right(times, target + 1e-6) - 1
    return max(0, min(index, len(times) - 1))
