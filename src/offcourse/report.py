"""Charts and the self-contained HTML anomaly report.

The report embeds every image as a base64 data URI and every style inline, so it
opens offline from a USB stick with no scripts, no fonts and no network.
"""

from __future__ import annotations

import base64
import html
import io
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import numpy as np  # noqa: E402

from .config import ANOMALY_KINDS, NORMAL  # noqa: E402
from .dataset import Dataset, MissionRecord  # noqa: E402
from .models import ModelBundle, score_recording  # noqa: E402

BG = "#0d1117"
PANEL = "#151b23"
TEXT = "#e6edf3"
MUTED = "#8b949e"
GRID = "#263140"
PATH = "#58a6ff"
ALERT = "#ff6b5e"
GREEN = "#3fb950"
AMBER = "#d29922"
ROUTE = "#7d8590"


def _style_axes(ax: Any) -> None:
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=MUTED, labelsize=8, length=3)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GRID)
    ax.grid(True, color=GRID, linewidth=0.6, alpha=0.65)


def _fig_to_png(fig: Any) -> bytes:
    buffer = io.BytesIO()
    fig.savefig(
        buffer,
        format="png",
        dpi=150,
        facecolor=BG,
        edgecolor="none",
        bbox_inches="tight",
        pad_inches=0.25,
    )
    plt.close(fig)
    return buffer.getvalue()


def _pick_gallery_missions(dataset: Dataset) -> list[tuple[str, MissionRecord | None]]:
    chosen: list[tuple[str, MissionRecord | None]] = []
    used_kinds: set[str] = set()
    for kind in ANOMALY_KINDS:
        candidates = sorted(
            (m for m in dataset.test_missions if m.anomaly_kind == kind),
            key=lambda m: m.mission_id,
        )
        if not candidates:
            candidates = sorted(
                (m for m in dataset.missions if m.anomaly_kind == kind),
                key=lambda m: m.mission_id,
            )
        if not candidates:
            chosen.append((kind, None))
            continue
        # Prefer a mission family not already shown so the gallery demonstrates
        # different route geometries rather than six copies of one shape.
        pick = next((m for m in candidates if m.kind not in used_kinds), candidates[0])
        used_kinds.add(pick.kind)
        chosen.append((kind, pick))
    return chosen


def trajectory_gallery(dataset: Dataset) -> bytes:
    """Six-panel plot: planned route vs observed trajectory for every anomaly class."""
    panels = _pick_gallery_missions(dataset)
    fig, axes = plt.subplots(2, 3, figsize=(13.4, 7.6), facecolor=BG)
    for ax, (kind, record) in zip(axes.flat, panels):
        _style_axes(ax)
        if record is None:
            ax.text(0.5, 0.5, f"no {kind} mission", color=MUTED, ha="center", va="center")
            ax.set_xticks([])
            ax.set_yticks([])
            continue

        waypoints = record.plan.waypoints
        planned_x = [point.x_m for point in waypoints]
        planned_y = [point.y_m for point in waypoints]
        ax.plot(
            planned_x,
            planned_y,
            linestyle=(0, (4, 3)),
            color=ROUTE,
            linewidth=1.2,
            zorder=2,
        )
        ax.scatter(planned_x, planned_y, s=14, color=ROUTE, zorder=4)

        xs = np.asarray([row["x_m"] for row in record.rows], dtype=float)
        ys = np.asarray([row["y_m"] for row in record.rows], dtype=float)
        ts = np.asarray([row["t_s"] for row in record.rows], dtype=float)
        ax.plot(xs, ys, color=PATH, linewidth=1.5, alpha=0.92, zorder=3)

        if record.anomaly is not None:
            anomaly = record.anomaly
            mask = (ts >= anomaly.start_s) & (ts <= anomaly.end_s)
            if int(mask.sum()) >= 2:
                ax.plot(xs[mask], ys[mask], color=ALERT, linewidth=2.6, zorder=5)
                ax.scatter(
                    [xs[mask][0]],
                    [ys[mask][0]],
                    s=20,
                    color=ALERT,
                    zorder=6,
                )
            ax.text(
                0.03,
                0.94,
                f"injected {anomaly.start_s:.1f}–{anomaly.end_s:.1f}s",
                transform=ax.transAxes,
                color=ALERT,
                fontsize=8,
                va="top",
            )

        ax.set_title(
            f"{kind.replace('_', ' ')}  ·  {record.plan.kind}",
            color=TEXT,
            fontsize=10,
            loc="left",
            pad=8,
        )
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel("east (m)", color=MUTED, fontsize=8)
        ax.set_ylabel("north (m)", color=MUTED, fontsize=8)

    fig.suptitle(
        "offcourse · six ways a UAV leaves its plan",
        color=TEXT,
        fontsize=15,
        fontweight="bold",
        x=0.035,
        ha="left",
        y=0.995,
    )
    fig.text(
        0.035,
        0.955,
        "planned route (dashed) · observed telemetry path (blue) · simulated anomaly segment (red)",
        color=MUTED,
        fontsize=9,
        ha="left",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93), h_pad=2.0, w_pad=1.6)
    return _fig_to_png(fig)


def _pick_timeline_mission(dataset: Dataset, bundle: ModelBundle) -> tuple[MissionRecord | None, list[Any], dict[str, np.ndarray] | None]:
    best: tuple[float, MissionRecord | None, list[Any], dict[str, np.ndarray] | None] = (
        -1e9,
        None,
        [],
        None,
    )
    for record in sorted(dataset.test_missions, key=lambda m: m.mission_id):
        if record.anomaly is None:
            continue
        try:
            windows, pred = score_recording(bundle, record.columns())
        except ValueError:
            continue
        centers = np.asarray([w.center_s for w in windows])
        anomaly = record.anomaly
        inside = (centers >= anomaly.start_s) & (centers <= anomaly.end_s)
        outside = ~inside
        prob = pred["anomaly_prob"]
        score = (float(prob[inside].mean()) if inside.any() else 0.0) - (
            float(prob[outside].max()) if outside.any() else 0.0
        )
        if score > best[0]:
            best = (score, record, windows, pred)
    return best[1], best[2], best[3]


def timeline_plot(dataset: Dataset, bundle: ModelBundle) -> bytes:
    """Anomaly probability over time for one held-out mission, with the true window shaded."""
    record, windows, pred = _pick_timeline_mission(dataset, bundle)
    fig, ax = plt.subplots(figsize=(12.4, 3.4), facecolor=BG)
    _style_axes(ax)
    if record is None or pred is None:
        ax.text(0.5, 0.5, "no test anomaly mission available", color=MUTED, ha="center")
        return _fig_to_png(fig)

    centers = np.asarray([w.center_s for w in windows])
    prob = pred["anomaly_prob"]
    anomaly = record.anomaly
    assert anomaly is not None

    ax.axvspan(anomaly.start_s, anomaly.end_s, color=ALERT, alpha=0.14, zorder=0)
    ax.plot(centers, prob, color=PATH, linewidth=1.5, marker="o", markersize=2.6, zorder=3)
    flagged = pred["predicted"] != NORMAL
    if np.any(flagged):
        ax.scatter(centers[flagged], prob[flagged], color=ALERT, s=14, zorder=4)
    ax.axhline(0.5, color=AMBER, linewidth=1.0, linestyle="--", zorder=2)
    ax.set_ylim(-0.04, 1.04)
    ax.set_xlim(0.0, max(record.duration_s, float(centers[-1]) if len(centers) else 1.0))
    ax.set_xlabel("mission time (s)", color=MUTED, fontsize=9)
    ax.set_ylabel("P(anomaly)", color=MUTED, fontsize=9)
    ax.set_title(
        f"detection timeline · {record.plan.kind} · injected {anomaly.kind} "
        f"({anomaly.start_s:.1f}–{anomaly.end_s:.1f}s shaded)",
        color=TEXT,
        fontsize=11,
        loc="left",
        pad=10,
    )
    fig.tight_layout()
    return _fig_to_png(fig)


def confusion_plot(results: dict[str, Any]) -> bytes:
    supervised = results["models"]["supervised"]["multiclass"]
    labels = list(supervised["confusion_matrix"]["labels"])
    matrix = np.asarray(supervised["confusion_matrix"]["matrix"], dtype=float)
    fig, ax = plt.subplots(figsize=(7.2, 6.0), facecolor=BG)
    ax.set_facecolor(PANEL)
    image = ax.imshow(matrix, cmap="magma", aspect="auto")
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = int(matrix[row, col])
            if value == 0:
                continue
            color = "#111111" if value > matrix.max() * 0.55 else TEXT
            ax.text(col, row, str(value), ha="center", va="center", color=color, fontsize=9)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=32, ha="right", color=MUTED, fontsize=8)
    ax.set_yticklabels(labels, color=MUTED, fontsize=8)
    ax.set_xlabel("predicted", color=MUTED, fontsize=9)
    ax.set_ylabel("injected truth", color=MUTED, fontsize=9)
    ax.set_title("Window confusion matrix · supervised model", color=TEXT, fontsize=11, loc="left", pad=10)
    ax.tick_params(colors=MUTED, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04).ax.tick_params(colors=MUTED, labelsize=8)
    fig.tight_layout()
    return _fig_to_png(fig)


def importance_plot(results: dict[str, Any], top: int = 12) -> bytes:
    items = results["models"]["supervised"].get("feature_importance", [])[:top]
    fig, ax = plt.subplots(figsize=(10.6, 4.4), facecolor=BG)
    _style_axes(ax)
    if not items:
        ax.text(0.5, 0.5, "no feature importance recorded", color=MUTED, ha="center")
        return _fig_to_png(fig)
    names = [item["feature"] for item in items][::-1]
    means = [float(item["mean"]) for item in items][::-1]
    stds = [float(item["std"]) for item in items][::-1]
    colors = [ALERT if value > 0.03 else PATH for value in means]
    ax.barh(names, means, xerr=stds, color=colors, height=0.62, ecolor=MUTED, capsize=2)
    ax.set_xlabel("drop in macro-F1 when the feature is permuted", color=MUTED, fontsize=9)
    ax.set_title("Which telemetry features the detector relies on", color=TEXT, fontsize=11, loc="left", pad=10)
    ax.tick_params(axis="y", labelsize=8.5)
    fig.tight_layout()
    return _fig_to_png(fig)


def build_plots(
    dataset: Dataset,
    bundle: ModelBundle,
    results: dict[str, Any],
) -> dict[str, bytes]:
    return {
        "hero": trajectory_gallery(dataset),
        "timeline": timeline_plot(dataset, bundle),
        "confusion": confusion_plot(results),
        "importance": importance_plot(results),
    }


def save_png(data: bytes, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _data_uri(data: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def _fmt(value: Any, digits: int = 3) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "—"


def render_report(
    results: dict[str, Any],
    plots: dict[str, bytes],
    dataset_summary: dict[str, Any] | None = None,
    title: str = "offcourse — UAV trajectory anomaly report",
) -> str:
    supervised = results["models"]["supervised"]
    binary = supervised["binary"]
    multi = supervised["multiclass"]
    unsupervised = results["models"].get("unsupervised", {})
    data = results["data"]
    labels = list(multi["confusion_matrix"]["labels"])

    model_rows = []
    model_rows.append(
        "<tr><td>HistGradientBoosting (supervised)</td>"
        f"<td class='num'>{_fmt(binary['precision'])}</td>"
        f"<td class='num'>{_fmt(binary['recall'])}</td>"
        f"<td class='num'>{_fmt(binary['f1'])}</td>"
        f"<td class='num'>{_fmt(binary['roc_auc'])}</td>"
        f"<td class='num'>{_fmt(binary['false_positive_rate'])}</td></tr>"
    )
    for info in unsupervised.values():
        metrics = info["metrics"]
        model_rows.append(
            f"<tr><td>{html.escape(str(info['name']))}</td>"
            f"<td class='num'>{_fmt(metrics['precision'])}</td>"
            f"<td class='num'>{_fmt(metrics['recall'])}</td>"
            f"<td class='num'>{_fmt(metrics['f1'])}</td>"
            f"<td class='num'>{_fmt(metrics['roc_auc'])}</td>"
            f"<td class='num'>{_fmt(metrics['false_positive_rate'])}</td></tr>"
        )

    class_rows = []
    for label in labels:
        metrics = multi["per_class"][label]
        css = "normal" if label == NORMAL else "anomaly"
        class_rows.append(
            f"<tr><td><span class='tag {css}'>{html.escape(label)}</span></td>"
            f"<td class='num'>{metrics['support']}</td>"
            f"<td class='num'>{_fmt(metrics['precision'])}</td>"
            f"<td class='num'>{_fmt(metrics['recall'])}</td>"
            f"<td class='num'>{_fmt(metrics['f1'])}</td></tr>"
        )

    test_labels = data.get("test_labels", {})
    total_windows = int(data.get("train_windows", 0)) + int(data.get("test_windows", 0))
    anomaly_windows = sum(
        int(count) for label, count in test_labels.items() if label != NORMAL
    )
    dataset_line = ""
    if dataset_summary:
        dataset_line = (
            f"<p class='sub'>{dataset_summary.get('missions', '—')} simulated missions · "
            f"{dataset_summary.get('ticks', '—')} telemetry ticks · "
            f"{total_windows} labelled windows · "
            f"{int(data.get('train_windows', 0))} train / {int(data.get('test_windows', 0))} test windows "
            f"({anomaly_windows} anomalous in test)</p>"
        )
    else:
        dataset_line = (
            f"<p class='sub'>{total_windows} labelled windows · "
            f"{int(data.get('train_windows', 0))} train / {int(data.get('test_windows', 0))} test "
            f"({anomaly_windows} anomalous in test)</p>"
        )

    supervised_macro = _fmt(multi["macro_f1"])
    binary_f1 = _fmt(binary["f1"])
    recall = _fmt(binary["recall"])
    precision = _fmt(binary["precision"])
    if unsupervised:
        best_unsup = max(
            unsupervised.values(),
            key=lambda info: float(info["metrics"].get("roc_auc", 0.0)),
        )
        unsup_auc = _fmt(best_unsup["metrics"]["roc_auc"])
    else:
        unsup_auc = "—"

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
:root {{ --bg:{BG}; --panel:{PANEL}; --text:{TEXT}; --muted:{MUTED}; --line:{GRID}; --path:{PATH}; --alert:{ALERT}; --green:{GREEN}; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--text); font:14px/1.55 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; }}
main {{ max-width:1180px; margin:0 auto; padding:34px 26px 56px; }}
header {{ border-bottom:2px solid var(--text); padding-bottom:16px; margin-bottom:24px; }}
h1 {{ margin:0 0 4px; font-size:24px; letter-spacing:-0.02em; }}
.kicker {{ color:var(--muted); font-size:11px; letter-spacing:0.2em; text-transform:uppercase; }}
.sub {{ color:var(--muted); font-size:12px; margin:10px 0 0; }}
.cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:12px; margin:22px 0 8px; }}
.card {{ background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:14px 16px; }}
.card .k {{ color:var(--muted); font-size:10px; letter-spacing:0.14em; text-transform:uppercase; }}
.card .v {{ font-size:28px; font-weight:700; margin-top:6px; font-variant-numeric:tabular-nums; }}
.card .v.good {{ color:var(--green); }}
.card .v.alert {{ color:var(--alert); }}
h2 {{ font-size:12px; letter-spacing:0.16em; text-transform:uppercase; color:var(--muted); margin:30px 0 12px; }}
table {{ width:100%; border-collapse:collapse; background:var(--panel); border:1px solid var(--line); border-radius:8px; overflow:hidden; }}
th {{ text-align:left; color:var(--muted); font-size:10px; text-transform:uppercase; letter-spacing:0.08em; padding:10px 12px; border-bottom:1px solid var(--line); }}
td {{ padding:9px 12px; border-bottom:1px solid #1c2430; font-size:12.5px; }}
tr:last-child td {{ border-bottom:none; }}
.num {{ text-align:right; font-variant-numeric:tabular-nums; }}
.tag {{ display:inline-block; padding:2px 7px; border-radius:4px; font-size:11px; }}
.tag.normal {{ background:#163022; color:#7ee2a0; }}
.tag.anomaly {{ background:#3a1b1b; color:#ff9b91; }}
.grid {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; align-items:start; }}
.figure-wide {{ grid-column:1 / -1; }}
figure.chart {{ margin:0; background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:10px; }}
figure.chart img {{ width:100%; height:auto; display:block; border-radius:4px; }}
figcaption {{ color:var(--muted); font-size:11px; padding:8px 4px 2px; }}
.note {{ border-left:2px solid var(--muted); padding:4px 0 4px 14px; color:var(--muted); font-size:12px; margin:18px 0; }}
footer {{ margin-top:34px; border-top:1px solid var(--line); padding-top:14px; color:var(--muted); font-size:11px; display:flex; justify-content:space-between; gap:16px; flex-wrap:wrap; }}
@media (max-width:820px) {{ .grid {{ grid-template-columns:1fr; }} }}
@media print {{ body {{ background:#fff; color:#111; }} .card,table,figure.chart {{ background:#fff; border-color:#ccc; }} h2,.sub,.kicker,figcaption,.note,footer,th {{ color:#444; }} }}
</style>
</head>
<body>
<main>
<header>
  <div class="kicker">offcourse · synthetic flight benchmark</div>
  <h1>UAV trajectory anomaly report</h1>
  {dataset_line}
</header>

<section class="cards">
  <div class="card"><div class="k">Supervised macro-F1</div><div class="v good">{supervised_macro}</div></div>
  <div class="card"><div class="k">Anomaly precision</div><div class="v">{precision}</div></div>
  <div class="card"><div class="k">Anomaly recall</div><div class="v">{recall}</div></div>
  <div class="card"><div class="k">Anomaly F1</div><div class="v">{binary_f1}</div></div>
  <div class="card"><div class="k">Best unsupervised ROC-AUC</div><div class="v">{unsup_auc}</div></div>
</section>

<div class="note">Synthetic telemetry from a deterministic UAV simulator: labelled anomalies are injected
into known mission windows, and train/test are split by mission so no ticks leak between splits. These
numbers measure the detector on simulated physics and sensors, not on real flight logs.</div>

<section class="grid">
  <figure class="chart figure-wide"><img src="{_data_uri(plots['hero'])}" alt="Trajectory gallery">
  <figcaption>Six injected anomaly families against the planned route, from held-out test missions.</figcaption></figure>

  <figure class="chart figure-wide"><img src="{_data_uri(plots['timeline'])}" alt="Detection timeline">
  <figcaption>Anomaly probability for one held-out mission; the shaded band is the injected anomaly window.</figcaption></figure>

  <figure class="chart"><img src="{_data_uri(plots['confusion'])}" alt="Confusion matrix">
  <figcaption>Window-level confusion matrix of the supervised detector on held-out missions.</figcaption></figure>

  <figure class="chart"><img src="{_data_uri(plots['importance'])}" alt="Feature importance">
  <figcaption>Permutation importance: macro-F1 drop when each feature is shuffled.</figcaption></figure>
</section>

<h2>Model comparison · held-out windows</h2>
<table>
  <thead><tr><th>Detector</th><th class="num">Precision</th><th class="num">Recall</th><th class="num">F1</th><th class="num">ROC-AUC</th><th class="num">False-positive rate</th></tr></thead>
  <tbody>{''.join(model_rows)}</tbody>
</table>

<h2>Per-class performance · supervised model</h2>
<table>
  <thead><tr><th>Label</th><th class="num">Support</th><th class="num">Precision</th><th class="num">Recall</th><th class="num">F1</th></tr></thead>
  <tbody>{''.join(class_rows)}</tbody>
</table>

<h2>Anomaly families in the simulator</h2>
<table>
  <thead><tr><th>Class</th><th>Physical / sensor mechanism</th><th>Primary telemetry signature</th></tr></thead>
  <tbody>
    <tr><td><span class="tag anomaly">gps_spoofing</span></td><td>stealthy GPS position/altitude bias ramps</td><td>GPS–IMU acceleration residual, GPS–baro altitude residual</td></tr>
    <tr><td><span class="tag anomaly">gps_jamming</span></td><td>satellite dropouts, high HDOP, position jitter</td><td>satellite count, HDOP, GPS–IMU residual, position jitter</td></tr>
    <tr><td><span class="tag anomaly">wind_gust</span></td><td>lateral/vertical gust pushes the airframe</td><td>course–heading crab angle, speed/accel spikes</td></tr>
    <tr><td><span class="tag anomaly">motor_fault</span></td><td>one motor loses thrust; yaw/height disturbance</td><td>motor spread, saturation, altitude/vertical speed, battery draw</td></tr>
    <tr><td><span class="tag anomaly">compass_fault</span></td><td>heading bias ramps on the compass</td><td>compass–gyro residual, course–heading mismatch, curved route</td></tr>
    <tr><td><span class="tag anomaly">waypoint_skip</span></td><td>guidance jumps to a later mission item</td><td>waypoint index jump, distance-to-waypoint jump, course/turn spike</td></tr>
  </tbody>
</table>

<div class="note">Unsupervised detectors (Isolation Forest, MLP autoencoder and LSTM autoencoder) are trained only on
normal training windows, and the feature scaler / sequence normalisation are fitted on normal training
windows only. Their thresholds are the 99th percentile of normal training scores; the reported
false-positive and recall figures are measured on held-out test missions.</div>

<footer>
  <span>offcourse {html.escape(str(results.get('seed', '—')))} · seed {html.escape(str(results.get('seed', '—')))} · {int(results.get('feature_count', 0))} features</span>
  <span>self-contained report · no scripts · no external assets</span>
</footer>
</main>
</body>
</html>
"""


def write_report(path: str | Path, html_text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html_text, encoding="utf-8")
