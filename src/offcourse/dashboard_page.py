"""Self-contained HTML/CSS/JS page for the live 3D dashboard.

No external scripts, fonts or network assets: the page polls the local
``/api/state`` endpoint twice per second and renders a Canvas-based 3D view,
live window scores, a probability timeline and detected spans.
"""

from __future__ import annotations

DASHBOARD_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>offcourse live — UAV anomaly detection</title>
<style>
  :root {
    --bg: #050b14;
    --panel: rgba(11, 24, 41, 0.86);
    --panel-2: rgba(13, 30, 50, 0.72);
    --line: rgba(148, 163, 184, 0.16);
    --text: #e6eefb;
    --muted: #8fa3bd;
    --cyan: #38bdf8;
    --cyan-soft: rgba(56, 189, 248, 0.16);
    --red: #fb7185;
    --red-soft: rgba(251, 113, 133, 0.15);
    --amber: #fbbf24;
    --green: #34d399;
    --mono: ui-monospace, "Cascadia Mono", "SFMono-Regular", Consolas, monospace;
    --sans: "Segoe UI", Inter, system-ui, -apple-system, sans-serif;
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; min-height: 100%; }
  body {
    background:
      radial-gradient(1200px 700px at 12% -8%, rgba(56, 189, 248, 0.16), transparent 60%),
      radial-gradient(900px 600px at 96% 8%, rgba(251, 113, 133, 0.09), transparent 55%),
      var(--bg);
    color: var(--text);
    font-family: var(--sans);
    -webkit-font-smoothing: antialiased;
  }
  .shell { max-width: 1480px; margin: 0 auto; padding: 20px 22px 28px; }
  .topbar {
    display: flex; align-items: center; justify-content: space-between;
    gap: 18px; flex-wrap: wrap; margin-bottom: 16px;
  }
  .brand { display: flex; align-items: center; gap: 14px; }
  .brand-mark {
    width: 38px; height: 38px; border-radius: 12px; flex: none;
    background: conic-gradient(from 210deg, #38bdf8, #0ea5e9 35%, #1e3a5f 70%, #38bdf8);
    box-shadow: 0 0 0 1px rgba(56, 189, 248, 0.5) inset, 0 0 26px rgba(56, 189, 248, 0.35);
    position: relative;
  }
  .brand-mark::after {
    content: ""; position: absolute; inset: 10px; border-radius: 4px;
    border: 2px solid rgba(5, 11, 20, 0.85); transform: rotate(45deg);
  }
  .eyebrow {
    font-family: var(--mono); font-size: 10.5px; letter-spacing: 0.16em;
    text-transform: uppercase; color: var(--muted);
  }
  h1 { margin: 3px 0 0; font-size: 20px; letter-spacing: -0.02em; font-weight: 650; }
  h1 .thin { color: var(--muted); font-weight: 400; }
  h2 { margin: 3px 0 0; font-size: 14px; font-weight: 550; letter-spacing: -0.005em; }
  .meta-chips { display: flex; gap: 9px; flex-wrap: wrap; }
  .chip {
    background: var(--panel-2); border: 1px solid var(--line); border-radius: 11px;
    padding: 8px 13px; min-width: 86px;
  }
  .chip span { display: block; font-family: var(--mono); font-size: 9.5px; letter-spacing: 0.13em; color: var(--muted); }
  .chip strong { display: inline-flex; align-items: center; gap: 6px; margin-top: 2px; font-family: var(--mono); font-size: 12.5px; font-weight: 600; }
  .status i { width: 7px; height: 7px; border-radius: 50%; background: var(--muted); display: inline-block; }
  .status.live i { background: var(--cyan); box-shadow: 0 0 0 4px rgba(56, 189, 248, 0.16); animation: pulse 1.4s infinite; }
  .status.done i { background: var(--green); box-shadow: 0 0 0 4px rgba(52, 211, 153, 0.14); }
  .status.offline i { background: var(--amber); }
  @keyframes pulse { 50% { opacity: 0.45; } }
  .grid {
    display: grid; gap: 14px;
    grid-template-columns: minmax(0, 1.62fr) minmax(310px, 0.78fr);
    grid-template-areas: "scene side" "timeline timeline";
  }
  .panel {
    background: var(--panel); border: 1px solid var(--line); border-radius: 16px;
    box-shadow: 0 18px 46px rgba(0, 0, 0, 0.28);
    overflow: hidden;
  }
  .scene-panel { grid-area: scene; display: flex; flex-direction: column; min-height: 600px; }
  .side { grid-area: side; display: flex; flex-direction: column; gap: 14px; min-width: 0; }
  .timeline-panel { grid-area: timeline; }
  .panel-head {
    display: flex; align-items: center; justify-content: space-between; gap: 12px;
    padding: 15px 18px 12px;
  }
  .panel-head.compact { padding-bottom: 9px; }
  .scene-hints { font-family: var(--mono); font-size: 10.5px; color: var(--muted); white-space: nowrap; }
  .scene-wrap { position: relative; flex: 1; min-height: 510px; }
  #scene { width: 100%; height: 100%; display: block; cursor: grab; touch-action: none; }
  #scene.dragging { cursor: grabbing; }
  .scene-legend {
    position: absolute; left: 15px; top: 12px; display: flex; flex-wrap: wrap; gap: 6px 12px;
    padding: 9px 11px; border-radius: 10px; background: rgba(5, 11, 20, 0.62);
    border: 1px solid rgba(148, 163, 184, 0.12); backdrop-filter: blur(6px);
    font-size: 10.5px; color: #c7d6e8; pointer-events: none; max-width: calc(100% - 30px);
  }
  .legend-item { display: inline-flex; align-items: center; gap: 6px; white-space: nowrap; }
  .swatch { width: 16px; height: 0; border-top: 2px solid currentColor; display: inline-block; }
  .swatch.dashed { border-top-style: dashed; }
  .swatch.plan { color: #e2e8f0; }
  .swatch.reported { color: var(--cyan); }
  .swatch.true { color: #4ade80; border-top-style: dotted; }
  .swatch.alert { color: var(--red); }
  .swatch.drone { width: 8px; height: 8px; border: 0; border-radius: 50%; background: #f8fafc; box-shadow: 0 0 0 3px rgba(56,189,248,.4); }
  .scene-readout {
    position: absolute; left: 15px; bottom: 12px; font-family: var(--mono); font-size: 10.5px;
    color: #b7c8dc; background: rgba(5, 11, 20, 0.6); border: 1px solid rgba(148, 163, 184, 0.12);
    padding: 7px 10px; border-radius: 8px; max-width: calc(100% - 30px); pointer-events: none;
  }
  .badge {
    font-family: var(--mono); font-size: 10px; letter-spacing: 0.08em; text-transform: uppercase;
    border-radius: 999px; padding: 4px 9px; background: var(--cyan-soft); color: var(--cyan);
    border: 1px solid rgba(56, 189, 248, 0.25); white-space: nowrap;
  }
  .badge.alert { background: var(--red-soft); color: var(--red); border-color: rgba(251, 113, 133, 0.32); }
  .badge.amber { background: rgba(251, 191, 36, 0.12); color: var(--amber); border-color: rgba(251, 191, 36, 0.25); }
  .badge.normal { background: rgba(52, 211, 153, 0.12); color: var(--green); border-color: rgba(52, 211, 153, 0.25); }
  .detection-panel { padding-bottom: 14px; }
  .prob-row { display: flex; align-items: flex-end; gap: 12px; padding: 4px 18px 10px; }
  .prob-value { font-family: var(--mono); font-size: 34px; font-weight: 650; letter-spacing: -0.04em; line-height: 1; color: var(--cyan); }
  .prob-value.alert { color: var(--red); }
  .prob-value.warm { color: var(--amber); }
  .prob-copy { display: flex; flex-direction: column; gap: 2px; padding-bottom: 2px; min-width: 0; }
  .prob-copy span { font-size: 11.5px; color: #c6d4e6; }
  .prob-copy small { font-family: var(--mono); font-size: 10px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .bar { position: relative; height: 8px; margin: 0 18px 12px; background: rgba(148, 163, 184, 0.13); border-radius: 999px; }
  .bar-fill { height: 100%; width: 0%; border-radius: 999px; background: linear-gradient(90deg, #0ea5e9, #38bdf8); transition: width 120ms linear, background 160ms; }
  .bar-fill.hot { background: linear-gradient(90deg, #f97316, #fb7185); }
  .bar-fill.warm { background: linear-gradient(90deg, #eab308, #fbbf24); }
  .bar-threshold { position: absolute; top: -4px; bottom: -4px; left: 50%; width: 2px; background: rgba(251, 191, 36, 0.75); border-radius: 2px; }
  .flag-row { display: flex; gap: 7px; flex-wrap: wrap; padding: 0 18px; }
  .flag {
    font-family: var(--mono); font-size: 9.5px; letter-spacing: 0.04em; padding: 4px 8px; border-radius: 7px;
    color: #8fa3bd; border: 1px solid rgba(148, 163, 184, 0.16); background: rgba(148, 163, 184, 0.05);
  }
  .flag.on { color: var(--red); border-color: rgba(251, 113, 133, 0.35); background: var(--red-soft); }
  .flag.hidden { display: none; }
  .telemetry-panel { padding-bottom: 14px; }
  .tiles { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; padding: 2px 14px 0; }
  .tile { background: rgba(5, 13, 24, 0.5); border: 1px solid rgba(148, 163, 184, 0.1); border-radius: 10px; padding: 9px 11px; min-width: 0; }
  .tile span { display: block; font-family: var(--mono); font-size: 9px; letter-spacing: 0.11em; text-transform: uppercase; color: var(--muted); }
  .tile strong { display: block; margin-top: 4px; font-family: var(--mono); font-size: 14px; font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .tile small { display: block; margin-top: 2px; font-family: var(--mono); font-size: 9.5px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .truth-panel { padding-bottom: 13px; }
  .truth-body { padding: 2px 18px 0; font-size: 12px; color: #cdd9ea; line-height: 1.5; }
  .truth-body strong { font-family: var(--mono); color: var(--amber); font-weight: 600; }
  .truth-body small { display: block; margin-top: 4px; color: var(--muted); font-size: 10.5px; }
  .spans-panel { padding-bottom: 10px; flex: 1; }
  .spans-list { padding: 0 13px 6px; display: flex; flex-direction: column; gap: 6px; max-height: 196px; overflow-y: auto; }
  .span-item {
    display: flex; gap: 9px; align-items: flex-start; background: rgba(251, 113, 133, 0.07);
    border: 1px solid rgba(251, 113, 133, 0.2); border-radius: 9px; padding: 8px 9px;
  }
  .span-item.ongoing { border-color: rgba(251, 191, 36, 0.35); background: rgba(251, 191, 36, 0.07); }
  .span-dot { width: 7px; height: 7px; margin-top: 4px; border-radius: 50%; background: var(--red); flex: none; }
  .span-item.ongoing .span-dot { background: var(--amber); }
  .span-main { min-width: 0; flex: 1; }
  .span-title { font-size: 11.5px; font-weight: 600; display: flex; justify-content: space-between; gap: 8px; }
  .span-title em { font-style: normal; font-family: var(--mono); font-size: 9px; color: var(--amber); letter-spacing: 0.08em; }
  .span-meta { margin-top: 2px; font-family: var(--mono); font-size: 9.5px; color: var(--muted); }
  .empty { font-size: 11.5px; color: var(--muted); padding: 6px 1px 8px; }
  .timeline-panel { padding-bottom: 12px; }
  .timeline-legend { display: flex; flex-wrap: wrap; gap: 5px 12px; font-size: 10.5px; color: #c7d6e8; }
  .timeline-legend .swatch { width: 13px; }
  .timeline-wrap { height: 148px; padding: 0 8px 2px; }
  #timeline { width: 100%; height: 100%; display: block; }
  footer { margin-top: 13px; display: flex; justify-content: space-between; gap: 12px; flex-wrap: wrap; font-family: var(--mono); font-size: 10px; color: #7287a1; }
  @media (max-width: 980px) {
    .grid { grid-template-columns: 1fr; grid-template-areas: "scene" "side" "timeline"; }
    .scene-panel { min-height: 480px; }
    .scene-wrap { min-height: 400px; }
  }
</style>
</head>
<body>
<div class="shell">
  <header class="topbar">
    <div class="brand">
      <div class="brand-mark"></div>
      <div>
        <div class="eyebrow">offcourse / live telemetry</div>
        <h1>UAV anomaly detection <span class="thin">3D replay</span></h1>
      </div>
    </div>
    <div class="meta-chips">
      <div class="chip"><span>MISSION</span><strong id="meta-mission">—</strong></div>
      <div class="chip"><span>SEED</span><strong id="meta-seed">—</strong></div>
      <div class="chip"><span>STATUS</span><strong id="meta-status" class="status"><i></i><span id="status-text">connecting</span></strong></div>
    </div>
  </header>

  <main class="grid">
    <section class="panel scene-panel">
      <div class="panel-head">
        <div>
          <div class="eyebrow">3D trajectory studio</div>
          <h2>Planned route · reported track · detected anomalies</h2>
        </div>
        <div class="scene-hints">drag to orbit · scroll to zoom</div>
      </div>
      <div class="scene-wrap">
        <canvas id="scene"></canvas>
        <div class="scene-legend">
          <span class="legend-item"><span class="swatch plan dashed"></span>planned route</span>
          <span class="legend-item"><span class="swatch reported"></span>reported telemetry path</span>
          <span class="legend-item"><span class="swatch true dashed"></span>true airframe (sim)</span>
          <span class="legend-item"><span class="swatch alert"></span>detected anomaly</span>
          <span class="legend-item"><span class="swatch drone"></span>UAV</span>
        </div>
        <div class="scene-readout" id="scene-readout">waiting for telemetry…</div>
      </div>
    </section>

    <aside class="side">
      <section class="panel detection-panel">
        <div class="panel-head compact">
          <div class="eyebrow">online detector</div>
          <span class="badge" id="latest-label">idle</span>
        </div>
        <div class="prob-row">
          <div class="prob-value" id="prob-value">0%</div>
          <div class="prob-copy">
            <span>anomaly probability</span>
            <small id="prob-sub">waiting for first window…</small>
          </div>
        </div>
        <div class="bar">
          <div class="bar-fill" id="prob-bar"></div>
          <div class="bar-threshold" id="threshold-marker"></div>
        </div>
        <div class="flag-row">
          <span class="flag" id="flag-forest">Isolation forest</span>
          <span class="flag" id="flag-ae">MLP autoencoder</span>
          <span class="flag" id="flag-temporal">LSTM autoencoder</span>
        </div>
      </section>

      <section class="panel telemetry-panel">
        <div class="panel-head compact">
          <div class="eyebrow">onboard telemetry</div>
          <span class="badge" id="tick-badge">tick 0</span>
        </div>
        <div class="tiles">
          <div class="tile"><span>ground speed</span><strong id="tel-speed">—</strong><small id="tel-speed-sub">—</small></div>
          <div class="tile"><span>altitude</span><strong id="tel-alt">—</strong><small id="tel-vz">—</small></div>
          <div class="tile"><span>heading</span><strong id="tel-heading">—</strong><small id="tel-attitude">—</small></div>
          <div class="tile"><span>waypoint</span><strong id="tel-wp">—</strong><small id="tel-wp-dist">—</small></div>
          <div class="tile"><span>GPS quality</span><strong id="tel-gps">—</strong><small id="tel-hdop">—</small></div>
          <div class="tile"><span>motors</span><strong id="tel-motors">—</strong><small id="tel-motor-min">—</small></div>
          <div class="tile"><span>battery</span><strong id="tel-battery">—</strong><small id="tel-battery-v">—</small></div>
          <div class="tile"><span>position</span><strong id="tel-pos">—</strong><small id="tel-pos-sub">east / north</small></div>
        </div>
      </section>

      <section class="panel truth-panel">
        <div class="panel-head compact">
          <div class="eyebrow">scenario truth</div>
          <span class="badge amber">simulation only</span>
        </div>
        <div class="truth-body" id="truth-body">No anomaly injected.</div>
      </section>

      <section class="panel spans-panel">
        <div class="panel-head compact">
          <div class="eyebrow">detected spans</div>
          <span class="badge" id="span-count">0</span>
        </div>
        <div class="spans-list" id="spans-list"><div class="empty">No anomaly detected yet.</div></div>
      </section>
    </aside>

    <section class="panel timeline-panel">
      <div class="panel-head compact">
        <div>
          <div class="eyebrow">anomaly probability timeline</div>
          <h2>Window scores over mission time</h2>
        </div>
        <div class="timeline-legend">
          <span class="legend-item"><span class="swatch reported"></span>anomaly probability</span>
          <span class="legend-item"><span class="swatch alert"></span>detected span</span>
          <span class="legend-item"><span class="swatch alert dashed"></span>injected truth window</span>
          <span class="legend-item"><span class="swatch plan dashed"></span>decision threshold</span>
        </div>
      </div>
      <div class="timeline-wrap"><canvas id="timeline"></canvas></div>
    </section>
  </main>

  <footer>
    <span>offcourse live dashboard · causal window scoring · no external assets</span>
    <span id="footer-meta">—</span>
  </footer>
</div>

<script>
(() => {
  "use strict";

  const LABELS = {
    normal: "Normal",
    gps_spoofing: "GPS spoofing",
    gps_jamming: "GPS jamming",
    wind_gust: "Wind gust",
    motor_fault: "Motor fault",
    compass_fault: "Compass fault",
    waypoint_skip: "Waypoint skip"
  };

  const $ = (id) => document.getElementById(id);
  const scene = $("scene");
  const timeline = $("timeline");
  const ctx = scene.getContext("2d");
  const tctx = timeline.getContext("2d");

  const camera = { yaw: -0.7, pitch: 0.62, zoom: 1.0 };
  const drag = { active: false, x: 0, y: 0 };
  let state = null;
  let fetchError = false;
  let lastDomUpdate = 0;

  const labelOf = (value) => LABELS[value] || String(value || "—").replace(/_/g, " ");
  const num = (value, digits = 1) => {
    const n = Number(value);
    return Number.isFinite(n) ? n.toFixed(digits) : "—";
  };
  const clamp = (value, lo, hi) => Math.min(hi, Math.max(lo, value));
  const setText = (id, text) => { const el = $(id); if (el) el.textContent = text; };

  function fitCanvas(canvas, context) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    const width = Math.max(1, Math.round(rect.width));
    const height = Math.max(1, Math.round(rect.height));
    const bw = Math.round(width * dpr);
    const bh = Math.round(height * dpr);
    if (canvas.width !== bw || canvas.height !== bh) {
      canvas.width = bw;
      canvas.height = bh;
    }
    context.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { width, height };
  }

  // ---------------------------------------------------------------------
  // DOM updates
  // ---------------------------------------------------------------------

  function updateDom() {
    if (!state) return;
    const now = performance.now();
    if (now - lastDomUpdate < 60) return;
    lastDomUpdate = now;

    const meta = state.meta || {};
    setText("meta-mission", (meta.mission_kind || "—") + " · " + (meta.mission_id || ""));
    setText("meta-seed", String(meta.seed ?? "—"));
    const statusEl = $("meta-status");
    let statusClass = "status";
    let statusText = "connecting";
    if (fetchError && state.status !== "finished") {
      statusClass += " offline"; statusText = "reconnecting";
    } else if (state.status === "finished") {
      statusClass += " done"; statusText = "mission complete";
    } else {
      statusClass += " live"; statusText = "live stream";
    }
    statusEl.className = statusClass;
    setText("status-text", statusText);

    const threshold = clamp(Number(meta.threshold ?? 0.5), 0, 1);
    const marker = $("threshold-marker");
    if (marker) marker.style.left = (threshold * 100).toFixed(1) + "%";

    const events = state.events || [];
    const latest = events.length ? events[events.length - 1] : null;
    const probEl = $("prob-value");
    const barEl = $("prob-bar");
    const badgeEl = $("latest-label");
    if (latest) {
      const prob = clamp(Number(latest.anomaly_prob || 0), 0, 1);
      const detected = Boolean(latest.detected);
      setText("prob-value", Math.round(prob * 100) + "%");
      probEl.className = "prob-value" + (detected ? " alert" : (prob >= threshold * 0.65 ? " warm" : ""));
      barEl.style.width = (prob * 100).toFixed(1) + "%";
      barEl.className = "bar-fill" + (detected ? " hot" : (prob >= threshold * 0.65 ? " warm" : ""));
      badgeEl.textContent = labelOf(latest.label);
      badgeEl.className = "badge" + (detected ? " alert" : (latest.label === "normal" ? " normal" : ""));
      setText("prob-sub", "window " + num(latest.window_start_s) + "–" + num(latest.window_end_s) + " s · confidence " + Math.round(Number(latest.confidence || 0) * 100) + "%");
      $("flag-forest").className = "flag" + (latest.isolation_forest_anomaly ? " on" : "");
      if (Object.prototype.hasOwnProperty.call(latest, "autoencoder_anomaly")) {
        $("flag-ae").className = "flag" + (latest.autoencoder_anomaly ? " on" : "");
      } else {
        $("flag-ae").className = "flag hidden";
      }
      if (Object.prototype.hasOwnProperty.call(latest, "temporal_anomaly")) {
        $("flag-temporal").className = "flag" + (latest.temporal_anomaly ? " on" : "");
      } else {
        $("flag-temporal").className = "flag hidden";
      }
    } else {
      setText("prob-value", "0%");
      probEl.className = "prob-value";
      barEl.style.width = "0%";
      barEl.className = "bar-fill";
      badgeEl.textContent = "waiting";
      badgeEl.className = "badge";
      setText("prob-sub", "waiting for first window (" + (meta.window_ticks || 24) + " ticks)…");
      $("flag-forest").className = "flag hidden";
      $("flag-ae").className = "flag hidden";
      $("flag-temporal").className = "flag hidden";
    }

    setText("tick-badge", "tick " + (state.tick ?? 0));
    const current = state.current;
    if (current) {
      const speed = Math.hypot(current.vx_mps || 0, current.vy_mps || 0);
      setText("tel-speed", num(speed, 1) + " m/s");
      setText("tel-speed-sub", "vx " + num(current.vx_mps, 1) + " · vy " + num(current.vy_mps, 1));
      setText("tel-alt", num(current.alt_m, 1) + " m");
      setText("tel-vz", "vz " + num(current.vz_mps, 1) + " m/s");
      setText("tel-heading", num(((Number(current.heading_deg || 0) % 360) + 360) % 360, 0) + "°");
      setText("tel-attitude", "roll " + num(current.roll_deg, 1) + "° · pitch " + num(current.pitch_deg, 1) + "°");
      const planLength = (state.plan && state.plan.waypoints) ? state.plan.waypoints.length : 0;
      setText("tel-wp", "#" + Math.round(Number(current.wp_index || 0)) + (planLength ? " / " + (planLength - 1) : ""));
      setText("tel-wp-dist", "target " + num(current.wp_distance_m, 1) + " m away");
      setText("tel-gps", num(current.gps_sats, 0) + " satellites");
      setText("tel-hdop", "HDOP " + num(current.gps_hdop, 2));
      setText("tel-motors", "spread " + num(Number(current.motor_spread || 0) * 100, 1) + "%");
      setText("tel-motor-min", "lowest " + num(Number(current.motor_min || 0) * 100, 1) + "%");
      setText("tel-battery", num(current.battery_pct, 1) + "%");
      setText("tel-battery-v", num(current.battery_v, 1) + " V");
      setText("tel-pos", num(current.x_m, 0) + " / " + num(current.y_m, 0) + " m");
      setText("tel-pos-sub", num(current.t_s, 1) + " s mission time");
      const active = (state.spans || []).find((span) => span.ongoing);
      setText(
        "scene-readout",
        "t = " + num(current.t_s, 1) + " s  ·  alt " + num(current.alt_m, 1) + " m  ·  " +
        (active ? "DETECTED: " + labelOf(active.label).toUpperCase() : "nominal window")
      );
    }

    const truth = state.truth;
    const truthBody = $("truth-body");
    truthBody.replaceChildren();
    if (truth) {
      const strong = document.createElement("strong");
      strong.textContent = labelOf(truth.kind) + " · " + num(truth.start_s, 1) + "–" + num(truth.end_s, 1) + " s";
      const small = document.createElement("small");
      small.textContent = "Injected into the simulator for display; the online detector does not receive this label.";
      truthBody.append(strong, small);
    } else {
      const span = document.createElement("span");
      span.textContent = "Nominal flight — no anomaly injected.";
      truthBody.append(span);
    }

    const spans = state.spans || [];
    setText("span-count", String(spans.length));
    const list = $("spans-list");
    list.replaceChildren();
    if (!spans.length) {
      const empty = document.createElement("div");
      empty.className = "empty";
      empty.textContent = state.status === "finished" ? "No anomaly detected during this flight." : "No anomaly detected yet.";
      list.append(empty);
    } else {
      spans.slice(-8).reverse().forEach((span) => {
        const item = document.createElement("div");
        item.className = "span-item" + (span.ongoing ? " ongoing" : "");
        const dot = document.createElement("span");
        dot.className = "span-dot";
        const main = document.createElement("div");
        main.className = "span-main";
        const title = document.createElement("div");
        title.className = "span-title";
        const name = document.createElement("span");
        name.textContent = labelOf(span.label);
        title.append(name);
        if (span.ongoing) {
          const live = document.createElement("em");
          live.textContent = "ONGOING";
          title.append(live);
        }
        const metaLine = document.createElement("div");
        metaLine.className = "span-meta";
        metaLine.textContent =
          num(span.start_s) + "–" + num(span.end_s) + " s · max p " +
          Math.round(Number(span.max_anomaly_prob || 0) * 100) + "% · " +
          (span.windows || 0) + " windows";
        main.append(title, metaLine);
        item.append(dot, main);
        list.append(item);
      });
    }

    const summary = state.summary;
    setText(
      "footer-meta",
      summary
        ? "ticks " + summary.ticks + " · windows " + summary.scored_windows + " · detected " + summary.detected_windows + " · spans " + summary.spans
        : "window " + (meta.window_ticks || 0) + " ticks / stride " + (meta.window_stride || 0) + " · threshold " + threshold.toFixed(2)
    );
  }

  // ---------------------------------------------------------------------
  // 3D scene
  // ---------------------------------------------------------------------

  function drawScene() {
    const { width: w, height: h } = fitCanvas(scene, ctx);
    ctx.clearRect(0, 0, w, h);
    const bg = ctx.createLinearGradient(0, 0, 0, h);
    bg.addColorStop(0, "#081423");
    bg.addColorStop(1, "#050b14");
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    if (!state || !state.plan) {
      ctx.fillStyle = "rgba(143,163,189,0.7)";
      ctx.font = "12px ui-monospace, Consolas, monospace";
      ctx.textAlign = "center";
      ctx.fillText("waiting for mission geometry…", w / 2, h / 2);
      return;
    }

    const plan = (state.plan.waypoints || []).map((p) => [p[0], p[1], p[2]]);
    const path = (state.path || []).map((p) => [p[0], p[1], p[2], p[3], p[4]]);
    const truePath = (state.true_path || []).map((p) => [p[0], p[1], p[2]]);
    const all = plan.concat(path.map((p) => [p[1], p[2], p[3]])).concat(truePath);
    if (!all.length) return;

    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, maxZ = 0;
    for (const p of all) {
      if (p[0] < minX) minX = p[0];
      if (p[0] > maxX) maxX = p[0];
      if (p[1] < minY) minY = p[1];
      if (p[1] > maxY) maxY = p[1];
      if (p[2] > maxZ) maxZ = p[2];
    }
    const span = Math.max(maxX - minX, maxY - minY, maxZ * 1.9, 45);
    const cx = (minX + maxX) / 2;
    const cy = (minY + maxY) / 2;
    const cz = maxZ * 0.42;
    const scale = (Math.min(w, h) * 0.72 / span) * camera.zoom;
    const cosY = Math.cos(camera.yaw), sinY = Math.sin(camera.yaw);
    const cosP = Math.cos(camera.pitch), sinP = Math.sin(camera.pitch);

    function proj(x, y, z) {
      const dx = x - cx, dy = y - cy, dz = z - cz;
      const x1 = dx * cosY - dy * sinY;
      const y1 = dx * sinY + dy * cosY;
      const up = dz * cosP - y1 * sinP;
      return { x: w / 2 + x1 * scale, y: h / 2 - up * scale + h * 0.07 };
    }

    // Ground grid at altitude zero.
    const rawStep = span / 7;
    const mag = Math.pow(10, Math.floor(Math.log10(Math.max(rawStep, 1e-6))));
    const norm = rawStep / mag;
    const nice = norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 5 ? 5 : 10;
    const step = nice * mag;
    const gridHalf = span * 0.72;
    const gx0 = Math.floor((cx - gridHalf) / step) * step;
    const gx1 = Math.ceil((cx + gridHalf) / step) * step;
    const gy0 = Math.floor((cy - gridHalf) / step) * step;
    const gy1 = Math.ceil((cy + gridHalf) / step) * step;
    ctx.lineWidth = 1;
    ctx.strokeStyle = "rgba(148, 163, 184, 0.13)";
    for (let x = gx0; x <= gx1 + 1e-6; x += step) {
      const a = proj(x, gy0, 0), b = proj(x, gy1, 0);
      ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
    }
    for (let y = gy0; y <= gy1 + 1e-6; y += step) {
      const a = proj(gx0, y, 0), b = proj(gx1, y, 0);
      ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
    }

    // Shadow of the reported track on the ground plane.
    if (path.length > 1) {
      ctx.beginPath();
      path.forEach((p, i) => {
        const q = proj(p[1], p[2], 0);
        if (i === 0) ctx.moveTo(q.x, q.y); else ctx.lineTo(q.x, q.y);
      });
      ctx.strokeStyle = "rgba(56, 189, 248, 0.14)";
      ctx.lineWidth = 1.5;
      ctx.setLineDash([]);
      ctx.stroke();
    }

    // True airframe path (simulator ground truth; not visible to the detector).
    if (truePath.length > 1) {
      ctx.beginPath();
      truePath.forEach((p, i) => {
        const q = proj(p[0], p[1], p[2]);
        if (i === 0) ctx.moveTo(q.x, q.y); else ctx.lineTo(q.x, q.y);
      });
      ctx.strokeStyle = "rgba(74, 222, 128, 0.42)";
      ctx.lineWidth = 1.4;
      ctx.setLineDash([2, 5]);
      ctx.stroke();
    }

    // Planned route through the commanded waypoints.
    if (plan.length > 1) {
      ctx.beginPath();
      plan.forEach((p, i) => {
        const q = proj(p[0], p[1], p[2]);
        if (i === 0) ctx.moveTo(q.x, q.y); else ctx.lineTo(q.x, q.y);
      });
      ctx.strokeStyle = "rgba(226, 232, 240, 0.72)";
      ctx.lineWidth = 1.5;
      ctx.setLineDash([8, 6]);
      ctx.stroke();
      ctx.setLineDash([]);
      plan.forEach((p, i) => {
        const q = proj(p[0], p[1], p[2]);
        ctx.beginPath();
        ctx.arc(q.x, q.y, i === 0 || i === plan.length - 1 ? 3.6 : 2.5, 0, Math.PI * 2);
        ctx.fillStyle = i === 0 ? "#34d399" : (i === plan.length - 1 ? "#fbbf24" : "rgba(226,232,240,0.85)");
        ctx.fill();
      });
      const first = proj(plan[0][0], plan[0][1], plan[0][2]);
      const last = proj(plan[plan.length - 1][0], plan[plan.length - 1][1], plan[plan.length - 1][2]);
      ctx.font = "600 9px ui-monospace, Consolas, monospace";
      ctx.fillStyle = "rgba(52, 211, 153, 0.9)";
      ctx.textAlign = "left";
      ctx.fillText("START", first.x + 7, first.y - 5);
      ctx.fillStyle = "rgba(251, 191, 36, 0.9)";
      ctx.fillText("END", last.x + 7, last.y - 5);
    }

    // Reported telemetry path, highlighted where anomalies were detected.
    const spans = state.spans || [];
    if (path.length > 1) {
      ctx.lineWidth = 2.5;
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      for (let i = 1; i < path.length; i++) {
        const a = path[i - 1], b = path[i];
        const midT = (a[0] + b[0]) * 0.5;
        const hot = spans.some((s) => midT >= Number(s.start_s) - 0.1 && midT <= Number(s.end_s) + 0.1);
        const pa = proj(a[1], a[2], a[3]);
        const pb = proj(b[1], b[2], b[3]);
        ctx.beginPath();
        ctx.moveTo(pa.x, pa.y);
        ctx.lineTo(pb.x, pb.y);
        if (hot) {
          ctx.strokeStyle = "rgba(251, 113, 133, 0.28)";
          ctx.lineWidth = 8;
          ctx.stroke();
          ctx.strokeStyle = "#fb7185";
          ctx.lineWidth = 3.2;
        } else {
          ctx.strokeStyle = "#38bdf8";
          ctx.lineWidth = 2.5;
        }
        ctx.stroke();
      }
    }

    // Current UAV marker, ground drop line and heading vector.
    const current = state.current;
    if (current) {
      const x = current.x_m, y = current.y_m, z = current.alt_m;
      const p = proj(x, y, z);
      const ground = proj(x, y, 0);
      const active = spans.some((s) => s.ongoing);
      const color = active ? "#fb7185" : "#38bdf8";

      ctx.setLineDash([3, 5]);
      ctx.strokeStyle = active ? "rgba(251, 113, 133, 0.5)" : "rgba(56, 189, 248, 0.42)";
      ctx.lineWidth = 1.1;
      ctx.beginPath(); ctx.moveTo(p.x, p.y); ctx.lineTo(ground.x, ground.y); ctx.stroke();
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.arc(ground.x, ground.y, 4.2, 0, Math.PI * 2);
      ctx.strokeStyle = "rgba(148, 163, 184, 0.5)";
      ctx.lineWidth = 1.1;
      ctx.stroke();

      const rad = Number(current.heading_deg || 0) * Math.PI / 180;
      const arrowLen = Math.max(span * 0.06, 9);
      const hq = proj(x + Math.sin(rad) * arrowLen, y + Math.cos(rad) * arrowLen, z);
      ctx.beginPath();
      ctx.moveTo(p.x, p.y);
      ctx.lineTo(hq.x, hq.y);
      ctx.strokeStyle = "rgba(248, 250, 252, 0.88)";
      ctx.lineWidth = 2;
      ctx.stroke();

      const glow = ctx.createRadialGradient(p.x, p.y, 1, p.x, p.y, 26);
      glow.addColorStop(0, active ? "rgba(251,113,133,0.55)" : "rgba(56,189,248,0.55)");
      glow.addColorStop(1, "rgba(56,189,248,0)");
      ctx.fillStyle = glow;
      ctx.beginPath(); ctx.arc(p.x, p.y, 26, 0, Math.PI * 2); ctx.fill();

      ctx.beginPath();
      ctx.arc(p.x, p.y, 6.2, 0, Math.PI * 2);
      ctx.fillStyle = "#f8fafc";
      ctx.fill();
      ctx.lineWidth = 2.4;
      ctx.strokeStyle = color;
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(p.x, p.y, 2.2, 0, Math.PI * 2);
      ctx.fillStyle = active ? "#fb7185" : "#0ea5e9";
      ctx.fill();
    }

    // Small orientation compass in the corner.
    const ax = 34, ay = h - 34, alen = 22;
    const dirs = [
      { name: "E", v: [1, 0] },
      { name: "N", v: [0, 1] },
    ];
    ctx.font = "600 9px ui-monospace, Consolas, monospace";
    for (const d of dirs) {
      const rx = (d.v[0] * cosY - d.v[1] * sinY);
      const ry = (d.v[0] * sinY + d.v[1] * cosY);
      const ex = ax + rx * alen;
      const ey = ay - (-ry * sinP) * alen;
      ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(ex, ey);
      ctx.strokeStyle = "rgba(148,163,184,0.4)"; ctx.lineWidth = 1; ctx.stroke();
      ctx.fillStyle = "rgba(203,213,225,0.75)";
      ctx.textAlign = "center";
      ctx.fillText(d.name, ax + rx * (alen + 8), ay - (-ry * sinP) * (alen + 8) + 3);
    }
  }

  // ---------------------------------------------------------------------
  // Timeline
  // ---------------------------------------------------------------------

  function drawTimeline() {
    const { width: w, height: h } = fitCanvas(timeline, tctx);
    tctx.clearRect(0, 0, w, h);
    tctx.fillStyle = "rgba(5, 13, 24, 0.55)";
    tctx.fillRect(0, 0, w, h);
    if (!state) return;

    const meta = state.meta || {};
    const threshold = clamp(Number(meta.threshold ?? 0.5), 0, 1);
    const left = 42, right = 16, top = 14, bottom = 25;
    const pw = Math.max(10, w - left - right);
    const ph = Math.max(10, h - top - bottom);
    const maxT = Math.max(Number(state.duration_s || 0), Number(state.t_s || 0), 1);
    const xOf = (t) => left + clamp(t / maxT, 0, 1) * pw;
    const yOf = (p) => top + (1 - clamp(p, 0, 1)) * ph;

    tctx.font = "9px ui-monospace, Consolas, monospace";
    tctx.textAlign = "right";
    tctx.textBaseline = "middle";
    for (const p of [0, 0.5, 1]) {
      const y = yOf(p);
      tctx.strokeStyle = "rgba(148,163,184,0.12)";
      tctx.lineWidth = 1;
      tctx.beginPath(); tctx.moveTo(left, y + 0.5); tctx.lineTo(left + pw, y + 0.5); tctx.stroke();
      tctx.fillStyle = "rgba(143,163,189,0.8)";
      tctx.fillText(Math.round(p * 100) + "%", left - 7, y);
    }

    tctx.textAlign = "center";
    tctx.textBaseline = "top";
    const tickCount = w < 640 ? 4 : 6;
    for (let i = 0; i <= tickCount; i++) {
      const t = maxT * i / tickCount;
      const x = xOf(t);
      tctx.strokeStyle = "rgba(148,163,184,0.12)";
      tctx.beginPath(); tctx.moveTo(x, top); tctx.lineTo(x, top + ph); tctx.stroke();
      tctx.fillStyle = "rgba(143,163,189,0.8)";
      tctx.fillText(t.toFixed(t < 10 ? 1 : 0) + " s", x, top + ph + 7);
    }

    // Injected truth window.
    if (state.truth) {
      const x0 = xOf(Number(state.truth.start_s || 0));
      const x1 = xOf(Number(state.truth.end_s || 0));
      tctx.fillStyle = "rgba(251, 191, 36, 0.09)";
      tctx.fillRect(x0, top, Math.max(1, x1 - x0), ph);
      tctx.setLineDash([4, 4]);
      tctx.strokeStyle = "rgba(251, 191, 36, 0.45)";
      tctx.beginPath();
      tctx.moveTo(x0, top); tctx.lineTo(x0, top + ph);
      tctx.moveTo(x1, top); tctx.lineTo(x1, top + ph);
      tctx.stroke();
      tctx.setLineDash([]);
      tctx.fillStyle = "rgba(251, 191, 36, 0.8)";
      tctx.textAlign = "left";
      tctx.textBaseline = "top";
      tctx.fillText("TRUTH " + labelOf(state.truth.kind), Math.min(x0 + 4, left + pw - 90), top + 3);
    }

    // Detected spans.
    for (const span of (state.spans || [])) {
      const x0 = xOf(Number(span.start_s || 0));
      const x1 = xOf(Number(span.end_s || 0));
      tctx.fillStyle = span.ongoing ? "rgba(251, 191, 36, 0.16)" : "rgba(251, 113, 133, 0.15)";
      tctx.fillRect(x0, top, Math.max(2, x1 - x0), ph);
    }

    // Threshold line.
    const ty = yOf(threshold);
    tctx.setLineDash([5, 4]);
    tctx.strokeStyle = "rgba(226, 232, 240, 0.55)";
    tctx.beginPath(); tctx.moveTo(left, ty); tctx.lineTo(left + pw, ty); tctx.stroke();
    tctx.setLineDash([]);
    tctx.fillStyle = "rgba(226, 232, 240, 0.7)";
    tctx.textAlign = "left";
    tctx.textBaseline = "bottom";
    tctx.fillText("threshold " + threshold.toFixed(2), left + 5, ty - 2);

    const events = state.events || [];
    if (events.length) {
      // Filled area under the probability curve.
      tctx.beginPath();
      events.forEach((event, i) => {
        const x = xOf(Number(event.window_end_s || 0));
        const y = yOf(Number(event.anomaly_prob || 0));
        if (i === 0) tctx.moveTo(x, y); else tctx.lineTo(x, y);
      });
      const lastX = xOf(Number(events[events.length - 1].window_end_s || 0));
      tctx.lineTo(lastX, top + ph);
      tctx.lineTo(xOf(Number(events[0].window_end_s || 0)), top + ph);
      tctx.closePath();
      const fill = tctx.createLinearGradient(0, top, 0, top + ph);
      fill.addColorStop(0, "rgba(56, 189, 248, 0.22)");
      fill.addColorStop(1, "rgba(56, 189, 248, 0.01)");
      tctx.fillStyle = fill;
      tctx.fill();

      // Probability polyline + detected points.
      tctx.beginPath();
      events.forEach((event, i) => {
        const x = xOf(Number(event.window_end_s || 0));
        const y = yOf(Number(event.anomaly_prob || 0));
        if (i === 0) tctx.moveTo(x, y); else tctx.lineTo(x, y);
      });
      tctx.strokeStyle = "#38bdf8";
      tctx.lineWidth = 1.8;
      tctx.lineJoin = "round";
      tctx.stroke();

      events.forEach((event) => {
        if (!event.detected) return;
        const x = xOf(Number(event.window_end_s || 0));
        const y = yOf(Number(event.anomaly_prob || 0));
        tctx.beginPath();
        tctx.arc(x, y, 3.0, 0, Math.PI * 2);
        tctx.fillStyle = "#fb7185";
        tctx.fill();
      });
    } else {
      tctx.fillStyle = "rgba(143, 163, 189, 0.65)";
      tctx.textAlign = "center";
      tctx.textBaseline = "middle";
      tctx.fillText("waiting for the first complete window…", left + pw / 2, top + ph / 2);
    }

    // Current time marker.
    const cxNow = xOf(Number(state.t_s || 0));
    tctx.strokeStyle = "rgba(56, 189, 248, 0.55)";
    tctx.lineWidth = 1;
    tctx.beginPath(); tctx.moveTo(cxNow, top); tctx.lineTo(cxNow, top + ph); tctx.stroke();
  }

  function drawAll() {
    drawScene();
    drawTimeline();
  }

  // ---------------------------------------------------------------------
  // Canvas interaction
  // ---------------------------------------------------------------------

  scene.addEventListener("pointerdown", (event) => {
    drag.active = true;
    drag.x = event.clientX;
    drag.y = event.clientY;
    scene.classList.add("dragging");
    scene.setPointerCapture(event.pointerId);
  });
  scene.addEventListener("pointermove", (event) => {
    if (!drag.active) return;
    const dx = event.clientX - drag.x;
    const dy = event.clientY - drag.y;
    drag.x = event.clientX;
    drag.y = event.clientY;
    camera.yaw += dx * 0.008;
    camera.pitch = clamp(camera.pitch + dy * 0.006, 0.08, 1.42);
    drawScene();
  });
  const endDrag = (event) => {
    drag.active = false;
    scene.classList.remove("dragging");
    try { scene.releasePointerCapture(event.pointerId); } catch (err) { /* ignore */ }
  };
  scene.addEventListener("pointerup", endDrag);
  scene.addEventListener("pointercancel", endDrag);
  scene.addEventListener("wheel", (event) => {
    event.preventDefault();
    camera.zoom = clamp(camera.zoom * (event.deltaY > 0 ? 0.92 : 1.08), 0.45, 3.2);
    drawScene();
  }, { passive: false });
  window.addEventListener("resize", drawAll);

  // ---------------------------------------------------------------------
  // State polling
  // ---------------------------------------------------------------------

  async function poll() {
    try {
      const response = await fetch("/api/state", { cache: "no-store" });
      if (!response.ok) throw new Error("HTTP " + response.status);
      state = await response.json();
      fetchError = false;
      updateDom();
      drawAll();
    } catch (err) {
      fetchError = true;
      if (state) {
        const statusEl = $("meta-status");
        if (state.status !== "finished") {
          statusEl.className = "status offline";
          setText("status-text", "reconnecting");
        }
      } else {
        const statusEl = $("meta-status");
        statusEl.className = "status offline";
        setText("status-text", "waiting for server");
      }
    }
    const delay = state && state.status === "finished" ? 800 : 110;
    window.setTimeout(poll, delay);
  }

  drawAll();
  poll();
})();
</script>
</body>
</html>
"""


def render_dashboard_html() -> str:
    return DASHBOARD_HTML
