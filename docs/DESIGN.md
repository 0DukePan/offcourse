# Design

## Data flow

```
MissionPlan (waypoints, cruise speed, seed)
        │
        ▼
simulate_mission ── anomaly spec ──► telemetry rows (28 onboard columns)
        │                                      │
        │                                      ▼
        │                            CSV per mission + manifest.json
        │                                      │
        ├── labels (anomaly class, window) ◄── dataset.py
        │                                      │
        │                                      ▼
        │                  extract_windows (24 ticks, stride 6) → 57 features
        │                  extract_sequences (24 ticks pooled)  → 12 × 20 tensor
        │                                      │
        │        ┌─────────────────────────────┼───────────────────────────┐
        │        ▼                             ▼                           ▼
        │  Isolation Forest            MLP autoencoder            HistGradientBoosting
        │  (normal-only)               (normal-only)              (supervised, 7 classes)
        │                                         │
        │                              LSTM autoencoder (normal-only, NumPy)
        │                                         │
        │                                         ▼
        │                        metrics + charts + report.html + metrics JSON
        │
        ├──► StreamingDetector (causal 24-tick buffer, stride 6) ──► LiveSession
        │                                                              │
        │                                                              ▼
        │                                                   local HTTP + 3D dashboard (HTML/Canvas)
        │
        ├──► offcourse.web (FastAPI + WebSocket) ──► MissionSession (causal, deterministic seek)
        │        │  sources: primary sim / independent sim / recording replay
        │        │  modules: navigation, explanations, event_metrics, reports, model registry
        │        ▼
        │    React + TypeScript + Vite SPA (Three.js/R3F digital twin, ECharts, bounded store)
        │
        ├──► validation.py: multi-seed / leave-one-family-out / cross-source
        │
        └──► federated.py: 5 non-IID normal-only clients ── FedAvg ── centralized comparison

alt_source.py (independent pure-pursuit simulator, unseen shapes, own anomalies)
        └──────────────────────────────► alternate Dataset / windows for cross-source test
```

## Modules

| Module | Responsibility |
|---|---|
| `config.py` | constants, mission/anomaly lists, `SimConfig` (dt, limits, sensor noise) |
| `missions.py` | deterministic waypoint plans for five mission families |
| `anomalies.py` | anomaly catalogue and deterministic anomaly parameter planning |
| `simulator.py` | primary kinematic autopilot, wind, sensor model, six anomaly mechanisms |
| `telemetry.py` | 28-column schema, units, CSV write/read, finite-value validation |
| `features.py` | sliding-window extraction of 57 features, metadata and single-window helper |
| `sequences.py` | 20 per-tick sequence channels pooled to 12 timesteps for temporal models |
| `dataset.py` | mission specs, train/test split, generation (file or in-memory), labels, window tensors |
| `evaluate.py` | binary, multiclass and unsupervised metrics |
| `lstm.py` | dependency-free NumPy LSTM encoder-decoder autoencoder with analytic BPTT |
| `models.py` | bundle fitting/IO, normal-only scaler, IF + MLP + LSTM + HGB, window/recording scoring |
| `report.py` | matplotlib charts and self-contained HTML report |
| `streaming.py` | causal tick-by-tick window scorer, prediction events with per-branch detector payloads, span tracking |
| `live.py` | live mission builder, thread-safe `LiveSession`, replay loop, local HTTP server |
| `dashboard_page.py` | embedded HTML/CSS/JS 3D dashboard (Canvas, no external assets) |
| `adapters.py` | `PreparedMission`/`TelemetrySource` contracts, source-mode descriptions, documented PX4 mapping skeleton |
| `event_metrics.py` | per-branch `SpanTracker` and event-level matching (precision/recall/F1/latency/FP/missed) |
| `navigation.py` | causal cross-track/altitude/heading errors, GPS quality and sensor residuals |
| `explanations.py` | category→signal mapping, normal-baseline deviations, observed-window metrics, class entropy, severity heuristic, `SCORE_DEFINITIONS` |
| `alt_source.py` | independent pure-pursuit second simulator, anomaly planner, true-trajectory bundle |
| `validation.py` | multi-seed, leave-one-family-out and cross-source validation plus summaries |
| `federated.py` | NumPy MLP autoencoder, non-IID partitioning, FedAvg experiment |
| `web/app.py` | FastAPI factory, REST/WS routes, SPA fallback, JSON error handlers |
| `web/sessions.py` | `MissionSession` causal loop, seek/rebuild, controls, bounded subscriber queues, generation/seq envelopes |
| `web/sources.py`, `web/models_registry.py`, `web/recordings.py`, `web/reports.py` | prepared missions, lazy bundles/validation, dataset/upload recordings, JSON/HTML reports |
| `cli.py` | `demo`, `live`, `serve`, `validate`, `federated`, `simulate`, `train`, `detect`, `version` |
| `frontend/` | React/TS/Vite SPA: R3F 3D viewport, ECharts, bounded reducer/store, WebSocket client, Vitest/Playwright tests |

## Telemetry schema

Every telemetry CSV has exactly these columns in this order:

| Column | Unit | Meaning |
|---|---|---|
| `t_s` | s | elapsed mission time (5 Hz default) |
| `x_m`, `y_m`, `alt_m` | m | reported local east/north/altitude position |
| `vx_mps`, `vy_mps`, `vz_mps` | m/s | reported velocity |
| `heading_deg` | deg | compass heading (wrapped to −180..180) |
| `roll_deg`, `pitch_deg` | deg | attitude |
| `airspeed_mps` | m/s | indicated airspeed |
| `gyro_z_dps` | deg/s | yaw gyro rate |
| `accel_x_mps2`, `accel_y_mps2`, `accel_z_mps2` | m/s² | IMU acceleration in local frame |
| `baro_alt_m` | m | barometric altitude |
| `gps_sats` | count | satellites used |
| `gps_hdop` | – | horizontal dilution of precision |
| `motor_1` .. `motor_4` | 0..1 | effective motor output |
| `battery_pct` | % | state of charge |
| `battery_v` | V | pack voltage |
| `wp_index` | index | active waypoint |
| `wp_x_m`, `wp_y_m`, `wp_alt_m` | m | active waypoint coordinates |

## Dataset layout

```
dataset/
  manifest.json
  telemetry/
    m000-normal-survey.csv
    m010-gps_spoofing-survey.csv
    ...
```

`manifest.json` (`format: offcourse-dataset-v1`) stores the seed, split counts, mission/anomaly
kind lists, window geometry, simulator config, platform axes (east/north/altitude) and per-mission
entries: id, kind, split, seed, cruise speed, waypoints, duration, tick count, completed flag,
telemetry path and anomaly `{kind, start_s, end_s, params}` or `null`.

`WindowDataset` rows carry `mission_kind` in addition to `mission_id`, `split`, window times and
labels, so validation can leave an entire family out. Each row also carries `X_seq` shaped
`(n, 12, 20)` alongside the 57-column `X`. The alternate source (`alt_pure_pursuit_v1`) builds the
same `Dataset`/`WindowDataset` structures in memory and is not persisted to `telemetry/*.csv` by
default.

## CLI contracts

| Command | Inputs | Outputs |
|---|---|---|
| `offcourse simulate --out DIR` | seed + per-kind/per-class counts | dataset directory |
| `offcourse train --data DIR` | dataset + seed + optional flags (`--no-autoencoder`, `--no-temporal`) | model bundle (joblib), `results.json`, optional HTML report and chart PNGs |
| `offcourse detect --model FILE --telemetry CSV` | model bundle + one telemetry CSV | merged anomaly spans (text) or JSON with every window prediction; exit 2 on bad input |
| `offcourse demo --out DIR` | seed + counts | full pipeline + model + report + hero image |
| `offcourse live --model FILE` | bundle + mission kind/anomaly/seed/speed/threshold/port | live replay in wall-clock time + local dashboard URL; prints detected spans |
| `offcourse serve` | `--host`, `--port`, `--model-dir`, `--data-dir`, `--static-dir`, `--validation-file` | FastAPI + WebSocket platform and built React SPA (lazy web imports) |
| `offcourse validate --out FILE` | seed list + counts | JSON with `multiseed`, `family_holdout`, `cross_source` sections; `--skip-*` flags |
| `offcourse federated --data DIR --out FILE` | dataset (or in-memory generation) + client/round/epoch settings | JSON with client partitions, round log, federated and centralized metrics |
| `offcourse version` | — | version string |

Exit codes: 0 success, 2 validation/IO error (no traceback).

### Live HTTP contract

| Endpoint | Method | Response |
|---|---|---|
| `/` or `/index.html` | GET | embedded dashboard HTML (`text/html; charset=utf-8`) |
| `/api/state` | GET | JSON snapshot: `meta`, `status`, `tick`, `t_s`, `duration_s`, `plan`, `path`, `true_path`, `current`, `events`, `spans`, `truth`, `summary` |
| `/api/health` | GET | `{"status":"ok"}` |
| `/missing` | GET | 404 plain text |

The dashboard polls `/api/state`; all HTML/CSS/JS is inline with no external requests. `LiveSession`
state is copied under a lock; the server is a daemon-threaded stdlib `ThreadingHTTPServer` bound to
`127.0.0.1` by default and shut down when the replay loop ends.

## Web platform contract (v0.3.0)

Full details: [WEB_PLATFORM.md](WEB_PLATFORM.md). Summary of the platform-facing contract:

| Endpoint | Method | Response |
|---|---|---|
| `/api/health`, `/api/meta` | GET | service status; kinds/shapes/source modes/score definitions/buffer limits + live-adapter note |
| `/api/models`, `/api/models/{id}` | GET | bundle listing/errors; detail with branches, thresholds, provenance, feature importance |
| `/api/validation` | GET | committed `docs/validation.json` or `available:false` with reason |
| `/api/recordings` | GET/POST | dataset + uploaded recordings; multipart CSV upload validated via `read_telemetry_csv` |
| `/api/sessions` | POST | create prepared-mission session (`source`: simulation/independent/recording, model, seed/anomaly/shape/recording, speed, threshold, autoplay) |
| `/api/sessions`, `/api/sessions/{id}` | GET/DELETE | snapshots/list, stop + remove |
| `/api/sessions/{id}/control` | POST | `pause`, `resume`, `restart`, `seek` (`tick` or `t_s`), `speed`, `stop` |
| `/api/sessions/{id}/report?format=json\|html` | GET | actual session-state report download |
| `/ws/sessions/{id}` | WS | `snapshot`, `telemetry`, `prediction`, `control`, `session_reset`, `mission_complete`, `error`; optional client `ping`/`control` |

Every envelope carries monotonic `seq`, `generation` and `session_id`. `seek(t_s)` maps to the
latest row with `t_s <= target`; prefix rebuild resets the detector/trackers and replays
`rows[:tick+1]` silently (deterministic equality with forward play and immunity to mutated future
rows). The client reducer ignores stale/duplicate `seq` or generations, dedupes ticks/predictions,
and replaces state atomically on snapshots. Server subscriber queues and client histories are
bounded. Source modes: `precomputed_simulation_playback`, `precomputed_independent_playback`,
`recording_replay`, reserved `live_telemetry` (no adapter connected).

## Model bundle

`save_bundle` writes one compressed joblib object (`offcourse-model-v2`) containing:

- feature names and order (checked on load; feature drift fails loudly),
- window geometry (`window_ticks`, `window_stride`),
- class list, normal-only `StandardScaler`, supervised classifier, Isolation Forest + threshold,
- optional MLP autoencoder + threshold and optional `NumpyLSTMAutoencoder` + threshold,
- optional temporal branch metadata (`scaler_scope: normal_train_only`, seed, train window count),
- optional `normal_feature_stats` (mean/std/quantiles/min/max/count) computed only from normal
  training windows for web explanations; older bundles without it load with baseline fallback.

`predict_windows(bundle, X, X_seq)` requires `X_seq` when the bundle contains a temporal branch and
validates shapes; bundles without the temporal/autoencoder branches remain valid for lightweight
use. Bundles saved with the older v1 format are rejected by the format check.

## Report

`render_report` produces one HTML file with inline CSS, base64 PNG images and no scripts or
external references. Charts:

1. trajectory gallery — planned route vs observed path for one held-out mission per anomaly class;
2. detection timeline — anomaly probability over one held-out mission with the injected window
   shaded;
3. window confusion matrix of the supervised model;
4. permutation feature importance.

The model-comparison table is built from `results["models"]`, so the LSTM row appears automatically
when the temporal branch was trained.

## Testing strategy

Tests are split by seam:

- **simulator/anomalies** — deterministic outputs, plausible nominal flight, each anomaly
  mechanism changes its physical or sensor signal;
- **features/sequences** — shape arithmetic, raw-value agreement, missing-column/short-input errors,
  finite 20-channel sequence extraction matching window geometry;
- **temporal** — analytic LSTM BPTT gradients checked against finite differences, loss decrease,
  perturbation detection;
- **dataset** — deterministic specs, disjoint mission split, all labels present, label rules
  (centre vs event-based waypoint skip), sequence tensor presence;
- **models** — metric calculations, normal-only scaler regression, structured training result,
  bundle round-trip with temporal branch, scoring helper;
- **streaming/live** — causal parity with offline `score_recording`, buffer/span lifecycle, input
  validation, dashboard HTTP endpoints, end-to-end replay with ephemeral port;
- **validation** — multi-seed aggregation, family holdout, cross-source payload, CLI output;
- **alt source** — unseen geometries, schema validity, label coverage;
- **federated** — analytic MLP gradients, client partitioning, round log, metric bounds, CLI output;
- **report** — PNG signatures, self-contained HTML, HTML escaping;
- **CLI** — end-to-end simulate → train → detect, live invalid-argument handling, validation and
  federated commands, JSON structure, module entry point;
- **web backend** — FastAPI TestClient: meta/models/validation/recordings upload validation, session
  lifecycle for simulation/independent/dataset/uploaded CSV, WebSocket streaming and envelopes,
  pause/resume/restart/speed/seek (tick and exact `t_s` mapping), deterministic seek equality and
  future-row mutation immunity, reconnect snapshot/seq-generation handling, stripped optional
  branches, bounded queues/disconnect cleanup, report JSON/HTML escaping and truth separation;
- **frontend unit (Vitest/RTL)** — coordinate/geometry mapping, analysis/navigation helpers,
  reducer seq/generation/dedupe/reset/reconnect, WebSocket backoff client, timeline time/tick seek,
  bounded/downsample helpers, terminology/labels, charts, panels, GLB header/license/rotor tests;
- **Playwright E2E** — deterministic real-server run with the built SPA and default artifact:
  simulation streaming/GLB/trajectories/detection/inspector/reports/insights, playback controls and
  seek, cameras/PiP/quality/fullscreen, recording upload without fabricated truth, independent
  source, and 1920×1080 / 1440×900 / 1024×768 screenshots.

## Extension points

- New mission family: add a shape function in `missions.py`, add to `MISSION_KINDS`.
- New anomaly: add to `ANOMALY_KINDS`, plan parameters in `anomalies.py`, mechanism in
  `simulator.py` (and independently in `alt_source.py` if it should be cross-source tested),
  feature(s) in `features.py` / `sequences.py`, tests and methodology table.
- New detector: add to `models.py` (or a new module) keeping the window-level evaluation contract;
  optional branches must follow the normal-only training rule and store their thresholds.
- New temporal model: replace/extend `lstm.py`; preserve the `(n, 12, 20)` input contract and keep
  normal-only normalisation in the bundle.
- Real telemetry / PX4: write an adapter to the 28-column telemetry rows; feed recorded rows to
  `score_recording`/`detect` or `PreparedMission` for the web platform. `PX4_TOPIC_MAPPING` and
  [PX4_INTEGRATION.md](PX4_INTEGRATION.md) document the target mapping; `PX4TelemetryAdapter` is an
  explicit placeholder that raises until verified against a real PX4 log. No live adapter is
  connected in v0.3.0.
- Live dashboard: `LiveSession.update` is the only coupling between replay and UI; the HTML/JS page
  is embedded in `dashboard_page.py` and must stay free of external assets.
- Web platform: add sources under `offcourse.web.sources` (`PreparedMission`), new API/WS payload
  fields in `web/sessions.py` and `frontend/src/types.ts`, keeping seq/generation compatibility and
  causal prefix seek semantics. Update `docs/WEB_PLATFORM.md` and tests when contracts change.
