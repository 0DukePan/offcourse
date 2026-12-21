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
        └── labels (anomaly class, window) ◄── dataset.py
                                               │
                                               ▼
                              extract_windows (24 ticks, stride 6)
                                    57-feature matrix
                                               │
                     ┌─────────────────────────┼─────────────────────────┐
                     ▼                         ▼                         ▼
          Isolation Forest            MLP autoencoder         HistGradientBoosting
          (normal-only)               (normal-only)            (supervised, 7 classes)
                     └─────────────────────────┼─────────────────────────┘
                                               ▼
                                metrics + charts + report.html
```

## Modules

| Module | Responsibility |
|---|---|
| `config.py` | constants, mission/anomaly lists, `SimConfig` (dt, limits, sensor noise) |
| `missions.py` | deterministic waypoint plans for five mission families |
| `anomalies.py` | anomaly catalogue and deterministic anomaly parameter planning |
| `simulator.py` | kinematic autopilot, wind, sensor model, six anomaly mechanisms |
| `telemetry.py` | 28-column schema, units, CSV write/read, finite-value validation |
| `features.py` | sliding-window extraction of 57 features + window metadata |
| `dataset.py` | mission specs, train/test split, generation, manifest/CSV persistence, labels |
| `evaluate.py` | binary, multiclass and unsupervised metrics |
| `models.py` | model fitting, model bundle save/load, window scoring, evaluation/importance |
| `report.py` | matplotlib charts and self-contained HTML report |
| `cli.py` | `demo`, `simulate`, `train`, `detect`, `version` commands |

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

## CLI contracts

| Command | Inputs | Outputs |
|---|---|---|
| `offcourse simulate --out DIR` | seed + per-kind/per-class counts | dataset directory |
| `offcourse train --data DIR` | dataset + seed + optional flags | model bundle (joblib), `results.json`, optional HTML report and chart PNGs |
| `offcourse detect --model FILE --telemetry CSV` | model bundle + one telemetry CSV | merged anomaly spans (text) or JSON with every window prediction; exit 2 on bad input |
| `offcourse demo --out DIR` | seed + counts | full pipeline + report + hero image |
| `offcourse version` | — | version string |

Exit codes: 0 success, 2 validation/IO error (no traceback).

## Model bundle

`save_bundle` writes one compressed joblib object (`offcourse-model-v1`) containing:

- feature names and order (checked on load; a feature drift fails loudly),
- window geometry (`window_ticks`, `window_stride`),
- class list, scaler, supervised classifier, Isolation Forest + threshold,
- optional autoencoder + threshold, and training metadata (seed, window count, summary metrics).

## Report

`render_report` produces one HTML file with inline CSS, base64 PNG images and no scripts or
external references. Charts:

1. trajectory gallery — planned route vs observed path for one held-out mission per anomaly class;
2. detection timeline — anomaly probability over one held-out mission with the injected window
   shaded;
3. window confusion matrix of the supervised model;
4. permutation feature importance.

## Testing strategy

Tests are split by seam:

- **simulator/anomalies** — deterministic outputs, plausible nominal flight, each anomaly
  mechanism changes its physical or sensor signal;
- **features** — shape arithmetic, raw-value agreement, missing-column and short-input errors;
- **dataset** — deterministic specs, disjoint mission split, all labels present, label rules
  (centre vs event-based waypoint skip);
- **models** — metric calculations on known arrays, structured training result, bundle round-trip,
  scoring helper;
- **report** — PNG signatures, self-contained HTML, HTML escaping;
- **CLI** — end-to-end simulate → train → detect in process, JSON structure, error handling, span
  merging, module entry point.

## Extension points

- New mission family: add a shape function in `missions.py`, add to `MISSION_KINDS`.
- New anomaly: add to `ANOMALY_KINDS`, plan parameters in `anomalies.py`, mechanism in
  `simulator.py`, feature(s) in `features.py`, tests and methodology table.
- New detector: add to `models.py`, keep the same window-level evaluation contract.
- Real telemetry: write an adapter to the 28-column CSV schema and use `offcourse detect`.
