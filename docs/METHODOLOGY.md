# Methodology

This document describes how `offcourse` generates telemetry, injects anomalies, extracts
features and sequences, trains detectors, streams detections in real time and validates them. The
short version: the simulators are deterministic and synthetic; every claim in the README comes from
a held-out benchmark or validation suite and can be reproduced with one command.

## 1. Primary simulation model

The primary airframe is a kinematic waypoint follower rather than a 6-DOF rigid-body model. That
choice is deliberate: a behavioural simulator is fast, deterministic, needs no GPU or Unreal Engine,
and still produces the coupled trajectory/sensor signatures the detector must learn.

### State and autopilot

At 5 Hz (`dt = 0.2 s`) the simulator evolves true `(x, y, alt)`, heading `ψ`, airspeed, vertical
speed and battery. The autopilot:

- picks the active waypoint and advances when the reported position is within 5 m horizontally
  and 2.5 m vertically (hold 1.2 s after the final waypoint);
- computes a heading error from the **reported compass heading** and a turn rate clipped to
  0.55 rad/s;
- slows near waypoints and on sharp turns, with horizontal acceleration clipped to 2 m/s²;
- climbs/descends toward the target altitude at ≤ 2.4 m/s with vertical acceleration ≤ 1.5 m/s²;
- integrates true ground velocity = airspeed along heading + wind + gust;
- **navigates using the reported (possibly degraded) GPS position and compass**, so sensor
  anomalies alter the flown trajectory.

Base wind varies between 0.5 and 2.0 m/s with slow deterministic oscillation, plus sensor noise
drawn from a seeded NumPy generator.

### Sensor outputs

Telemetry has 28 explicitly-unitised columns (see [DESIGN.md](DESIGN.md#telemetry-schema)):

- GPS-derived navigation position `x_m, y_m, alt_m`, velocities `vx_mps, vy_mps, vz_mps`,
  `gps_sats`, `gps_hdop`;
- independent `baro_alt_m`;
- compass `heading_deg`, attitude `roll_deg, pitch_deg`, `airspeed_mps`;
- IMU `gyro_z_dps`, `accel_x_mps2, accel_y_mps2, accel_z_mps2`;
- `motor_1..motor_4`, `battery_pct`, `battery_v`;
- guidance target `wp_index`, `wp_x_m, wp_y_m, wp_alt_m`.

No hidden truth column (true position, wind, fault flag) is part of the telemetry CSV.

## 2. Mission families

Five deterministic planners generate different route geometries, speeds, altitudes and turn
patterns from a mission seed:

| Kind | Shape |
|---|---|
| `survey` | six-point serpentine sweep over a rectangular area |
| `corridor` | six-point linear inspection with alternating lateral offsets |
| `perimeter` | closed five-to-seven-sided polygon patrol |
| `delivery` | out-and-back run with a shortcut return |
| `orbit` | transit leg then a seven-point circular loiter |

Each plan is rotated randomly, recentred at the origin, given 32–58 m altitude variation and an
8.0–11.5 m/s cruise speed.

## 3. Anomaly injection

`make_anomaly(kind, nominal_duration_s, seed)` picks a start between roughly 25% and 55% of the
nominal flight and a duration inside the remaining mission. Anomaly mission simulation is capped
at nominal duration + 45 s.

| Class | Parameters | Effect |
|---|---|---|
| `gps_spoofing` | horizontal offset 13–24 m, vertical 1.5–3.5 m, ramp 1.8–3.0 s, 6–10 s | smooth GPS bias ramps in/hold/out; reported position, velocity and altitude diverge from IMU truth; autopilot follows the spoofed navigation |
| `gps_jamming` | position σ 1.4–2.6 m, velocity σ 2.0–3.8 m/s, satellite drop 6–10, HDOP +3.5–7, 5–8 s | jittery navigation, satellite count collapses, HDOP spikes |
| `wind_gust` | horizontal gust 5.5–9.5 m/s, vertical 0.6–1.6 m/s, ramp 1.0–1.8 s, 5.5–9 s | true ground velocity pushed off heading; crab angle, ground/air speed gap and acceleration spike; GPS/IMU sensors stay consistent |
| `motor_fault` | one motor, loss 55–78%, yaw sign, ramp 0.4–0.9 s, 6.5–10 s | that motor's effective output drops, collective rises, yaw disturbance and vertical sag appear |
| `compass_fault` | heading bias 28–58°, ramp 1.3–2.2 s, 7–10 s | compass heading drifts from the true heading and gyro; autopilot steers a curve or loop |
| `waypoint_skip` | jump of two mission items, 2.5–3.5 s event window | active waypoint index jumps by 2, target distance and heading change abruptly |

### Labelling

Windows are 24 ticks (4.8 s at 5 Hz) long with a 6-tick (1.2 s) stride. A window is labelled:

- **continuous anomalies** — by whether its centre time falls inside `[start_s, end_s]`;
- **`waypoint_skip`** — by whether the window contains the discontinuity `start_s`; the later
  flight is ordinary waypoint following on the remaining mission items and labelled normal.

The dataset split is **by mission**, stratified by mission family and anomaly class: the final
30% of each group is held out (at least one train and one test mission when a group has ≥ 2
missions). No mission contributes windows to both splits.

## 4. Features and temporal sequences

### Tabular window features (57)

57 features are computed per window from telemetry only (full list and descriptions in
`offcourse.features.FEATURE_DESCRIPTIONS`):

- **Kinematics** — ground speed mean/std/max/net change rate, vertical speed, altitude change,
  horizontal IMU acceleration mean/max/std, vertical acceleration variability, acceleration jerk,
  roll/pitch statistics, position second-difference acceleration.
- **Heading & course** — compass turn-rate mean/max, gyro turn-rate mean/max, compass–gyro
  residual mean/max, ground course vs compass heading (crab) mean/max, course turn rate.
- **GPS consistency & quality** — GPS–IMU residual mean/RMS/net-slope, GPS–baro altitude residual
  mean/max, satellite mean/min, HDOP mean/max.
- **Route tracking** — distance to active waypoint mean/max/end and max jump, waypoint progress
  rate, max waypoint index jump, bearing-to-waypoint errors against course and heading, altitude
  tracking error.
- **Actuators & energy** — motor spread mean/max, minimum motor output mean/10th percentile,
  saturation fraction, battery drop.
- **Airspeed** — indicated airspeed mean/std and mean ground/air speed gap.

### Sequence channels (20 channels × 12 timesteps)

For the temporal branch, `sequences.py` computes 20 unitless per-tick channels from the same
observed telemetry: ground speed, vertical speed, compass heading rate, yaw gyro rate,
compass–gyro residual, course–heading mismatch (crab), horizontal acceleration magnitude, accel
jerk, GPS–IMU velocity residual, GPS–baro residual, satellite count, HDOP, motor spread, minimum
motor output, waypoint distance, waypoint-index step, airspeed/ground-speed gap, bearing/course
error, altitude tracking error and roll. Each 24-tick window is pooled into 12 timesteps (means of
consecutive tick pairs), giving a `(windows, 12, 20)` tensor. No hidden simulator truth is used.

## 5. Detectors

The unsupervised feature scaler (`StandardScaler`) is fitted on **normal training windows only**;
the LSTM sequence normalisation is likewise computed from normal training sequences only. The
scaled matrices are used only by the unsupervised detectors; the supervised classifier uses raw
features. Unsupervised thresholds are the 99th percentile of normal training scores/errors.

| Detector | Training data | Notes |
|---|---|---|
| **HistGradientBoostingClassifier** | all labelled training windows, inverse-frequency class weights | 300 iterations, learning rate 0.06, 31 leaves, l2 0.5, min 8 samples/leaf, fixed seed |
| **Isolation Forest** | normal training windows only, normal-only standardisation | 300 trees, `contamination="auto"`, score = negative mean path length; threshold = 99th percentile of normal training scores |
| **MLP autoencoder** | normal training windows only, normal-only standardisation | 24-12-24 ReLU, Adam, early stopping, reconstruction MSE; threshold = 99th percentile of normal training errors |
| **LSTM autoencoder** | normal training sequences only, normal-only channel standardisation | NumPy encoder–decoder LSTM (20 → 16 latent → 16 hidden decoder → 20 linear output), 30 Adam epochs, batch 64, lr 0.01; analytic BPTT verified against finite differences in tests; threshold = 99th percentile of normal training reconstruction errors |

Window predictions for the supervised model are `argmax` class probabilities; the binary anomaly
score is `1 − P(normal)`. The LSTM branch is optional when a bundle is trained with
`--no-temporal`, and optional MLP autoencoder with `--no-autoencoder`. A model bundle saved with the
temporal branch requires the sequence tensor at prediction time and fails loudly if it is missing.

## 6. Real-time streaming and live dashboard

`StreamingDetector` (`streaming.py`) keeps a causal buffer of the most recent `window_ticks` (24)
telemetry rows. Once the buffer is full it scores the latest window every `stride` (6) new ticks —
first at tick 24, then 30, 36, … — using the same 57-feature vector and LSTM sequence channels as
offline `score_recording`. No future tick is used. A test replays an anomalous mission tick-by-tick
and verifies that event count, window times, predicted labels, anomaly probabilities and confidence
match the offline extractor for every window.

Detected windows (predicted fault ≠ normal and `anomaly_prob ≥ threshold`, default 0.5) are merged
into spans with start/end time, window count, mean/max probability and an `ongoing` flag.

`offcourse live` replays a deterministic simulated mission at 5 Hz wall-clock time (or `--speed N`),
updates a thread-safe `LiveSession` (plan waypoints, reported path, true airframe path, telemetry,
events, spans, injected truth) and serves:

| Endpoint | Content |
|---|---|
| `GET /` | embedded self-contained HTML dashboard (Canvas 3D, timeline, telemetry cards; no external scripts/fonts/CDNs) |
| `GET /api/state` | JSON snapshot polled by the page roughly every 100 ms |
| `GET /api/health` | `{"status":"ok"}` |

The dashboard displays the planned route, reported telemetry path (highlighted red on detected
spans), true simulator path, current UAV marker/heading, latest window prediction, per-detector
flags, telemetry tiles, scenario truth (*simulation only*), detected spans and a probability
timeline with threshold and truth-window markers. The server binds `127.0.0.1` by default and stops
after the mission unless `--linger` is given.

### Interactive web platform semantics (v0.3.0)

`offcourse serve` streams the same simulator rows through the same `StreamingDetector` over a
FastAPI/WebSocket backend to an interactive Three.js/ECharts SPA (details:
[WEB_PLATFORM.md](WEB_PLATFORM.md)). Every session declares a `source_mode`:
`precomputed_simulation_playback` and `precomputed_independent_playback` generate rows at session
start (primary or independent simulator) and stream them as precomputed playback with *online,
causal* per-window inference; `recording_replay` replays a dataset CSV or uploaded CSV;
`live_telemetry` is reserved for a future external adapter and is not connected (the UI entry is
disabled). No telemetry is presented as a live hardware feed.

Source separation is strict:

- Planned route (cyan dashed) comes only from mission waypoints.
- Simulator physical truth (green) exists only for primary/independent simulator sessions and is
  exposed separately (`sim_truth_positions`, `simulator_truth` navigation field, truth metadata).
- Measured GPS telemetry (violet dashed, `x_m/y_m/alt_m`) is the sole input to inference and
  navigation; ML-detected anomaly segments overlay the measured path in red. Recordings have no
  physical truth and pose follows measured GPS, explicitly labeled.
- Ground truth labels/truth markers are amber and separate from ML predictions; the detector never
  reads truth or future rows.

**Causal seek.** `seek(t_s)` targets the latest row with `t_s <= target` (no interpolation).
Backend seeking creates a fresh `StreamingDetector` and per-branch span trackers, replays only the
prefix `rows[:tick+1]` silently, and increments a `generation` counter. Tests prove equality with
forward consumption and immunity to mutating future rows. Slow motion (0.25×/0.5×) and speeds up to
8× are supported. WebSocket messages carry monotonic `seq` and `generation`; clients ignore
duplicate/out-of-order same-generation messages and replace state atomically from reconnect
snapshots.

**Per-branch comparison and event metrics.** Every branch present in the bundle is compared per
window: supervised HGB (class label, class probabilities, confidence, anomaly score
`1 − P(normal)`, threshold), Isolation Forest, and optional MLP/LSTM autoencoders (raw score,
threshold, score/threshold ratio). Detection spans are compared to truth events by one-to-one greedy
positive-overlap matching (category match preferred for supervised): event precision, recall, F1,
category accuracy, false-positive spans, missed events, and signed detection latency
(`first_detected_s − truth.start_s`, where `first_detected_s` is the end of the first causal window
opening the span). Metrics are `available:false` with null values when truth is unavailable.

**Explanations, uncertainty indicators and score terminology.** Per-window explanations map the
predicted fault category to relevant telemetry features and compare causal window features with the
normal-training baseline (`normal_feature_stats`: only normal training windows). Observed metrics
(route deviation, altitude/heading errors, GPS–IMU/baro residuals, compass–gyro residual, motor
spread/minimum/saturation, waypoint jumps) and predicted-vs-observed text are telemetry-derived.
Displayed indicators are explicitly separated:

- **confidence** — maximum supervised class probability; uncalibrated, not probability of
  correctness;
- **anomaly_prob** (API field retained for compatibility) — supervised anomaly score
  `1 − P(normal)`, uncalibrated;
- **unsupervised score / threshold ratio** — IF path score or AE/LSTM reconstruction MSE and ratio;
  not probabilities;
- **class entropy** — Shannon entropy of uncalibrated class probabilities (indicator only);
- **GPS quality / sensor residuals** — raw indicators, not calibrated uncertainty intervals;
- **operational severity** — display heuristic only: high `≥0.90`, medium `≥0.70`, low `≥0.50`
  supervised anomaly score, with low/medium bumped one level for spans of `≥5` windows. Not a
  calibrated risk.

Motors `motor_1..motor_4` are normalized output `0..1`, never RPM; propeller animation speed is
proportional to normalized output. No probability calibration or confidence interval is invented.

## 7. Validation protocol

### Default benchmark

Seed `20261220`; 110 missions (50 normal, 10 per anomaly class), 77 train / 33 test missions,
21,062 ticks, 2,283 train windows / 853 test windows (106 anomalous). Metrics on held-out missions:

- binary anomaly detection: precision, recall, F1, accuracy, ROC-AUC, average precision, false
  positive rate and a 2×2 confusion matrix;
- multi-class attribution: per-class precision/recall/F1/support, confusion matrix, accuracy,
  macro-F1 and weighted F1;
- unsupervised detectors: ROC-AUC, average precision, precision/recall/F1 at the calibrated
  threshold, normal-window false-positive rate and per-class recall;
- feature importance: permutation importance on a 40% sample of held-out windows with 3 repeats,
  scoring macro-F1 (the drop when a feature is shuffled).

Default result (corrected normal-only scaler):

| Detector | Precision | Recall | F1 | ROC-AUC | FPR |
|---|---:|---:|---:|---:|---:|
| HistGradientBoosting (supervised) | 0.959 | 0.887 | **0.922** | 0.995 | 0.005 |
| MLP autoencoder | 0.887 | 0.443 | 0.591 | 0.958 | 0.008 |
| LSTM autoencoder | 0.793 | 0.434 | 0.561 | 0.966 | 0.016 |
| Isolation Forest | 0.722 | 0.245 | 0.366 | 0.907 | 0.013 |

Supervised accuracy is 0.980 and macro-F1 is 0.919. Full raw metrics are in `docs/results.json`.

### Multi-seed

Five seeds (`20261220, 7, 42, 1234, 2026`) each regenerate 110 missions and retrain all detectors
from scratch. Report mean ± population standard deviation over the runs:

- supervised macro-F1 **0.935 ± 0.014**, anomaly F1 **0.927 ± 0.013**, ROC-AUC **0.997 ± 0.001**,
  FPR **0.009 ± 0.002**;
- unsupervised ROC-AUC: MLP AE 0.975 ± 0.009, LSTM AE 0.973 ± 0.004, Isolation Forest 0.925 ± 0.014.

### Leave-one-mission-family-out (unseen trajectory geometry)

For each family, train on the **training split of the other four families** and test on **all
missions of the held-out family**. Mean across the five folds: macro-F1 **0.918 ± 0.028**, anomaly F1
**0.897 ± 0.052**; per-family macro-F1 ranges from 0.876 (`survey`) to 0.960 (`corridor`). The held-out
geometry and its missions are never seen in training; anomaly semantics and schema are shared.

### Independent second telemetry source (`alt_pure_pursuit_v1`)

`alt_source.py` is a separately coded simulator that emits the same 28 columns:

- unseen shapes `figure8`, ascending `spiral` and zig-zag `cascade` (not in the primary families);
- pure-pursuit target bearing, first-order turn-rate and airspeed lags, different acceptance radius,
  hold time, cruise speeds and mission lengths;
- different wind, sensor noise levels, motor mixing/battery model and its own anomaly planner and
  six anomaly mechanisms (different parameter ranges and code path);
- dataset: 36 missions (4 normal per shape, 4 per anomaly class), 2,011 windows, all used as external
  test data.

Train on the primary training split, evaluate unchanged on the alternate source: supervised accuracy
0.977, macro-F1 **0.829**, anomaly F1 **0.847**, recall 0.821, ROC-AUC **0.989**, FPR 0.009.
Per-class F1: gps_jamming 0.94, motor_fault 0.91, compass_fault 0.86, gps_spoofing 0.85,
waypoint_skip 0.85, **wind_gust 0.41** (domain shift). Unsupervised ROC-AUC: LSTM AE **0.960**
(FPR 0.012), MLP AE 0.900, Isolation Forest 0.797. This is a cross-simulator check, not PX4/Gazebo
or real-flight validation.

### Federated learning (FedAvg)

`federated.py` partitions the **normal training windows** into five non-IID clients (one mission
family per client) and trains a NumPy 57 → 16 → 57 tanh autoencoder for 6 rounds × 2 local Adam
epochs (same total epoch budget as the centralized baseline):

1. clients send feature mean/variance aggregates; the server combines them into a shared
   normalisation (no raw windows shared);
2. each round, clients start from global weights, train locally and return weights; the server
   performs sample-weighted FedAvg;
3. after training, each client returns one scalar 99th-percentile reconstruction error; the server
   combines them into a scalar threshold.

Raw telemetry, raw windows and timestamps never leave a client. Result: federated ROC-AUC **0.968**,
F1 **0.571**, FPR 0.012; centralized baseline ROC-AUC 0.968, F1 0.559, FPR 0.013. See
[`VALIDATION.md`](VALIDATION.md) for full tables.

## 8. Limitations

- **Synthetic benchmark only.** These numbers come from simulated telemetry with injected
  anomalies from two independently coded simulators. They are not evidence of accuracy on real
  flights; validate on real logs before any operational use. PX4 SITL/Gazebo are not bundled.
- **Simplified physics.** The primary airframe is a kinematic autopilot (no 6-DOF dynamics, no
  detailed aerodynamics beyond wind/GPS models); the alternate source adds lags and different
  dynamics but remains a simplified simulation.
- **Domain shift is real.** Cross-source supervised F1 drops from 0.922 to 0.847 and `wind_gust` to
  0.41 on the alternate source. Synthetic-to-synthetic transfer is useful evidence, not a guarantee.
- **One anomaly per mission, one vehicle.** Multi-fault and multi-UAV interactions are not modelled;
  unknown open-set anomaly classes are not evaluated.
- **Streaming is desktop replay, not onboard flight-controller firmware.** At 5 Hz a 24-tick window
  spans 4.8 s and scores every 1.2 s, so detection latency is window/stride bound; the dashboards and
  web platform run on a laptop against simulated or replayed telemetry, with no hard real-time
  guarantee. The web platform has no live hardware/PX4 adapter connected; simulation/independent
  sessions are precomputed playback with online causal inference, and recording sessions are CSV
  replay. Confidence, anomaly scores, unsupervised scores and class entropy are uncalibrated model
  outputs/indicators; operational severity is a display heuristic.
- **Federated learning is a software simulation.** Clients are data partitions, not physical
  drones; only FedAvg weight averaging and scalar threshold exchange are explored.
- **Unsupervised thresholds shift under domain change.** Thresholds are calibrated at the 99th
  percentile of normal training scores; measured held-out FPR is reported (0.8–1.6% in the default
  benchmark, 1.2–6.5% cross-source) rather than assumed equal to the calibration target.
- **Temporal model is small.** The LSTM autoencoder is a compact NumPy model (hidden 16, 30 epochs,
  12 pooled timesteps) chosen so the project stays pip-installable without a deep-learning runtime;
  no Transformer or systematic hyperparameter sweep is included.

## 9. Against real telemetry

The detector consumes the 28-column schema in [DESIGN.md](DESIGN.md#telemetry-schema). To score a
real UAV log, export it to that schema (same column names and units; `wp_*` columns can come from
the mission plan, `x/y/alt` from the autopilot's reported local position, `accel_*` from the IMU
in the same local frame). Then either score offline or stream:

```sh
offcourse detect --model offcourse-demo/model.joblib --telemetry myflight.csv --json
offcourse live --model offcourse-demo/model.joblib --speed 1   # simulated feed today
```

Things to check before trusting the output: coordinate frame/units, sign conventions, whether
GPS altitude and barometric altitude are both available, whether `accel_x/y` include gravity or
not, and the sensor rates (the model expects 5 Hz; resample or retrain with a matching window
duration). `StreamingDetector` is designed so an adapter can feed live rows from MAVLink/PX4 or
AirSim without changing features, models or thresholds.

PX4 SITL / Gazebo / AirSim / Unreal Engine were allowed by the brief but are not bundled; none was
installed in the development environment. An adapter from ULog/MAVLink recordings to this schema
and a PX4 SITL + Gazebo run are the natural next validation steps ([PX4_INTEGRATION.md](PX4_INTEGRATION.md)
documents the target mapping and verification checklist; the shipped `PX4TelemetryAdapter` is a
placeholder that raises until verified). The shipped alternate source provides an
independent-simulator check in the meantime. The web platform's `live_telemetry` source mode is
reserved and disabled until such an adapter is implemented and validated.

## 10. Reproducibility

- Every random draw comes from a seed: mission seeds are derived from the dataset seed, anomaly
  parameters from mission seed + 7919, model randomness from the training seed. LSTM/MLP/federated
  NumPy initialisations are seeded and deterministic.
- `python scripts/generate_benchmark.py` regenerates `docs/hero.png`, `docs/results.json` and
  `docs/report.html` with the default seed.
- `python scripts/generate_validation.py` regenerates `docs/validation.json` (multi-seed, unseen
  family, cross-source).
- `python scripts/generate_federated.py` regenerates `docs/federated.json`.
- `python scripts/capture_live_dashboard.py --model offcourse-demo/model.joblib` regenerates the
  committed legacy dashboard screenshot in headless Edge/Chrome if available.
- `python scripts/build_web_artifact.py` regenerates the committed default web model bundle and
  `model-info.json`; `cd frontend && npm run build` builds the SPA and
  `npx playwright test` re-runs the deterministic E2E suite and regenerates `docs/web-app*.png`.
- `pytest -q` covers the simulator mechanisms, sequence channels, analytic LSTM/MLP gradients,
  feature extraction, splits/labels, metric calculations, model bundle round-trip, causal streaming
  parity with offline scoring, live HTTP endpoints, web API/WebSocket/seek/robustness, validation
  aggregations, the alternate source, federated learning, report self-containment and the CLI
  pipeline (see `tests/`). Frontend unit tests (`npm test`), strict typecheck and Playwright E2E
  cover the web UI, protocol dedupe, seek/camera/quality controls, recording replay and GLB asset
  integrity.
