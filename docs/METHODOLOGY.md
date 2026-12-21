# Methodology

This document describes how `offcourse` generates telemetry, injects anomalies, extracts
features, trains detectors and evaluates them. The short version: the simulator is deterministic
and synthetic; every claim in the README comes from the held-out benchmark and can be reproduced
with one command.

## 1. Simulation model

The airframe is a kinematic waypoint follower rather than a 6-DOF rigid-body model. That choice is
deliberate: a behavioural simulator is fast, deterministic, needs no GPU or Unreal Engine, and
still produces the coupled trajectory/sensor signatures the detector must learn.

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
  flight is ordinary waypoint following on the remaining mission items and is labelled normal.

The dataset split is **by mission**, stratified by mission family and anomaly class: the final
30% of each group is held out (at least one train and one test mission when a group has ≥ 2
missions). No mission contributes windows to both splits.

## 4. Features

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

## 5. Detectors

| Detector | Training data | Notes |
|---|---|---|
| **HistGradientBoostingClassifier** | all labelled training windows, inverse-frequency class weights | 300 iterations, learning rate 0.06, 31 leaves, l2 0.5, min 8 samples/leaf, fixed seed |
| **Isolation Forest** | normal training windows only, standardised features | 300 trees, `contamination="auto"`, score = negative mean path length; threshold = 99th percentile of normal training scores |
| **MLP autoencoder** | normal training windows only, standardised features | 24-12-24 ReLU, Adam, early stopping, reconstruction MSE; threshold = 99th percentile of normal training errors |

Window predictions for the supervised model are `argmax` class probabilities; the binary anomaly
score is `1 − P(normal)`.

## 6. Evaluation protocol

All metrics are computed on **held-out missions** only. Reported values compare against the
injected label:

- binary anomaly detection: precision, recall, F1, accuracy, ROC-AUC, average precision, false
  positive rate and a 2×2 confusion matrix;
- multi-class attribution: per-class precision/recall/F1/support, confusion matrix, accuracy,
  macro-F1 and weighted F1;
- unsupervised detectors: ROC-AUC, average precision, precision/recall/F1 at the calibrated
  threshold, normal-window false-positive rate and per-class recall;
- feature importance: permutation importance on a 40% sample of held-out windows with 3 repeats,
  scoring macro-F1 (the drop when a feature is shuffled).

### Default benchmark result

Seed `20261220`; 110 missions (50 normal, 10 per anomaly class), 77 train / 33 test missions,
21,062 ticks, 2,283 train windows / 853 test windows (106 anomalous):

| Detector | Precision | Recall | F1 | ROC-AUC | FPR |
|---|---:|---:|---:|---:|---:|
| HistGradientBoosting (supervised) | 0.959 | 0.887 | 0.922 | 0.995 | 0.005 |
| MLP autoencoder | 0.867 | 0.613 | 0.718 | 0.973 | 0.013 |
| Isolation Forest | 0.722 | 0.245 | 0.366 | 0.907 | 0.013 |

Supervised accuracy is 0.980 and macro-F1 is 0.919. The low Isolation Forest recall at a strict
1% threshold alongside its high AUC (0.907) is the expected shape of tree-path anomaly scoring:
ranking is informative, but a single global threshold misses several fault families. Full raw
metrics are in `docs/results.json`.

## 7. Limitations

- **Synthetic benchmark only.** These numbers come from simulated telemetry with injected
  anomalies. They are not evidence of accuracy on real flights; validate on real logs before any
  operational use.
- **Simplified physics.** Kinematic autopilot, no full 6-DOF dynamics, no aerodynamic effects
  beyond wind, no GPS multipath model.
- **One anomaly per mission, one vehicle.** Multi-fault and multi-UAV interactions are not modelled.
- **The detector is offline and window-based.** A 4.8 s window means localisation is at window
  granularity (stride 1.2 s); online/edge deployment needs a streaming pipeline.
- **Unsupervised thresholds are calibrated on normal training windows.** Mission-to-mission shift
  makes held-out FPR slightly larger than the nominal 1% quantile (2.6% in an early sample, 1.3%
  in the default benchmark). Report the measured test FPR, not the calibration target.

## 8. Against real telemetry

The detector consumes the 28-column schema in [DESIGN.md](DESIGN.md#telemetry-schema). To score a
real UAV log, export it to that schema (same column names and units; `wp_*` columns can come from
the mission plan, `x/y/alt` from the autopilot's reported local position, `accel_*` from the IMU
in the same local frame). Then:

```sh
offcourse detect --model offcourse-demo/model.joblib --telemetry myflight.csv --json
```

Things to check before trusting the output: coordinate frame/units, sign conventions, whether
GPS altitude and barometric altitude are both available, whether `accel_x/y` include gravity or
not, and the sensor rates (the model expects 5 Hz; resample or retrain with a matching window
duration).

PX4 SITL / AirSim / Unreal Engine were allowed by the brief but are not bundled. The simulator's
seam is the telemetry CSV; an adapter from ULog/AirSim recordings to this schema would be a
natural next step and does not require changing the feature extractor or models.

## 9. Reproducibility

- Every random draw comes from a seed: mission seeds are derived from the dataset seed, anomaly
  parameters from mission seed + 7919, model randomness from the training seed.
- `python scripts/generate_benchmark.py` regenerates `docs/hero.png`, `docs/results.json` and
  `docs/report.html` with the default seed.
- `pytest -q` covers the simulator mechanisms, feature extraction, splits/labels, metric
  calculations, model round-trip, report self-containment and the CLI pipeline.
