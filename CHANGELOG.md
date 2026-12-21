# Changelog

All notable changes to `offcourse` are documented here.

## [0.2.0] - 2026-12-21

### Added

- **Temporal LSTM autoencoder** (`lstm.py`, `sequences.py`): dependency-free NumPy encoder–decoder
  LSTM (20 per-tick channels pooled to 12 timesteps, hidden 16), analytic BPTT verified against
  finite differences, trained on normal training sequences only and compared with the other
  detectors in the benchmark/report.
- **Temporal validation suite** (`validation.py`): five-seed multi-seed repetition, leave-one-
  mission-family-out evaluation on unseen trajectory geometry, and an independently coded second
  telemetry source (`alt_source.py`, `alt_pure_pursuit_v1`) with unseen shapes (`figure8`, `spiral`,
  `cascade`), pure-pursuit controller, different noise and anomaly implementations. New CLI
  `offcourse validate`.
- **Real-time causal detection** (`streaming.py`): `StreamingDetector` buffers 24 ticks, scores the
  latest window every 6 new ticks using the same features/sequence tensor as offline scoring, and
  merges detected windows into spans. A test proves event-by-event parity with offline scoring.
- **Live 3D dashboard** (`live.py`, `dashboard_page.py`, CLI `offcourse live`): tick-by-tick replay at
  wall-clock speed, thread-safe `LiveSession`, local stdlib HTTP server and a self-contained Canvas
  dashboard (planned route, reported path, true airframe path, detected spans, probability timeline,
  telemetry tiles, injected truth labelled simulation-only). Committed screenshot
  `docs/live-dashboard.png` and capture script `scripts/capture_live_dashboard.py`.
- **Federated learning experiment** (`federated.py`, CLI `offcourse federated`): five non-IID
  normal-only clients, NumPy MLP autoencoder trained with sample-weighted FedAvg, aggregate-only
  normalisation and scalar threshold exchange, compared with a centralized baseline.
- **Validation documents/artefacts**: `docs/VALIDATION.md`, `docs/validation.json`,
  `docs/federated.json`, `scripts/generate_validation.py`, `scripts/generate_federated.py`.
- `WindowDataset` now carries `mission_kind` and sequence tensor `X_seq`; `generate_in_memory()`
  builds datasets without CSV round-trips for validation and tests.

### Fixed

- **Unsupervised scaler leakage**: the `StandardScaler` was previously fitted on the mixed training
  split, so anomaly statistics influenced the normal-only comparison. It is now fitted only on
  normal training windows (`metadata["scaler_scope"] == "normal_train_only"`), with a regression test;
  the LSTM channel normalisation follows the same rule. Benchmark metrics and artefacts regenerated.
- Live/validation/federated CLI summaries use ASCII-safe separators for legacy terminals.
- Author name corrected to Bahia ZEBBANE in README and the French brief.

### Changed

- Model bundle format `offcourse-model-v2` adds optional temporal LSTM parameters/threshold and
  `scaler_scope` metadata; `predict_windows(bundle, X, X_seq)` validates sequence input.
- README, methodology, design, contributing guide and French project brief updated with the live
  dashboard, temporal model, validation protocol and limits (including honest wind-gust domain shift
  cross-source).
- Test suite expanded with sequence/temporal gradient checks, streaming parity, live HTTP, alternate
  source, validation and federated tests.

## [0.1.0] - 2026-12-20

### Added

- Deterministic UAV mission simulator: five mission families (`survey`, `corridor`, `perimeter`,
  `delivery`, `orbit`), bank-limited waypoint autopilot, wind, GPS/baro/compass/IMU/motor/battery
  telemetry at 5 Hz.
- Six behavioural anomaly injectors: `gps_spoofing`, `gps_jamming`, `wind_gust`, `motor_fault`,
  `compass_fault`, `waypoint_skip`, each with a physical or sensor-level signature and a labelled
  time window.
- Labelled dataset generator with mission-level train/test split (no window leakage), manifest +
  per-mission telemetry CSV files, deterministic seeds.
- Windowed feature extractor (57 features): kinematics, route tracking, waypoint jumps,
  compass–gyro and GPS–IMU consistency, GPS quality, motors and battery.
- Three detectors: Isolation Forest and MLP autoencoder baselines trained on normal windows only,
  plus a supervised HistGradientBoosting classifier for anomaly detection and class attribution.
- Evaluation with binary anomaly metrics, per-class precision/recall/F1, confusion matrix,
  ROC-AUC / average precision, calibrated unsupervised thresholds and permutation feature importance.
- CLI: `offcourse demo`, `simulate`, `train`, `detect`, `version`; JSON output for detections and
  metrics; self-contained HTML report with trajectory gallery, detection timeline, confusion matrix
  and feature importance charts.
- Tests for missions, simulator/anomaly mechanisms, telemetry I/O, features, dataset splits/labels,
  metrics/models, report self-containment and CLI; GitHub Actions CI.
