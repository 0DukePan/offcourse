# Changelog

All notable changes to `offcourse` are documented here.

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
