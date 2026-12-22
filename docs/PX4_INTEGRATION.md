# PX4 / external live telemetry integration guide

The web platform reserves `source_mode = "live_telemetry"` for a future external telemetry adapter
(e.g. PX4 ULog replay, PX4 SITL/MAVLink stream, or another autopilot). **No such adapter is
implemented, connected or validated in v0.3.0.** The disabled selector entry, `/api/meta`
(`live_telemetry_available: false`, `live_telemetry_note`) and the `PX4TelemetryAdapter` placeholder
(state explicitly) make that boundary clear. The current source modes are precomputed simulator
playback and CSV recording replay; inference is causal per received window in all modes.

## 1. Existing seam

- `offcourse.adapters.TelemetrySource` — protocol with `source_name` and
  `prepare(config) -> PreparedMission`.
- `offcourse.adapters.PreparedMission` — rows (dicts of the 28 telemetry columns), plan waypoints,
  optional truth metadata, optional physical truth positions, `source_mode`, duration, metadata.
- `offcourse.adapters.PX4_TOPIC_MAPPING` — documented mapping targets for every telemetry column.
- `offcourse.adapters.validate_px4_mapping()` — consistency check (every column minus `t_s` is
  targeted; tests enforce it).
- `offcourse.adapters.PX4TelemetryAdapter` — placeholder that raises `NotImplementedError` until a
  mapping is implemented and verified against a real PX4 log. It implements the source contract
  name and declares `source_mode = "live_telemetry"`.

The platform consumes the exact 28-column schema documented in [DESIGN.md](DESIGN.md#telemetry-schema)
and used by `StreamingDetector` (24 ticks at 5 Hz, stride 6, 57 features, 12×20 LSTM tensor). An
adapter must produce rows with those column names and units; it must not change features, models or
thresholds to compensate for its transport.

## 2. Target mapping (to be verified against a real log)

| PX4 source / topic | Target columns | Conversion notes |
|---|---|---|
| `vehicle_local_position` (`x`, `y`, `z`, `vx`, `vy`, `vz`, `heading`) | `x_m`, `y_m`, `alt_m`, `vx_mps`, `vy_mps`, `vz_mps`, `heading_deg` | PX4 local frame is NED (x north, y east, z down). Map offcourse `x_m = east (PX4 y)`, `y_m = north (PX4 x)`, `alt_m = -z`, `vx_mps = vy`, `vy_mps = vx`, `vz_mps = -vz`. Reconcile heading convention and wrap to −180..180. Resample to 5 Hz. |
| `vehicle_attitude` (quaternion) | `roll_deg`, `pitch_deg`, `heading_deg` | Convert quaternion to Euler in a consistent aerospace convention; use as attitude reference and reconcile yaw with `vehicle_local_position.heading`. |
| `sensor_gps` / `vehicle_gps_position` | `gps_sats`, `gps_hdop` | Use receiver-reported satellites and dilution. If the topic lacks HDOP, document it and do not invent a value. |
| `sensor_combined` / `vehicle_imu` | `gyro_z_dps`, `accel_x_mps2`, `accel_y_mps2`, `accel_z_mps2` | Rad/s → deg/s; rotate body-frame IMU vectors into the offcourse east/north/up frame; keep gravity convention consistent with `accel_*` (the model expects reported acceleration in the local horizontal/vertical frame, not raw specific force). |
| `battery_status` | `battery_pct`, `battery_v` | `remaining` fraction × 100 → percent; voltage in volts. |
| `actuator_motors` / `actuator_outputs` | `motor_1`..`motor_4` | Map normalized effective commands to 0..1. This is **normalized motor output, never RPM**. Document mapping order if channels are not 1:1 with the simulated airframe. |
| `mission` / `vehicle_mission` / trajectory setpoint | `wp_index`, `wp_x_m`, `wp_y_m`, `wp_alt_m` | Convert active mission item/local setpoint into the same local east/north/alt frame; preserve active-index transitions so `waypoint_skip` features remain meaningful. |
| `airspeed_validated` / differential pressure | `airspeed_mps` | Indicated airspeed in m/s; if only pressure is available, convert with documented air density (state the approximation). |
| barometer (`vehicle_air_data` / `sensor_baro`) | `baro_alt_m` | Align pressure-altitude datum with reported GPS altitude so the GPS–baro residual is meaningful. |
| timestamp | `t_s` | Elapsed seconds from the first row, strictly increasing; resample/reject irregular rates rather than pretending 5 Hz. |

The full tuple is in `src/offcourse/adapters.py::PX4_TOPIC_MAPPING` and is the source of truth.

## 3. What must be checked before enabling a live adapter

1. **Frame and unit verification**: compare converted rows against a known PX4 local position and
   telemetry plot; verify east/north/altitude axes, heading wrap, yaw/gyro sign, and accelerometer
   gravity convention.
2. **Rate and window**: the model expects 5 Hz rows over a 24-tick (4.8 s) window with 6-tick (1.2 s)
   stride. The adapter must timestamp, resample or reject data accordingly.
3. **Waypoint columns**: PX4 mission topics may not expose per-tick `wp_x_m/wp_y_m/wp_alt_m`; derive
   them from the uploaded mission plan in the same local frame, never from hidden ground truth.
4. **Missing fields**: any unavailable column must be handled explicitly. The 28-column schema is
   required for inference; a partial mapping cannot be passed to `StreamingDetector`.
5. **Anti-leak check**: never map simulator ground truth, estimator truth or operator annotations
   into telemetry inputs; labels/truth must remain separate metadata used only for evaluation.
6. **Causal replay**: feed rows tick-by-tick through `StreamingDetector` (and through the web
   session loop) proving future-row immunity; keep the parity test against offline scoring passing.
7. **Non-misleading UI**: set the session `source_mode` to `live_telemetry` only when an adapter is
   actually connected. Show live-source connectivity and rate; do not label recorded/offline ULogs as
   live. `offcourse serve` currently has no live source registered, so `POST /api/sessions` rejects
   unknown sources and the UI keeps the adapter entry disabled.

## 4. Implementation sketch (future work)

```python
class VerifiedPX4Adapter:
    source_name = "px4_mavlink_live"  # or px4_ulog_replay
    source_mode = "live_telemetry"

    def prepare(self, config: dict[str, Any]) -> PreparedMission:
        # 1. Read/stream PX4 data, convert with PX4_TOPIC_MAPPING.
        # 2. Emit PreparedMission(rows=[...28 cols...], plan_waypoints=..., truth=None,
        #    truth_known=False, sim_truth_positions=None, source_mode="live_telemetry", ...)
        ...
```

For a live stream the session loop would need an async push/pull source rather than the finite
precomputed row list, or a replay adapter that wraps an imported ULog/CSV into `PreparedMission`.
Either implementation must preserve deterministic causal seek/replay semantics or explicitly disable
seek for non-repeatable live streams, and must keep `truth` as separate evaluation metadata only.

This guide intentionally defines a contract and verification checklist, not a claim that PX4
integration has been built or validated.
