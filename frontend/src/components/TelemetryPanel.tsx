import type { MissionState } from "../state/missionReducer";
import {
  gpsQualityIndicator,
  groundSpeed,
  waypointProgress,
} from "../utils/analysis";
import { fmtNumber, fmtSigned } from "../utils/format";

function AttitudeIndicator({ rollDeg, pitchDeg }: { rollDeg: number; pitchDeg: number }) {
  const pitchOffset = Math.max(-26, Math.min(26, (pitchDeg / 45) * 26));
  return (
    <svg viewBox="0 0 96 96" className="attitude-indicator" role="img" aria-label={`Attitude roll ${rollDeg.toFixed(1)} degrees pitch ${pitchDeg.toFixed(1)} degrees`}>
      <defs>
        <clipPath id="attitude-clip">
          <circle cx="48" cy="48" r="42" />
        </clipPath>
      </defs>
      <circle cx="48" cy="48" r="43" fill="#07111b" stroke="#253445" strokeWidth="2" />
      <g clipPath="url(#attitude-clip)">
        <g transform={`rotate(${rollDeg} 48 48) translate(0 ${pitchOffset})`}>
          <rect x="-30" y="-60" width="160" height="112" fill="#163c50" />
          <rect x="-30" y="52" width="160" height="120" fill="#3a2414" />
          <line x1="-20" x2="116" y1="52" y2="52" stroke="#d8e6f4" strokeWidth="1.4" />
          {[-20, 20].map((offset) => (
            <line key={offset} x1="27" x2="69" y1={52 + offset} y2={52 + offset} stroke="rgba(216,230,244,0.45)" strokeWidth="0.8" />
          ))}
        </g>
      </g>
      <path d="M30 48 H41 L45 43 L51 53 L55 48 H66" fill="none" stroke="#f6c76a" strokeWidth="1.8" />
      <circle cx="48" cy="48" r="1.8" fill="#ef4444" />
    </svg>
  );
}

export default function TelemetryPanel({ state }: { state: MissionState }) {
  const entry = state.currentEntry;
  const row = entry?.row ?? null;
  const nav = entry?.navigation ?? state.navigation;
  const latestPrediction = state.predictions.length ? state.predictions[state.predictions.length - 1] : null;
  const gps = gpsQualityIndicator(row);
  const progress = waypointProgress(row, state.planWaypoints.length);
  const motors = row ? [row.motor_1, row.motor_2, row.motor_3, row.motor_4] : null;
  const speed = row ? groundSpeed(row) : null;
  const entropy = latestPrediction?.explanation.predicted.class_uncertainty ?? null;
  const simTruthError = nav?.simulator_truth ?? null;
  const residuals = nav?.sensor_consistency ?? null;

  return (
    <section className="panel-card telemetry-panel" data-testid="telemetry-panel">
      <div className="panel-heading">
        <div>
          <div className="eyebrow">MEASURED TELEMETRY</div>
          <div className="panel-subtitle">
            {row ? `measured onboard sensors · t=${row.t_s.toFixed(2)} s` : "awaiting telemetry"}
          </div>
        </div>
        <span className={`status-pill status-${state.status}`}>{state.status}</span>
      </div>

      <div className="telemetry-top">
        <div className="attitude-wrap">
          <AttitudeIndicator rollDeg={row?.roll_deg ?? 0} pitchDeg={row?.pitch_deg ?? 0} />
          <div className="attitude-numbers">
            <span>ROLL <strong data-testid="telemetry-roll">{fmtSigned(row?.roll_deg, 1)}°</strong></span>
            <span>PITCH <strong data-testid="telemetry-pitch">{fmtSigned(row?.pitch_deg, 1)}°</strong></span>
            <span>HDG <strong data-testid="telemetry-heading">{fmtNumber(row?.heading_deg, 1)}°</strong></span>
          </div>
        </div>
        <div className="progress-block">
          <div className="progress-label">
            <span>MISSION PROGRESS</span>
            <strong data-testid="telemetry-progress">{Math.round(progress * 100)}%</strong>
          </div>
          <div className="progress-track"><div className="progress-fill" style={{ width: `${progress * 100}%` }} /></div>
          <div className="progress-detail">
            WP {row ? Math.round(row.wp_index) : "—"} / {Math.max(0, state.planWaypoints.length - 1)}
            {" · "}target {nav ? fmtNumber(nav.distance_to_active_waypoint_m, 1) : "—"} m away
          </div>
        </div>
      </div>

      <div className="telemetry-grid">
        <div className="metric"><span>ALTITUDE (measured)</span><strong data-testid="telemetry-altitude">{fmtNumber(row?.alt_m, 1)} m</strong></div>
        <div className="metric"><span>VERTICAL SPEED</span><strong>{fmtSigned(row?.vz_mps, 2)} m/s</strong></div>
        <div className="metric"><span>GROUND SPEED</span><strong data-testid="telemetry-speed">{fmtNumber(speed, 2)} m/s</strong></div>
        <div className="metric"><span>AIRSPEED</span><strong>{fmtNumber(row?.airspeed_mps, 2)} m/s</strong></div>
        <div className="metric"><span>POSITION E / N</span><strong>{row ? `${row.x_m.toFixed(1)} / ${row.y_m.toFixed(1)} m` : "—"}</strong></div>
        <div className="metric"><span>BARO ALTITUDE</span><strong>{fmtNumber(row?.baro_alt_m, 1)} m</strong></div>
        <div className="metric"><span>GNSS RAW QUALITY</span><strong data-testid="telemetry-gps" className={`tone-${gps.tone}`} title={gps.note}>{gps.label}</strong></div>
        <div className="metric"><span>BATTERY</span><strong data-testid="telemetry-battery">{fmtNumber(row?.battery_pct, 1)}% · {fmtNumber(row?.battery_v, 1)} V</strong></div>
      </div>

      <div className="motor-block">
        <div className="mini-heading">
          <span>MOTOR OUTPUT · NORMALIZED 0–1 (NOT RPM)</span>
          <span className="muted">blade spin animation ∝ output</span>
        </div>
        <div className="motor-bars" data-testid="telemetry-motors">
          {[0, 1, 2, 3].map((index) => {
            const value = motors ? Math.max(0, Math.min(1, motors[index])) : 0;
            const isLowest = motors ? value === Math.min(...motors) : false;
            return (
              <div className="motor-row" key={`motor-${index}`}>
                <span className="motor-name">M{index + 1}</span>
                <div className="motor-track">
                  <div className={`motor-fill ${isLowest && motors ? "weak" : ""}`} style={{ width: `${value * 100}%` }} />
                </div>
                <span className="motor-value">{motors ? value.toFixed(2) : "—"}</span>
              </div>
            );
          })}
        </div>
        <div className="micro-note">Telemetry provides normalized motor output only; no RPM sensor data is available.</div>
      </div>

      <div className="nav-error-block" data-testid="telemetry-navigation">
        <div className="mini-heading"><span>NAVIGATION ERROR &amp; QUALITY</span></div>
        <div className="nav-grid">
          <div className="metric small">
            <span>SPATIAL DEVIATION</span>
            <strong data-testid="telemetry-spatial-deviation">{fmtNumber(nav?.spatial_deviation_m, 2)} m</strong>
            <small>{nav ? (nav.spatial_deviation_source === "cross_track_to_active_plan_leg" ? "cross-track to active planned leg" : "distance to active waypoint (no plan)") : "—"}</small>
          </div>
          <div className="metric small">
            <span>ALTITUDE ERROR</span>
            <strong data-testid="telemetry-altitude-error">{fmtSigned(nav?.altitude_error_m, 2)} m</strong>
            <small>measured alt − active target wp_alt</small>
          </div>
          <div className="metric small">
            <span>HEADING ERROR</span>
            <strong data-testid="telemetry-heading-error">{fmtSigned(nav?.heading_error_deg, 2)}°</strong>
            <small>wrapped heading − bearing to waypoint</small>
          </div>
          <div className="metric small">
            <span>CROSS-TRACK ERROR</span>
            <strong>{fmtNumber(nav?.cross_track_error_m, 2)} m</strong>
            <small>{nav?.plan_available ? "active leg plan" : "plan unavailable"}</small>
          </div>
          <div className="metric small">
            <span>GPS–BARO ALT DIFF</span>
            <strong>{fmtNumber(residuals?.gps_baro_altitude_difference_m, 2)} m</strong>
            <small>raw residual, not uncertainty bound</small>
          </div>
          <div className="metric small">
            <span>GPS–IMU ACCEL RESIDUAL</span>
            <strong>{fmtNumber(residuals?.gps_imu_accel_residual_mps2, 2)} m/s²</strong>
            <small>finite-difference velocity vs accel</small>
          </div>
          <div className="metric small">
            <span>COMPASS–GYRO RESIDUAL</span>
            <strong>{fmtNumber(residuals?.compass_gyro_residual_dps, 2)} °/s</strong>
            <small>heading rate vs previous gyro</small>
          </div>
          <div className="metric small">
            <span>AIRSPEED–GROUND GAP</span>
            <strong>{fmtNumber(nav?.airspeed_ground_diff_mps, 2)} m/s</strong>
            <small>|ground speed − airspeed|</small>
          </div>
        </div>
        {simTruthError?.available ? (
          <div className="sim-only-note" data-testid="telemetry-sim-gps-error">
            <span className="badge amber">SIMULATION-ONLY</span> GPS vs physical truth: horizontal {fmtNumber(simTruthError.gps_horizontal_error_m, 2)} m · vertical {fmtSigned(simTruthError.gps_vertical_error_m, 2)} m. Never used by inference.
          </div>
        ) : (
          <div className="micro-note">GPS vs simulator physical truth error unavailable for this source.</div>
        )}
      </div>

      <div className="uncertainty-block">
        <div className="mini-heading"><span>UNCERTAINTY / SCORE INDICATORS</span></div>
        <div className="uncertainty-row">
          <div>
            <span className="k">Class entropy (uncalibrated)</span>
            <strong>
              {entropy?.available
                ? `${fmtNumber(entropy.entropy_nats, 3)} nats · normalized ${fmtNumber(entropy.normalized_entropy, 2)}`
                : "—"}
            </strong>
          </div>
          <div>
            <span className="k">Latest supervised score</span>
            <strong>
              {latestPrediction
                ? `${fmtNumber(latestPrediction.anomaly_prob, 3)} · confidence ${fmtNumber(latestPrediction.confidence, 3)}`
                : "—"}
            </strong>
          </div>
        </div>
        <div className="micro-note">
          Entropy is computed from uncalibrated class probabilities. Confidence ≠ calibrated probability; anomaly scores are not calibrated risk.
          GPS quality and sensor residuals are raw indicators, not formal uncertainty intervals.
        </div>
      </div>
    </section>
  );
}
