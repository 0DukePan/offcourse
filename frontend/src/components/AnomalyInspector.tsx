import type { MissionState } from "../state/missionReducer";
import type { AnomalySpan } from "../types";
import { findSpanLatency, findSpanPrediction } from "../utils/analysis";
import { fmtNumber, fmtPercent, fmtSigned, labelOf, spanKey, truthOriginLabel } from "../utils/format";

interface AnomalyInspectorProps {
  state: MissionState;
  selectedSpan: AnomalySpan | null;
  onSelectSpan: (key: string | null) => void;
}

export default function AnomalyInspector({ state, selectedSpan, onSelectSpan }: AnomalyInspectorProps) {
  const fallbackSpan = state.spans.length ? state.spans[state.spans.length - 1] : null;
  const span = selectedSpan ?? fallbackSpan;
  const spanIndex = span ? state.spans.findIndex((item) => spanKey(item) === spanKey(span)) : -1;
  const prediction = findSpanPrediction(state.predictions, span);
  const latency = spanIndex >= 0 ? findSpanLatency(spanIndex, state.eventMetrics) : null;
  const explanation = prediction?.explanation ?? null;
  const observed = explanation?.observed ?? null;
  const affected = explanation?.affected_signals ?? [];
  const severity = span?.severity ?? prediction?.severity ?? null;
  const truth = state.truth;
  const isLatestFallback = span !== null && selectedSpan === null;

  return (
    <section className="panel-card inspector-panel" data-testid="inspector">
      <div className="panel-heading">
        <div>
          <div className="eyebrow">ANOMALY INSPECTOR</div>
          <div className="panel-subtitle">
            {span
              ? isLatestFallback
                ? "latest detection (select a marker/timeline span for focus)"
                : "selected ML detection · causal window evidence"
              : "ML detections and ground truth are kept separate"}
          </div>
        </div>
        {span && !isLatestFallback ? (
          <button type="button" className="btn compact ghost" onClick={() => onSelectSpan(null)}>
            CLEAR
          </button>
        ) : null}
      </div>

      {!span ? (
        <div className="empty-inline">
          No ML detection yet. The detector only flags a window once the supervised label is non-normal and the anomaly score reaches the threshold.
        </div>
      ) : (
        <div className="inspector-body">
          <div className="inspector-title-row">
            <div>
              <div className="inspector-label" data-testid="inspector-category">
                {labelOf(span.label)}
              </div>
              <div className="inspector-meta">
                window {fmtNumber(span.start_s, 1)}–{fmtNumber(span.end_s, 1)} s · first detected {fmtNumber(span.first_detected_s, 1)} s · {span.windows} window{span.windows === 1 ? "" : "s"}
                {span.ongoing ? " · ONGOING" : ""}
              </div>
            </div>
            <div className="inspector-badges">
              <span className={`severity-badge severity-${severity?.level ?? "none"}`} data-testid="inspector-severity" title={severity?.basis}>
                SEVERITY (HEURISTIC): {(severity?.level ?? "—").toUpperCase()}
              </span>
            </div>
          </div>

          <div className="inspector-grid">
            <div className="metric small">
              <span>ANOMALY SCORE</span>
              <strong data-testid="inspector-confidence">{fmtNumber(prediction?.anomaly_prob ?? span.max_anomaly_prob, 3)}</strong>
              <small>1 − P(normal) · uncalibrated</small>
            </div>
            <div className="metric small">
              <span>CONFIDENCE</span>
              <strong>{fmtNumber(prediction?.confidence, 3)}</strong>
              <small>max class prob. · uncalibrated</small>
            </div>
            <div className="metric small">
              <span>DETECTION LATENCY</span>
              <strong data-testid="inspector-latency">
                {latency === null ? "unavailable" : `${fmtSigned(latency, 2)} s`}
              </strong>
              <small>{state.eventMetrics?.available ? "first detected window end − truth start" : "requires ground truth"}</small>
            </div>
            <div className="metric small">
              <span>ANCHOR LOCATION</span>
              <strong>
                {fmtNumber(span.anchor.x_m, 1)}, {fmtNumber(span.anchor.y_m, 1)}, {fmtNumber(span.anchor.alt_m, 1)} m
              </strong>
              <small>t={fmtNumber(span.anchor.t_s, 2)} s · measured GPS anchor</small>
            </div>
          </div>

          <div className="inspector-section">
            <div className="mini-heading">
              <span>PREDICTED VS OBSERVED</span>
              <span className="muted">{explanation?.baseline_available ? "normal-training baseline available" : "baseline unavailable"}</span>
            </div>
            <div className="pred-vs-obs">
              <div>
                <span className="k">Predicted behaviour</span>
                <p>{explanation?.predicted.expected_behavior ?? "No prediction window found for this span."}</p>
              </div>
              <div>
                <span className="k">Observed telemetry (causal window)</span>
                {observed ? (
                  <ul className="observed-list">
                    <li>Route deviation <strong>{fmtNumber(observed.route_spatial_deviation_m, 2)} m</strong> ({observed.route_deviation_source.replaceAll("_", " ")})</li>
                    <li>Altitude error <strong>{fmtSigned(observed.altitude_error_m, 2)} m</strong> · Heading error <strong>{fmtSigned(observed.heading_error_deg, 2)}°</strong></li>
                    <li>GPS–IMU residual <strong>{fmtNumber(observed.gps_imu_residual_mean_mps2, 2)} m/s²</strong> · GPS–baro <strong>{fmtNumber(observed.gps_baro_residual_max_m, 2)} m</strong></li>
                    <li>Compass–gyro residual <strong>{fmtNumber(observed.compass_gyro_residual_max_dps, 2)} °/s</strong> · crab <strong>{fmtNumber(observed.course_heading_diff_max_deg, 2)}°</strong></li>
                    <li>GNSS raw <strong>{fmtNumber(observed.gps_satellites, 0)} sats</strong> · HDOP <strong>{fmtNumber(observed.gps_hdop, 2)}</strong></li>
                    <li>Motor output spread <strong>{fmtNumber(observed.motor_spread_max_normalized, 2)}</strong> · lowest p10 <strong>{fmtNumber(observed.motor_min_p10_normalized, 2)}</strong> (normalized)</li>
                    <li>Max waypoint jump <strong>{fmtNumber(observed.max_waypoint_index_jump_steps, 0)}</strong> · distance jump <strong>{fmtNumber(observed.max_waypoint_distance_jump_m, 1)} m</strong></li>
                  </ul>
                ) : (
                  <p className="muted">Observed metrics unavailable for this span (retained prediction window not found).</p>
                )}
              </div>
            </div>
          </div>

          <div className="inspector-section">
            <div className="mini-heading">
              <span>AFFECTED TELEMETRY SIGNALS</span>
              <span className="muted">{explanation?.baseline_scope ?? "no baseline"}</span>
            </div>
            {affected.length ? (
              <div className="signal-list" data-testid="inspector-signals">
                {affected.map((signal) => (
                  <div className="signal-row" key={signal.feature}>
                    <div className="signal-main">
                      <strong>{signal.signal}</strong>
                      <small>{signal.description}</small>
                    </div>
                    <div className="signal-values">
                      <strong>{fmtNumber(signal.value, 3)} {signal.unit}</strong>
                      {signal.baseline_available ? (
                        <small title={`normal mean ${fmtNumber(signal.normal_mean, 3)}, p99 ${fmtNumber(signal.normal_p99, 3)}, p01 ${fmtNumber(signal.normal_p01, 3)}`}>
                          normal μ {fmtNumber(signal.normal_mean, 2)} · p99 {fmtNumber(signal.normal_p99, 2)} · z {fmtSigned(signal.z_score, 2)} · {signal.status.replaceAll("_", " ")}
                        </small>
                      ) : (
                        <small>normal baseline unavailable (older bundle without stats)</small>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <div className="empty-inline">No affected-signal list for this span.</div>
            )}
          </div>

          <div className="inspector-section">
            <div className="mini-heading"><span>MODEL VOTES (THIS WINDOW)</span></div>
            <div className="vote-row">
              {prediction
                ? Object.entries(prediction.detectors).map(([branch, payload]) =>
                    payload ? (
                      <span key={branch} className={`vote-chip ${payload.detected ? "flag" : ""}`}>
                        {labelOf(branch)}: {payload.detected ? "FLAG" : "clear"}
                      </span>
                    ) : null,
                  )
                : <span className="muted">—</span>}
            </div>
            <div className="micro-note">
              Severity is a display heuristic from score bands + span persistence, not a calibrated risk. Confidence and anomaly score are uncalibrated model outputs.
            </div>
          </div>

          <div className="truth-card" data-testid="inspector-truth">
            <div className="mini-heading">
              <span>GROUND TRUTH · SEPARATE FROM ML PREDICTIONS</span>
              {truth?.origin ? <span className="badge amber">{truthOriginLabel(truth.origin)}</span> : null}
            </div>
            {!state.truthKnown || !truth ? (
              <div className="micro-note">
                Ground truth unavailable for this telemetry source. Event-level accuracy/latency and truth markers are not computed.
              </div>
            ) : truth.injected ? (
              <div className="truth-detail">
                <div><span className="k">Injected fault</span><strong>{labelOf(truth.kind)}</strong></div>
                <div><span className="k">Truth window</span><strong>{fmtNumber(truth.start_s, 2)}–{fmtNumber(truth.end_s, 2)} s</strong></div>
                <div><span className="k">Truth anchor</span><strong>{truth.anchor ? `${fmtNumber(truth.anchor.x_m, 1)}, ${fmtNumber(truth.anchor.y_m, 1)}, ${fmtNumber(truth.anchor.alt_m, 1)} m` : "—"}</strong></div>
                <div><span className="k">Coordinate source</span><strong>{truth.anchor?.coordinate_source ?? "—"}</strong></div>
                {truth.anchor?.measured_gps_position ? (
                  <div><span className="k">Measured GPS at anchor</span><strong>{fmtNumber(truth.anchor.measured_gps_position.x_m, 1)}, {fmtNumber(truth.anchor.measured_gps_position.y_m, 1)}, {fmtNumber(truth.anchor.measured_gps_position.alt_m, 1)} m</strong></div>
                ) : null}
                <div className="micro-note">Ground-truth labels/markers are never passed to the streaming detector.</div>
              </div>
            ) : (
              <div className="micro-note">Simulator/dataset truth: no anomaly injected in this mission. Any ML detection is a false-positive span.</div>
            )}
          </div>
        </div>
      )}
    </section>
  );
}
