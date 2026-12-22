import type { MissionState } from "../state/missionReducer";
import { fmtNumber, fmtSigned, labelOf, sourceModeShort, truthOriginLabel } from "../utils/format";

interface SummaryExportProps {
  state: MissionState;
  onClose: () => void;
}

export default function SummaryExport({ state, onClose }: SummaryExportProps) {
  const sessionId = state.sessionId;
  const summary = state.summary;
  const metrics = summary?.model_metrics ?? state.modelMetrics;
  const truth = summary?.truth ?? state.truth;
  const truthKnown = summary?.truth_known ?? state.truthKnown;

  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true" aria-label="Mission summary and export" data-testid="summary-modal">
      <div className="modal-panel wide">
        <div className="modal-head">
          <div>
            <div className="eyebrow">MISSION SUMMARY &amp; EXPORT</div>
            <h2>{state.title || "Active mission"}</h2>
            <div className="panel-subtitle">
              session {sessionId ?? "—"} · {sourceModeShort(state.sourceMode)} · model {state.model?.id ?? "—"}
            </div>
          </div>
          <button type="button" className="btn compact" onClick={onClose} data-testid="summary-close">
            CLOSE
          </button>
        </div>
        <div className="modal-body">
          <div className="summary-cards">
            <div className="summary-card"><span>TICKS</span><strong>{summary?.ticks ?? state.tickCount}</strong></div>
            <div className="summary-card"><span>DURATION</span><strong>{fmtNumber(summary?.duration_s ?? state.durationS, 1)} s</strong></div>
            <div className="summary-card"><span>SCORED WINDOWS</span><strong>{summary?.scored_windows ?? state.predictions.length}</strong></div>
            <div className="summary-card"><span>SUPERVISED SPANS</span><strong>{summary?.detected_spans ?? state.spans.length}</strong></div>
            <div className="summary-card"><span>STATUS</span><strong>{summary?.status ?? state.status}</strong></div>
          </div>

          {!summary ? (
            <div className="empty-inline">
              Mission is still in progress. Event-level metrics and final summary populate when completion is reached, or when you seek to the final tick.
            </div>
          ) : (
            <div className="summary-caveat">{summary.limitations.join(" · ")}</div>
          )}

          <div className="insight-section">
            <div className="mini-heading"><span>PER-MODEL EVENT-LEVEL COMPARISON</span><span className="muted">ground truth separate from ML predictions</span></div>
            <div className="table-wrap">
              <table className="data-table" data-testid="summary-model-metrics">
                <thead>
                  <tr>
                    <th>Model branch</th><th>Status</th><th>Spans</th><th>Matched</th><th>FP spans</th><th>Missed</th><th>Precision</th><th>Recall</th><th>F1</th><th>Mean latency</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(metrics).map(([branch, branchMetrics]) => (
                    <tr key={branch}>
                      <td>{labelOf(branch)}</td>
                      <td>{branchMetrics.available ? "computed" : "truth unavailable"}</td>
                      <td>{branchMetrics.detected_spans}</td>
                      <td>{fmtNumber(branchMetrics.matched_events, 0)}</td>
                      <td>{fmtNumber(branchMetrics.false_positive_spans, 0)}</td>
                      <td>{fmtNumber(branchMetrics.missed_events, 0)}</td>
                      <td>{fmtNumber(branchMetrics.event_precision, 3)}</td>
                      <td>{fmtNumber(branchMetrics.event_recall, 3)}</td>
                      <td>{fmtNumber(branchMetrics.event_f1, 3)}</td>
                      <td>{branchMetrics.mean_detection_latency_s === null ? "—" : `${fmtSigned(branchMetrics.mean_detection_latency_s, 2)} s`}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {Object.values(metrics).some((item) => !item.available) ? (
              <div className="micro-note">Ground truth is unavailable for this source; false positives, missed events, event-level accuracy and latency are intentionally left as unavailable rather than fabricated.</div>
            ) : null}
          </div>

          <div className="summary-two-col">
            <div className="insight-section">
              <div className="mini-heading"><span>GROUND TRUTH (SEPARATE)</span></div>
              {!truthKnown || !truth ? (
                <p className="muted">Ground truth unavailable for this telemetry source.</p>
              ) : truth.injected ? (
                <div className="kv-list">
                  <div><span className="k">Injected anomaly</span><strong>{labelOf(truth.kind)}</strong></div>
                  <div><span className="k">Window</span><strong>{fmtNumber(truth.start_s, 2)}–{fmtNumber(truth.end_s, 2)} s</strong></div>
                  <div><span className="k">Origin</span><strong>{truthOriginLabel(truth.origin)}</strong></div>
                </div>
              ) : (
                <p>No anomaly injected. Any detected span is a false-positive span.</p>
              )}
            </div>
            <div className="insight-section">
              <div className="mini-heading"><span>MODEL WINDOW DETECTIONS</span></div>
              {summary ? (
                <div className="kv-list">
                  {Object.entries(summary.model_window_detections).map(([branch, count]) => (
                    <div key={branch}><span className="k">{labelOf(branch)}</span><strong>{count} flagged windows · {summary.model_span_counts[branch] ?? 0} spans</strong></div>
                  ))}
                </div>
              ) : (
                <p className="muted">Window counts are computed from actual causal predictions during the session.</p>
              )}
            </div>
          </div>

          <div className="export-row">
            <a
              className="btn primary"
              data-testid="export-html"
              href={sessionId ? `/api/sessions/${sessionId}/report?format=html` : "#"}
              download={`offcourse-${sessionId ?? "session"}.html`}
              aria-disabled={!sessionId}
            >
              DOWNLOAD HTML REPORT
            </a>
            <a
              className="btn"
              data-testid="export-json"
              href={sessionId ? `/api/sessions/${sessionId}/report?format=json` : "#"}
              download={`offcourse-${sessionId ?? "session"}.json`}
              aria-disabled={!sessionId}
            >
              DOWNLOAD JSON REPORT
            </a>
            <span className="micro-note">Reports are generated by the backend from the actual session state; ground truth and ML predictions remain separate.</span>
          </div>
        </div>
      </div>
    </div>
  );
}
