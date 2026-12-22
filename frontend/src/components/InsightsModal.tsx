import type { ModelDetail, ValidationResponse } from "../types";
import { fmtNumber } from "../utils/format";

interface InsightsModalProps {
  validation: ValidationResponse | null;
  modelDetail: ModelDetail | null;
  modelId: string | null;
  onClose: () => void;
}

export default function InsightsModal({ validation, modelDetail, modelId, onClose }: InsightsModalProps) {
  const validationData = validation?.validation;
  const multi = validationData?.multiseed?.summary;
  const family = validationData?.family_holdout;
  const cross = validationData?.cross_source;
  const crossSupervised = (cross?.alternate?.metrics as { supervised?: Record<string, number> } | undefined)?.supervised;
  const familyRecords = family?.records ?? [];

  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true" aria-label="Validation and model insights" data-testid="insights-modal">
      <div className="modal-panel wide">
        <div className="modal-head">
          <div>
            <div className="eyebrow">VALIDATION &amp; MODEL INSIGHTS</div>
            <h2>Scientific artifacts and model provenance</h2>
          </div>
          <button type="button" className="btn compact" onClick={onClose} data-testid="insights-close">
            CLOSE
          </button>
        </div>
        <div className="modal-body two-col">
          <section data-testid="validation-detail">
            <div className="mini-heading"><span>INDEPENDENT VALIDATION ARTIFACT</span><span className="muted">{validation?.file ?? "unavailable"}</span></div>
            {!validation?.available || !validationData ? (
              <div className="empty-inline">{validation?.reason ?? "Validation artifact not loaded."}</div>
            ) : (
              <>
                {multi ? (
                  <div className="insight-section">
                    <h3>Multi-seed evaluation ({validationData?.multiseed?.seeds?.length ?? "—"} seeds)</h3>
                    <div className="kv-grid">
                      <div><span className="k">Supervised macro-F1</span><strong>{fmtNumber(multi.supervised?.macro_f1?.mean, 3)} ± {fmtNumber(multi.supervised?.macro_f1?.std, 3)}</strong></div>
                      <div><span className="k">Anomaly F1</span><strong>{fmtNumber(multi.supervised?.anomaly_f1?.mean, 3)} ± {fmtNumber(multi.supervised?.anomaly_f1?.std, 3)}</strong></div>
                      <div><span className="k">Anomaly ROC-AUC</span><strong>{fmtNumber(multi.supervised?.roc_auc?.mean, 4)} ± {fmtNumber(multi.supervised?.roc_auc?.std, 4)}</strong></div>
                      <div><span className="k">False-positive rate</span><strong>{fmtNumber(multi.supervised?.false_positive_rate?.mean, 4)} ± {fmtNumber(multi.supervised?.false_positive_rate?.std, 4)}</strong></div>
                      {Object.entries(multi.unsupervised ?? {}).map(([branch, metrics]) => (
                        <div key={branch}><span className="k">{branch} ROC-AUC</span><strong>{fmtNumber(metrics?.roc_auc?.mean, 3)} ± {fmtNumber(metrics?.roc_auc?.std, 3)}</strong></div>
                      ))}
                    </div>
                  </div>
                ) : null}
                {family ? (
                  <div className="insight-section">
                    <h3>Leave-one-mission-family-out (unseen geometry)</h3>
                    <div className="table-wrap">
                      <table className="data-table">
                        <thead><tr><th>Held-out family</th><th>Macro-F1</th><th>Anomaly F1</th></tr></thead>
                        <tbody>
                          {familyRecords.map((record) => {
                            const rec = record as { family?: string; skipped?: boolean; metrics?: { supervised?: { macro_f1?: number; anomaly_f1?: number } } };
                            return (
                              <tr key={String(rec.family)}>
                                <td>{rec.family}</td>
                                <td>{rec.skipped ? "skipped" : fmtNumber(rec.metrics?.supervised?.macro_f1, 3)}</td>
                                <td>{rec.skipped ? "—" : fmtNumber(rec.metrics?.supervised?.anomaly_f1, 3)}</td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                  </div>
                ) : null}
                {cross ? (
                  <div className="insight-section">
                    <h3>Cross-source validation · {cross.test_source}</h3>
                    <p className="muted small-copy">
                      Training source: {cross.training_source}. Unseen shapes: {cross.unseen_shapes?.join(", ")}. {cross.alternate?.missions} alternate missions / {cross.alternate?.windows} windows.
                    </p>
                    <div className="kv-grid">
                      <div><span className="k">Supervised macro-F1</span><strong>{fmtNumber(crossSupervised?.macro_f1, 3)}</strong></div>
                      <div><span className="k">Anomaly F1</span><strong>{fmtNumber(crossSupervised?.anomaly_f1, 3)}</strong></div>
                      <div><span className="k">Anomaly ROC-AUC</span><strong>{fmtNumber(crossSupervised?.roc_auc, 4)}</strong></div>
                    </div>
                    <p className="micro-note">Cross-simulator check only — not PX4/Gazebo and not real-flight validation. Domain shift (e.g. wind_gust) is reported in the committed validation artifact.</p>
                  </div>
                ) : null}
              </>
            )}
          </section>

          <section data-testid="model-detail">
            <div className="mini-heading"><span>MODEL BUNDLE INSIGHTS</span><span className="muted">{modelId ?? "no model"}</span></div>
            {!modelDetail ? (
              <div className="empty-inline">No companion model-info.json loaded for this bundle. Per-window baseline deviations are still used if normal_feature_stats exist in the bundle.</div>
            ) : (
              <>
                <div className="insight-section">
                  <h3>{modelDetail.name}</h3>
                  <div className="kv-grid">
                    <div><span className="k">Format</span><strong>{modelDetail.format}</strong></div>
                    <div><span className="k">Window</span><strong>{modelDetail.window_ticks} ticks / stride {modelDetail.window_stride}</strong></div>
                    <div><span className="k">Branches</span><strong>{Object.entries(modelDetail.branches).filter(([, on]) => on).map(([name]) => name).join(", ")}</strong></div>
                    <div><span className="k">Normal baseline stats</span><strong>{modelDetail.normal_feature_stats_available ? "available (normal training only)" : "unavailable"}</strong></div>
                    <div><span className="k">Training seed</span><strong>{String(modelDetail.training_summary?.seed ?? "—")}</strong></div>
                    <div><span className="k">Training macro-F1</span><strong>{fmtNumber(modelDetail.training_summary?.macro_f1 ?? null, 3)}</strong></div>
                  </div>
                </div>
                <div className="insight-section">
                  <h3>Global permutation feature importance</h3>
                  {modelDetail.feature_importance.slice(0, 12).map((item) => (
                    <div className="importance-row" key={item.feature}>
                      <span className="importance-name">{item.feature}</span>
                      <div className="importance-track">
                        <div className="importance-fill" style={{ width: `${Math.max(2, Math.min(100, (item.mean / Math.max(0.0001, modelDetail.feature_importance[0]?.mean ?? 1)) * 100))}%` }} />
                      </div>
                      <span className="importance-val">{fmtNumber(item.mean, 3)}</span>
                    </div>
                  ))}
                </div>
                <div className="insight-section">
                  <h3>Provenance &amp; preprocessing</h3>
                  <div className="kv-list">
                    <div><span className="k">Pipeline</span><strong>{modelDetail.provenance.training_pipeline ?? "—"}</strong></div>
                    <div><span className="k">Trained by</span><strong>{modelDetail.provenance.trained_by ?? "—"}</strong></div>
                    <div><span className="k">Unsupervised scaler</span><strong>{modelDetail.provenance.preprocessing?.unsupervised_scaler ?? "—"}</strong></div>
                    <div><span className="k">LSTM normalisation</span><strong>{modelDetail.provenance.preprocessing?.lstm_sequence_normalisation ?? "—"}</strong></div>
                    <div><span className="k">Artifact SHA-256</span><strong className="mono break">{modelDetail.provenance.sha256 ?? "—"}</strong></div>
                  </div>
                  {(modelDetail.provenance.limitations ?? []).length ? (
                    <ul className="limitations-list">
                      {(modelDetail.provenance.limitations ?? []).map((item) => <li key={item}>{item}</li>)}
                    </ul>
                  ) : null}
                </div>
              </>
            )}
          </section>
        </div>
      </div>
    </div>
  );
}
