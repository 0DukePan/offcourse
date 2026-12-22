import type { MissionState } from "../state/missionReducer";
import type { UnsupervisedDetectorPayload } from "../types";
import { fmtNumber, fmtPercent, labelOf } from "../utils/format";

export default function ModelComparison({ state }: { state: MissionState }) {
  const prediction = state.predictions.length ? state.predictions[state.predictions.length - 1] : null;
  const detectors = prediction?.detectors ?? null;
  const branches = Object.keys(detectors ?? {}).filter((name) => detectors?.[name]) as string[];
  const flagged = detectors
    ? Object.values(detectors).filter((payload) => payload && payload.detected).length
    : 0;
  const totalBranches = branches.length;
  const topClasses = detectors?.supervised
    ? Object.entries(detectors.supervised.probabilities)
        .sort((a, b) => b[1] - a[1])
        .slice(0, 3)
    : [];

  return (
    <section className="panel-card comparison-panel" data-testid="model-comparison">
      <div className="panel-heading">
        <div>
          <div className="eyebrow">MODEL COMPARISON · CAUSAL WINDOW</div>
          <div className="panel-subtitle">
            {prediction
              ? `window ${prediction.window_start_s.toFixed(1)}–${prediction.window_end_s.toFixed(1)} s · tick ${prediction.tick}`
              : `awaiting first complete ${state.model?.window_ticks ?? 24}-tick window`}
          </div>
        </div>
        {prediction ? (
          <span className={`badge ${flagged > 0 ? "red" : "neutral"}`} data-testid="model-agreement">
            {flagged}/{totalBranches} flags
          </span>
        ) : null}
      </div>

      {!prediction || !detectors ? (
        <div className="empty-inline">No scored window yet. Detection is causal and starts after a full window arrives.</div>
      ) : (
        <>
          <div className="model-table" role="table" aria-label="Per-model window comparison">
            {branches.map((branch) => {
              const payload = detectors[branch];
              if (!payload) return null;
              const isSupervised = branch === "supervised";
              if (isSupervised) {
                const sup = payload as NonNullable<typeof detectors.supervised>;
                return (
                  <div className="model-row" role="row" key={branch} data-testid={`model-row-${branch}`}>
                    <div className="model-id">
                      <strong>{labelOf(branch)}</strong>
                      <span className="model-kind">categorical classifier</span>
                    </div>
                    <div className="model-metrics">
                      <div><span>label</span><strong>{labelOf(sup.label)}</strong></div>
                      <div><span title="1 - P(normal) from supervised classifier; uncalibrated">anomaly score*</span><strong>{fmtNumber(sup.anomaly_score, 3)}</strong></div>
                      <div><span title="Maximum class probability; uncalibrated confidence, not probability of correctness">confidence*</span><strong>{fmtNumber(sup.confidence, 3)}</strong></div>
                      <div><span>threshold</span><strong>{fmtNumber(sup.threshold, 2)}</strong></div>
                    </div>
                    <span className={`verdict ${sup.detected ? "flag" : "clear"}`} data-testid={`model-verdict-${branch}`}>
                      {sup.detected ? `DETECTED · ${labelOf(sup.label)}` : "no detection"}
                    </span>
                  </div>
                );
              }
              const unsup = payload as UnsupervisedDetectorPayload;
              return (
                <div className="model-row" role="row" key={branch} data-testid={`model-row-${branch}`}>
                  <div className="model-id">
                    <strong>{labelOf(branch)}</strong>
                    <span className="model-kind">normal-only reconstruction / path score</span>
                  </div>
                  <div className="model-metrics">
                    <div><span title="Raw anomaly score, not a probability">raw score*</span><strong>{fmtNumber(unsup.anomaly_score, 4)}</strong></div>
                    <div><span>threshold</span><strong>{fmtNumber(unsup.threshold, 4)}</strong></div>
                    <div><span title="anomaly_score / threshold; not a probability">score / threshold</span><strong>{fmtNumber(unsup.score_threshold_ratio, 2)}×</strong></div>
                  </div>
                  <span className={`verdict ${unsup.detected ? "flag" : "clear"}`} data-testid={`model-verdict-${branch}`}>
                    {unsup.detected ? "FLAGGED" : "clear"}
                  </span>
                </div>
              );
            })}
          </div>
          <div className="top-classes">
            <span className="k">Supervised class probabilities (uncalibrated)</span>
            {topClasses.map(([label, prob]) => (
              <span key={label} className="class-chip">
                {labelOf(label)} <strong>{fmtPercent(prob, 1)}</strong>
              </span>
            ))}
          </div>
          <div className="micro-note">
            * confidence = max class probability (uncalibrated, not probability of correctness); anomaly score = 1 − P(normal) (uncalibrated);
            unsupervised scores are raw path/reconstruction scores, not probabilities. Operational severity shown in the inspector is a heuristic.
          </div>
        </>
      )}
    </section>
  );
}
