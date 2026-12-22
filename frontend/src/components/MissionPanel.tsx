import { useEffect, useMemo, useState } from "react";
import type {
  MetaPayload,
  ModelDetail,
  ModelInfo,
  RecordingEntry,
  SessionCreatePayload,
  ValidationResponse,
} from "../types";
import { fmtNumber, labelOf } from "../utils/format";

interface MissionPanelProps {
  meta: MetaPayload | null;
  models: ModelInfo[];
  modelErrors: Record<string, string>;
  modelDetail: ModelDetail | null;
  selectedModelId: string | null;
  onModelChange: (id: string) => void;
  validation: ValidationResponse | null;
  recordings: RecordingEntry[];
  pendingAction: string | null;
  onStart: (payload: SessionCreatePayload) => Promise<unknown>;
  onUploadRecording: (file: File) => Promise<RecordingEntry | null>;
  onRefreshRecordings: () => Promise<void>;
}

type SourceChoice = "simulation" | "independent" | "recording";

export default function MissionPanel({
  meta,
  models,
  modelErrors,
  modelDetail,
  selectedModelId,
  onModelChange,
  validation,
  recordings,
  pendingAction,
  onStart,
  onUploadRecording,
  onRefreshRecordings,
}: MissionPanelProps) {
  const [source, setSource] = useState<SourceChoice>("simulation");
  const [missionKind, setMissionKind] = useState("orbit");
  const [anomalyKind, setAnomalyKind] = useState("gps_spoofing");
  const [seed, setSeed] = useState<number>(20261220);
  const [shape, setShape] = useState("spiral");
  const [recordingId, setRecordingId] = useState<string>("");
  const [threshold, setThreshold] = useState(0.5);
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [uploadMessage, setUploadMessage] = useState<string | null>(null);
  const [formError, setFormError] = useState<string | null>(null);

  useEffect(() => {
    if (!meta) return;
    if (meta.mission_kinds.length && !meta.mission_kinds.includes(missionKind)) {
      setMissionKind(meta.mission_kinds[0]);
    }
    if (meta.alt_shapes.length && !meta.alt_shapes.includes(shape)) {
      setShape(meta.alt_shapes[0]);
    }
    setSeed(meta.default_seed);
    // Run only on initial meta arrival.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [meta?.version]);

  useEffect(() => {
    if (!recordingId && recordings.length) {
      const preferred = recordings.find((entry) => entry.truth_injected) ?? recordings[0];
      setRecordingId(preferred.id);
    }
  }, [recordings, recordingId]);

  const selectedRecording = useMemo(
    () => recordings.find((entry) => entry.id === recordingId) ?? null,
    [recordings, recordingId],
  );
  const selectedModel = models.find((model) => model.id === selectedModelId) ?? null;
  const anomalyOptions = useMemo(
    () => ["gps_spoofing", "gps_jamming", "wind_gust", "motor_fault", "compass_fault", "waypoint_skip", "none", "random"],
    [],
  );

  const validationSummary = validation?.validation;
  const multiseed = validationSummary?.multiseed?.summary;
  const holdoutSummary = (validationSummary?.family_holdout?.summary as { supervised?: Record<string, { mean: number; std: number }> } | undefined)?.supervised;
  const crossMetrics = (validationSummary?.cross_source?.alternate?.metrics as { supervised?: { macro_f1?: number; anomaly_f1?: number; roc_auc?: number } } | undefined)?.supervised;

  const start = async () => {
    setFormError(null);
    if (!selectedModelId) {
      setFormError("No model bundle selected.");
      return;
    }
    if (!Number.isFinite(seed) || seed <= 0) {
      setFormError("Seed must be a positive integer.");
      return;
    }
    if (!Number.isFinite(threshold) || threshold < 0 || threshold > 1) {
      setFormError("Threshold must lie in [0, 1].");
      return;
    }
    let payload: SessionCreatePayload;
    if (source === "simulation") {
      payload = {
        source: "simulation",
        mission_kind: missionKind,
        anomaly_kind: anomalyKind,
        seed: Math.floor(seed),
        model_id: selectedModelId,
        speed: 1,
        threshold,
        autoplay: true,
      };
    } else if (source === "independent") {
      payload = {
        source: "independent",
        shape,
        anomaly_kind: anomalyKind,
        seed: Math.floor(seed),
        model_id: selectedModelId,
        speed: 1,
        threshold,
        autoplay: true,
      };
    } else {
      if (!recordingId) {
        setFormError("Select a recording or upload a CSV first.");
        return;
      }
      payload = {
        source: "recording",
        recording_id: recordingId,
        model_id: selectedModelId,
        speed: 1,
        threshold,
        autoplay: true,
      };
    }
    await onStart(payload);
  };

  const handleUpload = async () => {
    setFormError(null);
    setUploadMessage(null);
    if (!uploadFile) {
      setFormError("Choose a telemetry CSV file first.");
      return;
    }
    const recording = await onUploadRecording(uploadFile);
    setUploadFile(null);
    if (recording) {
      setRecordingId(recording.id);
      setSource("recording");
      setUploadMessage(`Uploaded ${recording.name} · ${recording.ticks} ticks. No ground truth unless a trusted sidecar label exists.`);
    }
  };

  return (
    <aside className="left-sidebar" data-testid="mission-panel">
      <section className="panel-card">
        <div className="panel-heading">
          <div>
            <div className="eyebrow">MISSION SETUP</div>
            <div className="panel-subtitle">Configure playback source and model</div>
          </div>
        </div>

        <div className="field-block">
          <span className="field-label">TELEMETRY SOURCE</span>
          <div className="source-tabs" role="group" aria-label="Telemetry source">
            <button type="button" data-testid="source-simulation" className={`source-tab ${source === "simulation" ? "active" : ""}`} onClick={() => setSource("simulation")}>
              Simulation
            </button>
            <button type="button" data-testid="source-independent" className={`source-tab ${source === "independent" ? "active" : ""}`} onClick={() => setSource("independent")}>
              Independent
            </button>
            <button type="button" data-testid="source-recording" className={`source-tab ${source === "recording" ? "active" : ""}`} onClick={() => setSource("recording")}>
              Recording
            </button>
            <button
              type="button"
              data-testid="live-telemetry-disabled"
              className="source-tab disabled"
              disabled
              title={meta?.live_telemetry_note ?? "No genuinely live external telemetry adapter is connected."}
            >
              Live telemetry · adapter not connected
            </button>
          </div>
          <div className="source-note">
            {source === "simulation" && "Primary simulator rows are generated at session start, then streamed as PRECOMPUTED SIMULATION PLAYBACK. Inference is causal/online per window; not a live sensor feed."}
            {source === "independent" && "Independent cross-source simulator alt_pure_pursuit_v1 (unseen shapes, separate dynamics/anomalies). Precomputed playback, not PX4/Gazebo and not live telemetry."}
            {source === "recording" && "CSV/dataset telemetry replay. Physical truth trajectory is unavailable; dataset manifest truth is simulated ground truth, uploads have no truth unless a trusted sidecar supplies it."}
          </div>
        </div>

        {source === "simulation" ? (
          <>
            <label className="form-field">
              <span>MISSION KIND</span>
              <select data-testid="mission-kind-select" value={missionKind} onChange={(event) => setMissionKind(event.target.value)}>
                {(meta?.mission_kinds ?? ["orbit"]).map((kind) => (
                  <option key={kind} value={kind}>{kind}</option>
                ))}
              </select>
            </label>
            <label className="form-field">
              <span>ANOMALY INJECTION (SIMULATED TRUTH)</span>
              <select data-testid="anomaly-kind-select" value={anomalyKind} onChange={(event) => setAnomalyKind(event.target.value)}>
                {anomalyOptions.map((kind) => (
                  <option key={kind} value={kind}>{kind === "none" ? "none (nominal)" : kind === "random" ? "random (seed-derived)" : labelOf(kind)}</option>
                ))}
              </select>
            </label>
            <label className="form-field">
              <span>MISSION SEED</span>
              <input data-testid="seed-input" type="number" min={1} step={1} value={seed} onChange={(event) => setSeed(Number(event.target.value))} />
            </label>
          </>
        ) : null}

        {source === "independent" ? (
          <>
            <label className="form-field">
              <span>UNSEEN SHAPE ({meta?.alt_source ?? "alt_pure_pursuit_v1"})</span>
              <select data-testid="shape-select" value={shape} onChange={(event) => setShape(event.target.value)}>
                {(meta?.alt_shapes ?? ["figure8", "spiral", "cascade"]).map((option) => (
                  <option key={option} value={option}>{option}</option>
                ))}
              </select>
            </label>
            <label className="form-field">
              <span>ANOMALY INJECTION (SIMULATED TRUTH)</span>
              <select data-testid="anomaly-kind-select" value={anomalyKind} onChange={(event) => setAnomalyKind(event.target.value)}>
                {anomalyOptions.map((kind) => (
                  <option key={kind} value={kind}>{kind === "none" ? "none (nominal)" : kind === "random" ? "random (seed-derived)" : labelOf(kind)}</option>
                ))}
              </select>
            </label>
            <label className="form-field">
              <span>MISSION SEED</span>
              <input data-testid="seed-input" type="number" min={1} step={1} value={seed} onChange={(event) => setSeed(Number(event.target.value))} />
            </label>
          </>
        ) : null}

        {source === "recording" ? (
          <>
            <label className="form-field">
              <span>AVAILABLE RECORDINGS</span>
              <select
                data-testid="recording-select"
                value={recordingId}
                onChange={(event) => setRecordingId(event.target.value)}
              >
                {!recordings.length ? <option value="">No recordings discovered</option> : null}
                {recordings.map((entry) => (
                  <option key={entry.id} value={entry.id}>
                    {entry.name} · {entry.ticks} ticks · {entry.source} · {entry.truth_injected ? `truth: ${labelOf(entry.truth?.kind)}` : entry.truth_known ? "truth: nominal" : "truth: unavailable"}
                  </option>
                ))}
              </select>
            </label>
            <div className="inline-actions">
              <button type="button" className="btn compact" onClick={() => void onRefreshRecordings()}>
                REFRESH
              </button>
            </div>
            {selectedRecording ? (
              <div className="recording-meta">
                <div><span className="k">Kind</span><strong>{selectedRecording.mission_kind ?? "recording"}</strong></div>
                <div><span className="k">Duration</span><strong>{fmtNumber(selectedRecording.duration_s, 1)} s · {selectedRecording.ticks} ticks</strong></div>
                <div><span className="k">Truth</span><strong>{selectedRecording.truth_injected ? `${labelOf(selectedRecording.truth?.kind)} (${selectedRecording.truth_origin})` : selectedRecording.truth_known ? "nominal (manifest)" : "unavailable — event truth metrics not computed"}</strong></div>
                <div><span className="k">Physical truth path</span><strong>unavailable in recording replay</strong></div>
              </div>
            ) : null}
            <div className="upload-block">
              <label className="form-field">
                <span>UPLOAD TELEMETRY CSV (28-column schema)</span>
                <input
                  data-testid="upload-recording-input"
                  type="file"
                  accept=".csv,text/csv"
                  onChange={(event) => setUploadFile(event.target.files?.[0] ?? null)}
                />
              </label>
              <button
                type="button"
                className="btn compact"
                data-testid="upload-recording-button"
                disabled={!uploadFile || pendingAction === "upload"}
                onClick={() => void handleUpload()}
              >
                {pendingAction === "upload" ? "UPLOADING…" : "UPLOAD CSV"}
              </button>
              {uploadMessage ? <div className="success-note">{uploadMessage}</div> : null}
            </div>
          </>
        ) : null}

        <div className="form-row">
          <label className="form-field grow">
            <span>MODEL BUNDLE</span>
            <select
              data-testid="model-select"
              value={selectedModelId ?? ""}
              onChange={(event) => onModelChange(event.target.value)}
            >
              {!models.length ? <option value="">No model bundles found</option> : null}
              {models.map((model) => (
                <option key={model.id} value={model.id}>
                  {model.id} · {model.name}
                </option>
              ))}
            </select>
          </label>
          <label className="form-field narrow">
            <span>THRESHOLD</span>
            <input
              data-testid="threshold-input"
              type="number"
              min={0}
              max={1}
              step={0.05}
              value={threshold}
              onChange={(event) => setThreshold(Number(event.target.value))}
            />
          </label>
        </div>
        {selectedModel ? (
          <div className="branch-chips">
            <span className="k">branches</span>
            {(["supervised", "isolation_forest", "autoencoder", "temporal"] as const).map((branch) => (
              <span key={branch} className={`branch-chip ${selectedModel.branches[branch] ? "on" : "off"}`}>
                {branch === "isolation_forest" ? "IF" : branch === "supervised" ? "HGB" : branch === "autoencoder" ? "MLP AE" : "LSTM AE"}
              </span>
            ))}
          </div>
        ) : null}
        {formError ? <div className="error-note">{formError}</div> : null}
        {Object.keys(modelErrors).length ? (
          <div className="error-note">Model load issues: {Object.entries(modelErrors).map(([id, error]) => `${id}: ${error}`).join(" · ")}</div>
        ) : null}
        <button
          type="button"
          className="btn primary wide"
          data-testid="start-mission-button"
          disabled={pendingAction === "start" || !selectedModelId}
          onClick={() => void start()}
        >
          {pendingAction === "start" ? "STARTING…" : source === "recording" ? "START REPLAY" : "START MISSION PLAYBACK"}
        </button>
      </section>

      <section className="panel-card" data-testid="validation-section">
        <div className="panel-heading">
          <div>
            <div className="eyebrow">INDEPENDENT VALIDATION ARTIFACT</div>
            <div className="panel-subtitle">{validation?.available ? validation.file : "not available"}</div>
          </div>
        </div>
        {validation?.available && validationSummary ? (
          <div className="validation-mini">
            {multiseed ? (
              <>
                <div className="validation-row"><span>Multi-seed supervised macro-F1</span><strong>{fmtNumber(multiseed.supervised?.macro_f1?.mean, 3)} ± {fmtNumber(multiseed.supervised?.macro_f1?.std, 3)}</strong></div>
                <div className="validation-row"><span>Multi-seed anomaly F1</span><strong>{fmtNumber(multiseed.supervised?.anomaly_f1?.mean, 3)} ± {fmtNumber(multiseed.supervised?.anomaly_f1?.std, 3)}</strong></div>
                <div className="validation-row"><span>Multi-seed ROC-AUC</span><strong>{fmtNumber(multiseed.supervised?.roc_auc?.mean, 4)} ± {fmtNumber(multiseed.supervised?.roc_auc?.std, 4)}</strong></div>
                <div className="validation-row"><span>Seeds</span><strong>{validationSummary?.multiseed?.seeds?.length ?? "—"} independent runs</strong></div>
              </>
            ) : null}
            {holdoutSummary ? (
              <div className="validation-row"><span>Unseen mission family macro-F1</span><strong>{fmtNumber(holdoutSummary.macro_f1?.mean, 3)} ± {fmtNumber(holdoutSummary.macro_f1?.std, 3)}</strong></div>
            ) : null}
            {validationSummary.cross_source ? (
              <div className="validation-row"><span>Cross-source {validationSummary.cross_source.test_source}</span><strong>macro-F1 {fmtNumber(crossMetrics?.macro_f1, 3)} · AUC {fmtNumber(crossMetrics?.roc_auc, 3)}</strong></div>
            ) : null}
            <div className="micro-note">Committed evaluation artifact from held-out/synthetic data; not live-session accuracy and not real-flight validation.</div>
          </div>
        ) : (
          <div className="empty-inline">{validation?.reason ?? "Validation artifact not loaded."}</div>
        )}
      </section>

      <section className="panel-card" data-testid="model-insights-section">
        <div className="panel-heading">
          <div>
            <div className="eyebrow">MODEL INSIGHTS</div>
            <div className="panel-subtitle">{selectedModel ? selectedModel.id : "no model selected"}</div>
          </div>
        </div>
        {modelDetail ? (
          <div className="insights-mini">
            <div className="mini-heading"><span>TOP PERMUTATION IMPORTANCE</span><span className="muted">macro-F1 drop</span></div>
            {modelDetail.feature_importance.slice(0, 5).map((item) => (
              <div className="importance-row" key={item.feature}>
                <span className="importance-name">{item.feature}</span>
                <div className="importance-track">
                  <div className="importance-fill" style={{ width: `${Math.max(2, Math.min(100, (item.mean / Math.max(0.0001, modelDetail.feature_importance[0]?.mean ?? 1)) * 100))}%` }} />
                </div>
                <span className="importance-val">{fmtNumber(item.mean, 3)}</span>
              </div>
            ))}
            <div className="insights-meta">
              <div><span className="k">Preprocessing</span><strong>{modelDetail.provenance.preprocessing?.unsupervised_scaler ?? "normal-only scaler"}</strong></div>
              <div><span className="k">Pipeline</span><strong>{modelDetail.provenance.training_pipeline ?? "offcourse core training"}</strong></div>
              <div><span className="k">Artifact SHA-256</span><strong title={modelDetail.provenance.sha256 ?? ""}>{(modelDetail.provenance.sha256 ?? "—").slice(0, 16)}…</strong></div>
            </div>
            <div className="micro-note">Global importance from companion model info artifact; per-window deviations are shown in the anomaly inspector.</div>
          </div>
        ) : (
          <div className="empty-inline">No companion model-info.json loaded for this bundle; per-window baseline deviations may still be available.</div>
        )}
      </section>
    </aside>
  );
}
