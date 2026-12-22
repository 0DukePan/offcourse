import { useCallback, useEffect, useMemo, useState } from "react";
import Header from "./components/Header";
import MissionPanel from "./components/MissionPanel";
import TelemetryPanel from "./components/TelemetryPanel";
import ModelComparison from "./components/ModelComparison";
import AnomalyInspector from "./components/AnomalyInspector";
import Timeline from "./components/Timeline";
import TelemetryCharts from "./components/TelemetryCharts";
import PlaybackBar from "./components/PlaybackBar";
import InsightsModal from "./components/InsightsModal";
import SummaryExport from "./components/SummaryExport";
import Viewport from "./scene/Viewport";
import { useMissionSession } from "./state/useMissionSession";
import type { CameraMode, ControlAction, QualityPreference, SessionCreatePayload } from "./types";
import { spanKey } from "./utils/format";

type ModalKind = "insights" | "summary" | null;

export default function App() {
  const [selectedModelId, setSelectedModelId] = useState<string | null>(null);
  const {
    state,
    meta,
    models,
    modelErrors,
    modelDetail,
    validation,
    recordings,
    bootstrapError,
    actionError,
    pendingAction,
    startSession,
    control,
    selectSpan,
    uploadRecording,
    refreshRecordings,
    clearError,
  } = useMissionSession(selectedModelId);

  const [cameraMode, setCameraMode] = useState<CameraMode>("orbit");
  const [qualityPreference, setQualityPreference] = useState<QualityPreference>("auto");
  const [fullscreen, setFullscreen] = useState(false);
  const [modal, setModal] = useState<ModalKind>(null);
  const [seeking, setSeeking] = useState(false);

  useEffect(() => {
    if (selectedModelId || !models.length) return;
    const preferred = models.find((model) => model.id === "default") ?? models[0];
    setSelectedModelId(preferred.id);
  }, [models, selectedModelId]);

  const selectedSpan = useMemo(
    () => state.spans.find((span) => spanKey(span) === state.selectedSpanKey) ?? null,
    [state.spans, state.selectedSpanKey],
  );

  const handleStart = useCallback(
    async (payload: SessionCreatePayload) => {
      setModal(null);
      await startSession({ ...payload, model_id: payload.model_id ?? selectedModelId });
    },
    [selectedModelId, startSession],
  );

  const handleControl = useCallback(
    async (
      action: ControlAction,
      extra?: { tick?: number; t_s?: number; speed?: number },
    ) => {
      if (action === "seek") setSeeking(true);
      try {
        return await control(action, extra);
      } finally {
        if (action === "seek") setSeeking(false);
      }
    },
    [control],
  );

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      const tag = target?.tagName?.toLowerCase() ?? "";
      const typing = ["input", "textarea", "select", "button"].includes(tag) || target?.isContentEditable;
      if (event.key === "Escape") {
        if (modal) setModal(null);
        else if (fullscreen) setFullscreen(false);
        return;
      }
      if (typing || modal) return;
      if (event.code === "Space") {
        event.preventDefault();
        if (!state.sessionId) return;
        if (state.status === "running") void handleControl("pause");
        else if (state.status === "paused") void handleControl("resume");
        return;
      }
      if (event.key.toLowerCase() === "r" && state.sessionId) {
        void handleControl("restart");
        return;
      }
      if (event.key.toLowerCase() === "f") {
        setFullscreen((value) => !value);
        return;
      }
      if (["1", "2", "3", "4"].includes(event.key)) {
        const modes: CameraMode[] = ["orbit", "top", "follow", "fpv"];
        setCameraMode(modes[Number(event.key) - 1]);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [fullscreen, handleControl, modal, state.paused, state.sessionId, state.status]);

  const errorText = actionError ?? bootstrapError;

  return (
    <div className={`app ${fullscreen ? "fullscreen-3d" : ""} ${modal ? "modal-open" : ""}`}>
      <Header
        meta={meta}
        state={state}
        onOpenInsights={() => setModal("insights")}
        onOpenSummary={() => setModal("summary")}
      />
      <div className="app-body">
        <MissionPanel
          meta={meta}
          models={models}
          modelErrors={modelErrors}
          modelDetail={modelDetail}
          selectedModelId={selectedModelId}
          onModelChange={setSelectedModelId}
          validation={validation}
          recordings={recordings}
          pendingAction={pendingAction}
          onStart={handleStart}
          onUploadRecording={uploadRecording}
          onRefreshRecordings={refreshRecordings}
        />

        <Viewport
          state={state}
          cameraMode={cameraMode}
          onCameraModeChange={setCameraMode}
          qualityPreference={qualityPreference}
          onQualityPreferenceChange={setQualityPreference}
          fullscreen={fullscreen}
          onToggleFullscreen={() => setFullscreen((value) => !value)}
          onSelectSpan={selectSpan}
        />

        <aside className="right-panel" aria-label="Telemetry and anomaly insight">
          <TelemetryPanel state={state} />
          <ModelComparison state={state} />
          <AnomalyInspector state={state} selectedSpan={selectedSpan} onSelectSpan={selectSpan} />
        </aside>

        <section className="bottom-dock">
          <PlaybackBar state={state} onControl={handleControl} pending={seeking ? "seeking" : pendingAction} />
          <div className="dock-content">
            <Timeline
              state={state}
              onSelectSpan={selectSpan}
              onSeek={(target) => void handleControl("seek", target)}
              seeking={seeking}
            />
            <TelemetryCharts history={state.telemetryHistory} durationS={state.durationS} />
          </div>
        </section>
      </div>

      {errorText ? (
        <div className="error-banner" role="alert" data-testid="error-banner">
          <span>{errorText}</span>
          <button type="button" className="btn compact ghost" onClick={clearError}>
            DISMISS
          </button>
        </div>
      ) : null}

      {modal === "insights" ? (
        <InsightsModal
          validation={validation}
          modelDetail={modelDetail}
          modelId={selectedModelId}
          onClose={() => setModal(null)}
        />
      ) : null}
      {modal === "summary" ? (
        <SummaryExport state={state} onClose={() => setModal(null)} />
      ) : null}
    </div>
  );
}
