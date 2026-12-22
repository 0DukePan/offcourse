import { Suspense, useCallback, useMemo, useRef, useState } from "react";
import type { RefObject } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import * as THREE from "three";
import type {
  AnomalySpan,
  CameraMode,
  PredictionEvent,
  QualityPreference,
  QualityTier,
} from "../types";
import type { MissionState } from "../state/missionReducer";
import { findSpanPrediction } from "../utils/analysis";
import { fmtNumber, sourceModeLabel, spanKey } from "../utils/format";
import Environment from "./Environment";
import Quadcopter from "./Quadcopter";
import Trajectories from "./Trajectories";
import Waypoints from "./Waypoints";
import CameraRig from "./CameraRig";
import { AnomalyCues, AnomalyMarkers, TruthMarker } from "./AnomalyVisuals";
import { LabelPortalContext } from "./labelPortal";
import type { PlanPoint, SceneBounds, SceneVec3 } from "./geometry";
import {
  computeSceneBounds,
  nearestOnPlan,
  planToPoints,
  toScene,
  type TelemetryVec3,
} from "./geometry";
import {
  dprRangeFor,
  pipVisibleFor,
  qualityTierLabel,
  resolveQualityTier,
  shadowsEnabledFor,
} from "../utils/quality";

interface ViewportProps {
  state: MissionState;
  cameraMode: CameraMode;
  onCameraModeChange: (mode: CameraMode) => void;
  qualityPreference: QualityPreference;
  onQualityPreferenceChange: (preference: QualityPreference) => void;
  fullscreen: boolean;
  onToggleFullscreen: () => void;
  onSelectSpan: (key: string | null) => void;
}

function FrameMonitor({ onFps }: { onFps: (fps: number) => void }) {
  const frames = useRef(0);
  const last = useRef(typeof performance !== "undefined" ? performance.now() : 0);
  useFrame(() => {
    frames.current += 1;
    const now = performance.now();
    const elapsed = now - last.current;
    if (elapsed >= 1000) {
      const fps = (frames.current * 1000) / elapsed;
      frames.current = 0;
      last.current = now;
      onFps(Math.max(1, Math.min(240, Math.round(fps))));
    }
  });
  return null;
}

interface SceneContentProps {
  state: MissionState;
  plan: PlanPoint[];
  bounds: SceneBounds;
  seedInput: string;
  tier: QualityTier;
  cameraMode: CameraMode;
  poseScene: SceneVec3 | null;
  poseTelemetry: TelemetryVec3 | null;
  measuredScene: SceneVec3 | null;
  measuredTelemetry: TelemetryVec3 | null;
  headingDeg: number;
  rollDeg: number;
  pitchDeg: number;
  motors: [number, number, number, number];
  paused: boolean;
  alert: boolean;
  selectedSpan: AnomalySpan | null;
  cueSpan: AnomalySpan | null;
  cuePrediction: PredictionEvent | null;
  onSelectSpan: (key: string) => void;
  onReady?: (info: { rotorNodes: number; meshes: number }) => void;
  simplified?: boolean;
  hideDrone?: boolean;
  sessionKey: string;
}

function SceneContent({
  state,
  plan,
  bounds,
  seedInput,
  tier,
  cameraMode,
  poseScene,
  poseTelemetry,
  measuredScene,
  measuredTelemetry,
  headingDeg,
  rollDeg,
  pitchDeg,
  motors,
  paused,
  alert,
  selectedSpan,
  cueSpan,
  cuePrediction,
  onSelectSpan,
  onReady,
  simplified = false,
  hideDrone = false,
  sessionKey,
}: SceneContentProps) {
  return (
    <>
      <Environment
        plan={plan}
        seedInput={seedInput}
        quality={simplified ? "performance" : tier}
        bounds={bounds}
        droneFocus={poseScene}
        simplified={simplified}
      />
      <CameraRig
        mode={cameraMode}
        dronePosition={poseScene}
        droneHeadingDeg={headingDeg}
        bounds={bounds}
        sessionKey={sessionKey}
      />
      <Trajectories
        plan={plan}
        history={state.telemetryHistory}
        spans={state.spans}
        selectedSpanKey={state.selectedSpanKey}
        hasPhysicalTruth={state.hasPhysicalTruth}
        measuredScene={measuredScene}
        measuredTelemetry={measuredTelemetry}
        quality={simplified ? "performance" : tier}
        bounds={bounds}
      />
      {!simplified ? (
        <Waypoints plan={plan} activeIndex={poseTelemetry ? Math.round(state.currentEntry?.row.wp_index ?? 0) : 0} seed={0} showLabels />
      ) : null}
      {!simplified && cueSpan ? (
        <AnomalyCues span={cueSpan} prediction={cuePrediction} history={state.telemetryHistory} plan={plan} />
      ) : null}
      {!simplified ? (
        <>
          <AnomalyMarkers spans={state.spans} selectedKey={state.selectedSpanKey} onSelect={onSelectSpan} />
          <TruthMarker truth={state.truth} truthKnown={state.truthKnown} />
        </>
      ) : null}
      <Quadcopter
        position={poseScene}
        headingDeg={headingDeg}
        rollDeg={rollDeg}
        pitchDeg={pitchDeg}
        motors={motors}
        paused={paused}
        visible={!hideDrone}
        shadows={!simplified && tier !== "performance"}
        alert={alert}
        onReady={onReady}
      />
      {measuredScene && !simplified && state.hasPhysicalTruth ? (
        <mesh position={measuredScene}>
          <sphereGeometry args={[0.55, 12, 10]} />
          <meshStandardMaterial color="#a78bfa" emissive="#7c3aed" emissiveIntensity={0.9} roughness={0.35} />
        </mesh>
      ) : null}
    </>
  );
}

export default function Viewport({
  state,
  cameraMode,
  onCameraModeChange,
  qualityPreference,
  onQualityPreferenceChange,
  fullscreen,
  onToggleFullscreen,
  onSelectSpan,
}: ViewportProps) {
  const [fps, setFps] = useState<number | null>(null);
  const [modelReady, setModelReady] = useState(false);
  const [modelStats, setModelStats] = useState<{ rotorNodes: number; meshes: number } | null>(null);
  const [pipEnabled, setPipEnabled] = useState(false);
  const [pipMounted, setPipMounted] = useState(false);
  const [pipMode, setPipMode] = useState<CameraMode>("fpv");
  const labelPortalRef = useRef<HTMLDivElement>(null);

  const tier: QualityTier = resolveQualityTier(qualityPreference, fps);
  const pipVisible = pipVisibleFor(
    tier,
    pipEnabled,
    Boolean(state.sessionId),
    Boolean(state.currentEntry),
  );
  const pipCanvasMounted = pipMounted && Boolean(state.sessionId);

  const planPoints = useMemo(() => planToPoints(state.planWaypoints), [state.planWaypoints]);
  const bounds = useMemo(() => computeSceneBounds(planPoints, [], []), [planPoints]);
  const seedInput = useMemo(
    () =>
      [
        state.metadata?.seed ?? "seed",
        state.metadata?.mission_kind ?? state.metadata?.shape ?? state.source ?? "source",
        planPoints[0]?.x_m ?? 0,
        planPoints[0]?.y_m ?? 0,
      ].join("-"),
    [state.metadata, state.source, planPoints],
  );

  const currentEntry = state.currentEntry;
  const row = currentEntry?.row ?? null;
  const physical = state.hasPhysicalTruth && currentEntry?.sim_truth_position ? currentEntry.sim_truth_position : null;
  const measuredTelemetry: TelemetryVec3 | null = row ? [row.x_m, row.y_m, row.alt_m] : null;
  const poseTelemetry: TelemetryVec3 | null = physical
    ? [physical.x_m, physical.y_m, physical.alt_m]
    : measuredTelemetry;
  const poseScene = poseTelemetry ? toScene(poseTelemetry[0], poseTelemetry[1], poseTelemetry[2]) : null;
  const measuredScene = measuredTelemetry ? toScene(measuredTelemetry[0], measuredTelemetry[1], measuredTelemetry[2]) : null;
  const headingDeg = row?.heading_deg ?? 0;
  const rollDeg = row?.roll_deg ?? 0;
  const pitchDeg = row?.pitch_deg ?? 0;
  const motors: [number, number, number, number] = row
    ? [row.motor_1, row.motor_2, row.motor_3, row.motor_4]
    : [0, 0, 0, 0];
  const latestPrediction = state.predictions.length ? state.predictions[state.predictions.length - 1] : null;
  const alert = Boolean(latestPrediction?.detected || state.spans.some((span) => span.ongoing));
  const selectedSpan = useMemo(
    () => state.spans.find((span) => spanKey(span) === state.selectedSpanKey) ?? null,
    [state.spans, state.selectedSpanKey],
  );
  const cueSpan = useMemo(() => {
    if (selectedSpan) return selectedSpan;
    const ongoing = [...state.spans].reverse().find((span) => span.ongoing);
    if (ongoing) return ongoing;
    return state.spans.length ? state.spans[state.spans.length - 1] : null;
  }, [selectedSpan, state.spans]);
  const cuePrediction = useMemo(
    () => findSpanPrediction(state.predictions, cueSpan),
    [state.predictions, cueSpan],
  );

  const planDeviation = useMemo(() => {
    if (!poseTelemetry || !planPoints.length) return null;
    return nearestOnPlan(planPoints, poseTelemetry[0], poseTelemetry[1], poseTelemetry[2]);
  }, [poseTelemetry, planPoints]);

  const handleSelectSpan = useCallback(
    (key: string) => {
      onSelectSpan(key);
    },
    [onSelectSpan],
  );

  const handleModelReady = useCallback((info: { rotorNodes: number; meshes: number }) => {
    setModelReady(true);
    setModelStats(info);
  }, []);

  const canvasCamera = useMemo(
    () => ({
      fov: 48,
      near: 0.3,
      far: Math.max(bounds.span * 8.5, 2400),
      position: [
        bounds.center[0] + bounds.span,
        bounds.center[1] + bounds.span * 0.55 + 20,
        bounds.center[2] + bounds.span,
      ] as SceneVec3,
    }),
    [bounds],
  );

  const qualityLabel = qualityTierLabel(qualityPreference, tier);
  const hasTelemetry = Boolean(currentEntry);
  const sourceLabel = sourceModeLabel(state.sourceMode);

  return (
    <section className={`viewport-shell ${fullscreen ? "is-fullscreen" : ""}`} data-testid="viewport-shell">
      <div className="viewport-canvas-layer">
        <LabelPortalContext.Provider value={labelPortalRef as unknown as RefObject<HTMLElement>}>
          <Canvas
            shadows={shadowsEnabledFor(tier, false)}
            dpr={dprRangeFor(tier)}
            gl={{
              antialias: tier !== "performance",
              powerPreference: "high-performance",
              toneMapping: THREE.ACESFilmicToneMapping,
              toneMappingExposure: 1.06,
            }}
            camera={canvasCamera}
          >
            <Suspense fallback={null}>
              <FrameMonitor onFps={setFps} />
              <SceneContent
                state={state}
                plan={planPoints}
                bounds={bounds}
                seedInput={seedInput}
                tier={tier}
                cameraMode={cameraMode}
                poseScene={poseScene}
                poseTelemetry={poseTelemetry}
                measuredScene={measuredScene}
                measuredTelemetry={measuredTelemetry}
                headingDeg={headingDeg}
                rollDeg={rollDeg}
                pitchDeg={pitchDeg}
                motors={motors}
                paused={state.paused}
                alert={alert}
                selectedSpan={selectedSpan}
                cueSpan={cueSpan}
                cuePrediction={cuePrediction}
                onSelectSpan={handleSelectSpan}
                onReady={handleModelReady}
                hideDrone={cameraMode === "fpv"}
                sessionKey={state.sessionId ?? "no-session"}
              />
            </Suspense>
          </Canvas>
        </LabelPortalContext.Provider>
        <div ref={labelPortalRef} className="scene-label-layer" data-testid="scene-label-layer" />
      </div>

      <div className="viewport-hud top-left">
        <div className="viewport-mission-title">{state.title || "No active mission"}</div>
        <div className="source-mode-row">
          <span
            className={`mode-badge mode-${state.sourceMode ?? "none"}`}
            data-testid="source-mode-badge"
            title={state.sourceModeNote ?? "No telemetry source connected"}
          >
            {sourceLabel}
          </span>
        </div>
        {state.sessionId ? (
          <div className="hud-subline">
            {state.sourceModeNote
              ? "Telemetry precomputed/replayed; causal per-window inference only · ground truth never passed to inference"
              : "Causal per-window inference"}
          </div>
        ) : (
          <div className="hud-subline">Configure a mission in the left panel, then start playback.</div>
        )}
        {state.currentEntry ? (
          <div className="hud-telemetry-strip" data-testid="hud-readout">
            <span>ALT {fmtNumber(state.currentEntry.row.alt_m, 1)} m</span>
            <span>GS {fmtNumber(Math.hypot(state.currentEntry.row.vx_mps, state.currentEntry.row.vy_mps), 1)} m/s</span>
            <span>HDG {fmtNumber(state.currentEntry.row.heading_deg, 0)}°</span>
            <span>DEV {fmtNumber(state.navigation?.spatial_deviation_m, 1)} m</span>
            {planDeviation ? <span>ΔPLAN {fmtNumber(planDeviation.distance_m, 1)} m</span> : null}
          </div>
        ) : null}
        {state.sessionId && hasTelemetry ? (
          <div className="pose-source-note" data-testid="pose-source">
            {physical
              ? "Drone pose: simulator physical truth · violet = measured GPS"
              : "Drone pose: measured GPS telemetry (physical truth unavailable for this source)"}
          </div>
        ) : null}
      </div>

      <div className="viewport-hud top-right">
        <div className="camera-control-row" role="group" aria-label="Camera modes">
          {(["orbit", "top", "follow", "fpv"] as CameraMode[]).map((mode) => (
            <button
              key={mode}
              type="button"
              className={`hud-btn ${cameraMode === mode ? "active" : ""}`}
              data-testid={`camera-mode-${mode}`}
              onClick={() => onCameraModeChange(mode)}
              title={`${mode} camera mode`}
            >
              {mode === "orbit" ? "ORBIT" : mode === "top" ? "TOP" : mode === "follow" ? "FOLLOW" : "FPV"}
            </button>
          ))}
        </div>
        <div className="camera-control-row secondary">
          <button
            type="button"
            className={`hud-btn ${pipEnabled ? "active" : ""}`}
            data-testid="pip-toggle"
            onClick={() => {
              setPipEnabled((value) => {
                const next = !value;
                if (next) setPipMounted(true);
                return next;
              });
            }}
            title="Secondary picture-in-picture camera rendering the same actual telemetry"
          >
            PiP
          </button>
          <select
            className="hud-select"
            aria-label="Secondary camera mode"
            data-testid="pip-mode-select"
            value={pipMode}
            onChange={(event) => setPipMode(event.target.value as CameraMode)}
            disabled={!pipEnabled}
          >
            <option value="fpv">PiP FPV</option>
            <option value="follow">PiP Follow</option>
            <option value="top">PiP Top</option>
            <option value="orbit">PiP Orbit</option>
          </select>
          <button
            type="button"
            className="hud-btn"
            data-testid="fullscreen-toggle"
            onClick={onToggleFullscreen}
            title="Fullscreen 3D mode (F)"
          >
            {fullscreen ? "EXIT FULLSCREEN" : "FULLSCREEN 3D"}
          </button>
        </div>
        <div className="camera-control-row secondary">
          <label className="hud-inline-label" htmlFor="quality-select">
            QUALITY
          </label>
          <select
            id="quality-select"
            className="hud-select"
            data-testid="quality-select"
            value={qualityPreference}
            onChange={(event) => onQualityPreferenceChange(event.target.value as QualityPreference)}
          >
            <option value="auto">Auto</option>
            <option value="high">High</option>
            <option value="balanced">Balanced</option>
            <option value="performance">Performance</option>
          </select>
          <span className="fps-chip" data-testid="quality-indicator" title="FPS measured in the R3F render loop; Auto adapts DPR, shadows and terrain detail.">
            {fps ?? "—"} FPS · {qualityLabel}
          </span>
        </div>
      </div>

      <div className="viewport-hud bottom-left">
        <div className="viewport-legend" data-testid="viewport-legend">
          <span><i className="swatch cyan dashed" />planned route</span>
          {state.hasPhysicalTruth ? (
            <span><i className="swatch green" />simulator physical truth</span>
          ) : (
            <span className="muted"><i className="swatch muted dotted" />physical truth unavailable</span>
          )}
          <span><i className="swatch violet dotted" />measured GPS</span>
          <span><i className="swatch red" />ML-detected anomaly</span>
          {state.truthKnown && state.truth?.injected ? (
            <span><i className="swatch amber" />simulated ground truth</span>
          ) : null}
        </div>
        <div className="viewport-legend secondary">
          <span className={`model-ready-chip ${modelReady ? "ready" : ""}`} data-testid="scene-ready">
            {modelReady
              ? `GLB digital twin · PBR · ${modelStats?.rotorNodes ?? 4} rotor nodes · ${modelStats?.meshes ?? "—"} meshes`
              : "Loading GLB digital twin…"}
          </span>
          <span className="legend-note">Blade animation ∝ normalized motor output (0–1), not RPM</span>
        </div>
      </div>

      {pipEnabled && !pipVisible ? (
        <div className="pip-unavailable" data-testid="pip-unavailable">
          PiP is paused by Performance quality (adaptive rendering).
        </div>
      ) : null}

      {pipCanvasMounted ? (
        <div
          className="pip-container"
          data-testid="pip-viewport"
          style={{ display: pipVisible ? "block" : "none" }}
        >
          <div className="pip-title">
            <span>PIP · {pipMode.toUpperCase()}</span>
            <span className="muted">actual telemetry</span>
          </div>
          <div className="pip-canvas-wrap">
            <Canvas
              dpr={[0.5, 1]}
              shadows={false}
              frameloop={pipVisible ? "always" : "never"}
              gl={{
                antialias: false,
                powerPreference: "high-performance",
                toneMapping: THREE.ACESFilmicToneMapping,
                toneMappingExposure: 1.02,
              }}
              camera={canvasCamera}
            >
              <Suspense fallback={null}>
                <SceneContent
                  state={state}
                  plan={planPoints}
                  bounds={bounds}
                  seedInput={seedInput}
                  tier="performance"
                  cameraMode={pipMode}
                  poseScene={poseScene}
                  poseTelemetry={poseTelemetry}
                  measuredScene={measuredScene}
                  measuredTelemetry={measuredTelemetry}
                  headingDeg={headingDeg}
                  rollDeg={rollDeg}
                  pitchDeg={pitchDeg}
                  motors={motors}
                  paused={state.paused}
                  alert={alert}
                  selectedSpan={selectedSpan}
                  cueSpan={cueSpan}
                  cuePrediction={cuePrediction}
                  onSelectSpan={handleSelectSpan}
                  simplified
                  hideDrone={pipMode === "fpv"}
                  sessionKey={`pip-${state.sessionId ?? "none"}`}
                />
              </Suspense>
            </Canvas>
          </div>
        </div>
      ) : null}

      {!hasTelemetry ? (
        <div className="viewport-empty" data-testid="viewport-empty">
          <div className="viewport-empty-card">
            <div className="eyebrow">{state.sessionId ? "Awaiting telemetry" : "No active mission"}</div>
            <h2>{state.sessionId ? "Streaming first causal window…" : "Configure and start a mission"}</h2>
            <p>
              {state.sessionId
                ? "The drone, trajectories and charts appear as real telemetry ticks arrive."
                : "Choose simulation playback, independent validation source, or a recording replay in the left panel."}
            </p>
          </div>
        </div>
      ) : null}

      {state.lastError ? (
        <div className="viewport-error" role="alert">
          Session error: {state.lastError}
        </div>
      ) : null}

      <div className="viewport-help-overlay">
        <span className="muted">Shortcuts: Space pause/resume · R restart · 1-4 cameras · F fullscreen</span>
      </div>
    </section>
  );
}
