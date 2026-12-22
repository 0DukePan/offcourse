import { Html, Line } from "@react-three/drei";
import type { AnomalySpan, PredictionEvent, TelemetryEntry, Truth } from "../types";
import { entryAtTick, groundSpeed } from "../utils/analysis";
import { labelOf, spanKey, truthOriginLabel } from "../utils/format";
import type { PlanPoint, SceneVec3 } from "./geometry";
import { degToRad, headingForwardScene, toScene, wrapDeg } from "./geometry";
import { useLabelPortal } from "./labelPortal";

function setPointer(on: boolean) {
  if (typeof document !== "undefined") document.body.style.cursor = on ? "pointer" : "auto";
}

export function AnomalyMarkers({
  spans,
  selectedKey,
  onSelect,
}: {
  spans: AnomalySpan[];
  selectedKey: string | null;
  onSelect: (key: string) => void;
}) {
  const labelPortal = useLabelPortal();
  return (
    <group name="anomaly-markers">
      {spans.map((span, index) => {
        const key = spanKey(span);
        const selected = key === selectedKey;
        const position = toScene(span.anchor.x_m, span.anchor.y_m, span.anchor.alt_m);
        const score = span.max_anomaly_prob ?? 0;
        return (
          <group key={key} position={position}>
            <mesh position={[0, -position[1] / 2, 0]}>
              <cylinderGeometry args={[selected ? 0.11 : 0.07, selected ? 0.11 : 0.07, Math.max(position[1], 3), 8]} />
              <meshBasicMaterial color="#ef4444" transparent opacity={selected ? 0.48 : 0.26} depthWrite={false} />
            </mesh>
            <mesh rotation={[-Math.PI / 2, 0, 0]}>
              <ringGeometry args={[selected ? 3.0 : 2.1, selected ? 3.45 : 2.4, 32]} />
              <meshBasicMaterial color={selected ? "#ff8793" : "#ef4444"} transparent opacity={selected ? 1 : 0.8} depthWrite={false} />
            </mesh>
            <mesh
              onClick={(event) => {
                event.stopPropagation();
                onSelect(key);
              }}
              onPointerOver={(event) => {
                event.stopPropagation();
                setPointer(true);
              }}
              onPointerOut={() => setPointer(false)}
            >
              <octahedronGeometry args={[selected ? 1.95 : 1.5, 0]} />
              <meshStandardMaterial
                color="#ef4444"
                emissive="#ef4444"
                emissiveIntensity={selected ? 2.2 : 1.25}
                roughness={0.35}
                metalness={0.25}
              />
            </mesh>
            <Html position={[0, 4.2 + index * 4.4, 0]} center portal={labelPortal ?? undefined}>
              <button
                type="button"
                className={`marker-label anomaly-marker-label ${selected ? "selected" : ""}`}
                data-testid={`anomaly-marker-${index}`}
                onClick={(event) => {
                  event.stopPropagation();
                  onSelect(key);
                }}
                title="Machine-learning detection anchor (measured GPS position at first detected window)"
              >
                <span className="marker-pip red" />
                DETECTED · {labelOf(span.label)} · {Math.round(score * 100)}%
              </button>
            </Html>
          </group>
        );
      })}
    </group>
  );
}

export function TruthMarker({
  truth,
  truthKnown,
}: {
  truth: Truth | null;
  truthKnown: boolean;
}) {
  const labelPortal = useLabelPortal();
  if (!truthKnown || !truth || !truth.injected || !truth.anchor) return null;
  const anchor = truth.anchor;
  const position = toScene(anchor.x_m, anchor.y_m, anchor.alt_m);
  return (
    <group name="truth-marker" position={position}>
      <mesh position={[0, -position[1] / 2, 0]}>
        <cylinderGeometry args={[0.1, 0.1, Math.max(position[1], 3), 8]} />
        <meshBasicMaterial color="#f59e0b" transparent opacity={0.22} depthWrite={false} />
      </mesh>
      <mesh rotation={[-Math.PI / 2, 0, 0]}>
        <ringGeometry args={[3.7, 4.0, 4]} />
        <meshBasicMaterial color="#f59e0b" transparent opacity={0.82} depthWrite={false} />
      </mesh>
      <mesh>
        <octahedronGeometry args={[1.55, 0]} />
        <meshStandardMaterial
          color="#f59e0b"
          emissive="#f59e0b"
          emissiveIntensity={0.85}
          roughness={0.45}
          metalness={0.15}
          transparent
          opacity={0.86}
        />
      </mesh>
      <Html position={[0, 14.2, 0]} center portal={labelPortal ?? undefined} style={{ pointerEvents: "none" }}>
        <div
          className="marker-label truth-marker-label"
          data-testid="truth-marker-label"
          title={`${truthOriginLabel(truth.origin)} · separate from ML predictions; not used by inference`}
        >
          <span className="marker-pip amber" />
          SIM TRUTH · {labelOf(truth.kind)} · {truth.start_s?.toFixed(1)}–{truth.end_s?.toFixed(1)} s
        </div>
      </Html>
    </group>
  );
}

function CueLabel({
  position,
  text,
  title,
  testId = "anomaly-cue",
}: {
  position: SceneVec3;
  text: string;
  title?: string;
  testId?: string;
}) {
  const labelPortal = useLabelPortal();
  return (
    <Html position={position} center portal={labelPortal ?? undefined} style={{ pointerEvents: "none" }}>
      <div className="scene-label cue-label" data-testid={testId} title={title}>
        {text}
      </div>
    </Html>
  );
}

function Arrow({
  from,
  to,
  color,
  width = 2,
}: {
  from: SceneVec3;
  to: SceneVec3;
  color: string;
  width?: number;
}) {
  const mid: SceneVec3 = [(from[0] + to[0]) / 2, (from[1] + to[1]) / 2, (from[2] + to[2]) / 2];
  const length = Math.hypot(to[0] - from[0], to[1] - from[1], to[2] - from[2]);
  if (length < 0.01) return null;
  return (
    <group>
      <Line points={[from, to]} color={color} lineWidth={width} />
      <mesh position={to}>
        <sphereGeometry args={[0.28, 10, 8]} />
        <meshBasicMaterial color={color} />
      </mesh>
      <mesh position={mid}>
        <sphereGeometry args={[0.08, 6, 6]} />
        <meshBasicMaterial color={color} />
      </mesh>
    </group>
  );
}

/**
 * Anomaly-specific 3D cues built exclusively from the causal telemetry window,
 * its explanation, mission plan and (only when available) explicitly labeled
 * simulator physical truth. Unknown semantics are not drawn.
 */
export function AnomalyCues({
  span,
  prediction,
  history,
  plan,
}: {
  span: AnomalySpan | null;
  prediction: PredictionEvent | null;
  history: TelemetryEntry[];
  plan: PlanPoint[];
}) {
  if (!span) return null;
  const anchor = span.anchor;
  const anchorPos = toScene(anchor.x_m, anchor.y_m, anchor.alt_m);
  const entry = entryAtTick(history, anchor.tick);
  const row = entry?.row ?? null;
  const observed = prediction?.explanation.observed;
  const label = span.label;
  const topLabelPos: SceneVec3 = [anchorPos[0], anchorPos[1] - 7.4, anchorPos[2]];

  if (label === "gps_spoofing") {
    const physical = anchor.sim_truth_position;
    if (physical) {
      const physicalScene = toScene(physical.x_m, physical.y_m, physical.alt_m);
      const horizontal = Math.hypot(anchor.x_m - physical.x_m, anchor.y_m - physical.y_m);
      const vertical = anchor.alt_m - physical.alt_m;
      const mid: SceneVec3 = [
        (anchorPos[0] + physicalScene[0]) / 2,
        anchorPos[1] - 5.8,
        (anchorPos[2] + physicalScene[2]) / 2,
      ];
      return (
        <group name="cue-gps-spoofing">
          <Arrow from={physicalScene} to={anchorPos} color="#fb923c" width={2.6} />
          <mesh position={anchorPos}>
            <sphereGeometry args={[0.85, 14, 10]} />
            <meshStandardMaterial color="#a78bfa" emissive="#7c3aed" emissiveIntensity={1.1} roughness={0.35} />
          </mesh>
          <mesh position={anchorPos} rotation={[-Math.PI / 2, 0, 0]}>
            <ringGeometry args={[3.2, 3.5, 36]} />
            <meshBasicMaterial color="#a78bfa" transparent opacity={0.75} depthWrite={false} />
          </mesh>
          <CueLabel
            position={mid}
            text={`GPS↔physical offset (simulation-only): ${horizontal.toFixed(1)} m horizontal · ${vertical >= 0 ? "+" : ""}${vertical.toFixed(1)} m vertical`}
            title="Simulation-only difference between measured GPS fix and simulator physical truth at this detection anchor. Ground truth is not passed to inference."
          />
        </group>
      );
    }
    const residual = observed
      ? `GPS residual cue (telemetry only): IMU ${observed.gps_imu_residual_mean_mps2.toFixed(2)} m/s² · baro ${observed.gps_baro_residual_max_m.toFixed(1)} m`
      : "GPS residual cue (telemetry only)";
    return (
      <group name="cue-gps-spoofing">
        <mesh position={anchorPos} rotation={[-Math.PI / 2, 0, 0]}>
          <ringGeometry args={[3.2, 3.5, 36]} />
          <meshBasicMaterial color="#a78bfa" transparent opacity={0.75} depthWrite={false} />
        </mesh>
        <CueLabel position={topLabelPos} text={residual} title="No physical truth trajectory for this source; shown from telemetry residuals only." />
      </group>
    );
  }

  if (label === "gps_jamming") {
    const near = history
      .filter((item) => item.tick >= anchor.tick - 10 && item.tick <= anchor.tick + 10)
      .slice(0, 19);
    const hdop = row?.gps_hdop ?? 1;
    const ringRadius = 2.6 + Math.min(hdop, 10) * 0.7;
    return (
      <group name="cue-gps-jamming">
        {near.map((item) => {
          const point = toScene(item.row.x_m, item.row.y_m, item.row.alt_m);
          return (
            <mesh key={`gps-jitter-${item.tick}`} position={point}>
              <sphereGeometry args={[0.24, 8, 6]} />
              <meshBasicMaterial color="#a78bfa" transparent opacity={0.72} />
            </mesh>
          );
        })}
        <mesh position={anchorPos} rotation={[-Math.PI / 2, 0, 0]}>
          <ringGeometry args={[ringRadius, ringRadius + 0.3, 38]} />
          <meshBasicMaterial color="#f87171" transparent opacity={0.82} depthWrite={false} />
        </mesh>
        <CueLabel
          position={topLabelPos}
          text={row ? `GNSS jitter cloud · ${row.gps_sats.toFixed(0)} sats · HDOP ${row.gps_hdop.toFixed(2)} (raw)` : "GNSS jitter cloud"}
          title="Measured GPS scatter from telemetry around the detection anchor; ring radius scales with raw HDOP."
        />
      </group>
    );
  }

  if (label === "wind_gust") {
    if (!row) return <CueLabel position={topLabelPos} text="Wind cue · telemetry sample unavailable" />;
    const scale = 1.9;
    const groundEnd: SceneVec3 = [
      anchorPos[0] + row.vx_mps * scale,
      anchorPos[1] + row.vz_mps * scale * 0.5,
      anchorPos[2] - row.vy_mps * scale,
    ];
    const rad = degToRad(row.heading_deg);
    const airEnd: SceneVec3 = [
      anchorPos[0] + Math.cos(rad) * row.airspeed_mps * scale,
      anchorPos[1],
      anchorPos[2] - Math.sin(rad) * row.airspeed_mps * scale,
    ];
    const speed = groundSpeed(row);
    return (
      <group name="cue-wind-gust">
        <Arrow from={anchorPos} to={groundEnd} color="#34d399" width={2.2} />
        <Arrow from={anchorPos} to={airEnd} color="#22d3ee" width={2.2} />
        <Arrow from={airEnd} to={groundEnd} color="#fbbf24" width={1.7} />
        <CueLabel
          position={topLabelPos}
          text={`Wind cue · ground ${speed.toFixed(1)} m/s vs airspeed ${row.airspeed_mps.toFixed(1)} m/s · gap ${Math.abs(speed - row.airspeed_mps).toFixed(1)} m/s`}
          title="Vectors derived from telemetry vx/vy/vz, heading and airspeed (cyan=heading/airspeed, green=ground velocity, amber=difference)."
        />
      </group>
    );
  }

  if (label === "motor_fault") {
    if (!row) return <CueLabel position={topLabelPos} text="Motor cue · telemetry sample unavailable" />;
    const outputs = [row.motor_1, row.motor_2, row.motor_3, row.motor_4];
    const minValue = Math.min(...outputs);
    const minIndex = outputs.indexOf(minValue);
    return (
      <group name="cue-motor-fault">
        {outputs.map((value, index) => {
          const height = 1.2 + Math.max(0, Math.min(1, value)) * 8.5;
          const x = anchorPos[0] + (index - 1.5) * 2.1;
          const isWeak = index === minIndex;
          return (
            <mesh key={`motor-bar-${index}`} position={[x, anchorPos[1] - 3 + height / 2, anchorPos[2] + 3.6]}>
              <boxGeometry args={[1.35, height, 1.35]} />
              <meshStandardMaterial
                color={isWeak ? "#ef4444" : "#38bdf8"}
                emissive={isWeak ? "#ef4444" : "#0ea5e9"}
                emissiveIntensity={isWeak ? 1.4 : 0.45}
                roughness={0.45}
                metalness={0.25}
              />
            </mesh>
          );
        })}
        <CueLabel
          position={topLabelPos}
          text={`Motor output (normalized 0–1, NOT RPM) · M${minIndex + 1} lowest ${minValue.toFixed(2)} · spread ${(Math.max(...outputs) - minValue).toFixed(2)}`}
          title="Bars show actual normalized motor output telemetry motor_1..motor_4; lowest output is highlighted. No RPM data is available."
        />
      </group>
    );
  }

  if (label === "compass_fault") {
    if (!row) return <CueLabel position={topLabelPos} text="Compass cue · telemetry sample unavailable" />;
    const headingEnd: SceneVec3 = [
      anchorPos[0] + headingForwardScene(row.heading_deg)[0] * 8,
      anchorPos[1] + 0.4,
      anchorPos[2] + headingForwardScene(row.heading_deg)[2] * 8,
    ];
    const speed = groundSpeed(row);
    let text: string;
    let courseEnd: SceneVec3 | null = null;
    if (speed > 0.5) {
      const courseDeg = (Math.atan2(row.vy_mps, row.vx_mps) * 180) / Math.PI;
      const rad = degToRad(courseDeg);
      courseEnd = [anchorPos[0] + Math.cos(rad) * 8, anchorPos[1] + 0.4, anchorPos[2] - Math.sin(rad) * 8];
      text = `Compass cue · heading ${row.heading_deg.toFixed(0)}° vs ground course ${courseDeg.toFixed(0)}° (Δ ${wrapDeg(row.heading_deg - courseDeg).toFixed(1)}°)`;
    } else {
      text = `Compass cue · heading ${row.heading_deg.toFixed(0)}° · compass–gyro residual ${observed?.compass_gyro_residual_max_dps.toFixed(1) ?? "—"}°/s`;
    }
    return (
      <group name="cue-compass-fault">
        <mesh position={anchorPos} rotation={[-Math.PI / 2, 0, 0]}>
          <torusGeometry args={[4.2, 0.14, 8, 44]} />
          <meshBasicMaterial color="#22d3ee" transparent opacity={0.55} depthWrite={false} />
        </mesh>
        <Arrow from={anchorPos} to={headingEnd} color="#22d3ee" width={2.2} />
        {courseEnd ? <Arrow from={anchorPos} to={courseEnd} color="#34d399" width={2.0} /> : null}
        <CueLabel
          position={topLabelPos}
          text={text}
          title="Compass heading arrow (cyan) and ground-course arrow (green) computed from telemetry heading and vx/vy."
        />
      </group>
    );
  }

  if (label === "waypoint_skip") {
    const currentWp = row ? Math.round(row.wp_index) : null;
    let jump = observed?.max_waypoint_index_jump_steps ?? 0;
    if (!jump && row) {
      const earlier = history.filter((item) => item.tick >= anchor.tick - 8 && item.tick <= anchor.tick);
      for (let i = 1; i < earlier.length; i += 1) {
        jump = Math.max(jump, earlier[i].row.wp_index - earlier[i - 1].row.wp_index);
      }
    }
    const skipped: number[] = [];
    if (currentWp !== null && jump >= 1) {
      for (let index = Math.max(0, currentWp - Math.round(jump) + 1); index < currentWp; index += 1) {
        if (index >= 0 && index < plan.length) skipped.push(index);
      }
    }
    return (
      <group name="cue-waypoint-skip">
        {skipped.map((index) => {
          const point = plan[index];
          const pos = toScene(point.x_m, point.y_m, point.alt_m);
          const a: SceneVec3 = [pos[0] - 2.4, pos[1], pos[2] - 2.4];
          const b: SceneVec3 = [pos[0] + 2.4, pos[1], pos[2] + 2.4];
          const c: SceneVec3 = [pos[0] - 2.4, pos[1], pos[2] + 2.4];
          const d: SceneVec3 = [pos[0] + 2.4, pos[1], pos[2] - 2.4];
          return (
            <group key={`skipped-wp-${index}`}>
              <mesh position={pos} rotation={[-Math.PI / 2, 0, 0]}>
                <ringGeometry args={[2.6, 2.95, 30]} />
                <meshBasicMaterial color="#ef4444" transparent opacity={0.85} depthWrite={false} />
              </mesh>
              <Line points={[a, b]} color="#ef4444" lineWidth={2.4} />
              <Line points={[c, d]} color="#ef4444" lineWidth={2.4} />
              <CueLabel position={[pos[0], pos[1] + 3.4, pos[2]]} text={`Skipped target WP ${index}`} testId="anomaly-cue-skip" />
            </group>
          );
        })}
        <CueLabel
          position={topLabelPos}
          text={`Waypoint skip cue · index jump ${Math.round(jump || 0)} · active target WP ${currentWp ?? "—"}`}
          title="Derived from telemetry wp_index transitions and the planned route."
        />
      </group>
    );
  }

  return null;
}
