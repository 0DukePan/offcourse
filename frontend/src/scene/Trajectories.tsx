import { useMemo } from "react";
import { Html, Line } from "@react-three/drei";
import type { AnomalySpan, TelemetryEntry } from "../types";
import { downsampleForDisplay, spanKey } from "../utils/format";
import type { PlanPoint, SceneBounds, SceneVec3 } from "./geometry";
import {
  nearestOnPlan,
  selectPathPointsInRange,
  toScene,
} from "./geometry";
import { useLabelPortal } from "./labelPortal";

interface TrajectoriesProps {
  plan: PlanPoint[];
  history: TelemetryEntry[];
  spans: AnomalySpan[];
  selectedSpanKey: string | null;
  hasPhysicalTruth: boolean;
  measuredScene: SceneVec3 | null;
  measuredTelemetry: [number, number, number] | null;
  quality: "high" | "balanced" | "performance";
  bounds: SceneBounds;
}

export default function Trajectories({
  plan,
  history,
  spans,
  selectedSpanKey,
  hasPhysicalTruth,
  measuredScene,
  measuredTelemetry,
  quality,
  bounds,
}: TrajectoriesProps) {
  const labelPortal = useLabelPortal();
  const maxPathPoints = quality === "high" ? 2200 : quality === "balanced" ? 1400 : 700;

  const planPoints = useMemo<SceneVec3[]>(
    () => plan.map((point) => toScene(point.x_m, point.y_m, point.alt_m)),
    [plan],
  );

  const measuredPoints = useMemo<SceneVec3[]>(() => {
    const points = downsampleForDisplay(history, maxPathPoints).map((entry) =>
      toScene(entry.row.x_m, entry.row.y_m, entry.row.alt_m),
    );
    return points;
  }, [history, maxPathPoints]);

  const physicalPoints = useMemo<SceneVec3[]>(() => {
    if (!hasPhysicalTruth) return [];
    const points = downsampleForDisplay(history, maxPathPoints)
      .filter((entry) => entry.sim_truth_position !== null)
      .map((entry) => {
        const truth = entry.sim_truth_position!;
        return toScene(truth.x_m, truth.y_m, truth.alt_m);
      });
    return points;
  }, [history, hasPhysicalTruth, maxPathPoints]);

  const anomalyOverlays = useMemo(
    () =>
      spans
        .map((span) => {
          const points = selectPathPointsInRange(history, span.start_s, span.end_s, 0.3)
            .map((entry) => toScene(entry.row.x_m, entry.row.y_m, entry.row.alt_m));
          return { key: spanKey(span), points, selected: spanKey(span) === selectedSpanKey, span };
        })
        .filter((item) => item.points.length >= 2),
    [history, spans, selectedSpanKey],
  );

  const deviation = useMemo(() => {
    if (!measuredScene || !measuredTelemetry || !plan.length) return null;
    const [east, north, alt] = measuredTelemetry;
    const nearest = nearestOnPlan(plan, east, north, alt);
    if (!nearest || nearest.distance_m < 0.3) return null;
    const targetScene = toScene(nearest.x_m, nearest.y_m, nearest.alt_m);
    return {
      from: measuredScene,
      to: targetScene,
      distance: nearest.distance_m,
      midpoint: [
        (measuredScene[0] + targetScene[0]) / 2,
        (measuredScene[1] + targetScene[1]) / 2 + 1.1,
        (measuredScene[2] + targetScene[2]) / 2,
      ] as SceneVec3,
    };
  }, [measuredScene, measuredTelemetry, plan]);

  return (
    <group name="trajectories">
      {planPoints.length >= 2 ? (
        <Line
          points={planPoints}
          color="#22d3ee"
          lineWidth={1.9}
          dashed
          dashSize={Math.max(2.5, bounds.span * 0.025)}
          gapSize={Math.max(1.8, bounds.span * 0.017)}
          transparent
          opacity={0.92}
        />
      ) : null}

      {physicalPoints.length >= 2 ? (
        <Line
          points={physicalPoints}
          color="#34d399"
          lineWidth={2.3}
          transparent
          opacity={0.95}
        />
      ) : null}

      {measuredPoints.length >= 2 ? (
        <Line
          points={measuredPoints}
          color="#a78bfa"
          lineWidth={1.7}
          dashed
          dashSize={2.2}
          gapSize={1.6}
          transparent
          opacity={0.92}
        />
      ) : null}

      {anomalyOverlays.map((item) => (
        <group key={item.key}>
          <Line
            points={item.points}
            color={item.selected ? "#ff6b7a" : "#ef4444"}
            lineWidth={item.selected ? 4.4 : 3.2}
            transparent
            opacity={0.96}
          />
        </group>
      ))}

      {deviation ? (
        <group>
          <Line
            points={[deviation.from, deviation.to]}
            color="#fbbf24"
            lineWidth={1.4}
            dashed
            dashSize={1.3}
            gapSize={1.0}
            transparent
            opacity={0.9}
          />
          <Html position={deviation.midpoint} center portal={labelPortal ?? undefined} style={{ pointerEvents: "none" }}>
            <div className="scene-label deviation-label" data-testid="deviation-label">
              Δplan {deviation.distance.toFixed(1)} m
            </div>
          </Html>
        </group>
      ) : null}
    </group>
  );
}
