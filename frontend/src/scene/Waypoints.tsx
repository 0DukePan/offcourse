import { useMemo } from "react";
import { Html, Line } from "@react-three/drei";
import type { PlanPoint } from "./geometry";
import { toScene } from "./geometry";
import { terrainHeight } from "./terrain";
import { useLabelPortal } from "./labelPortal";

interface WaypointsProps {
  plan: PlanPoint[];
  activeIndex: number;
  seed: number;
  showLabels?: boolean;
}

export default function Waypoints({
  plan,
  activeIndex,
  seed,
  showLabels = true,
}: WaypointsProps) {
  const labelPortal = useLabelPortal();
  const markers = useMemo(
    () =>
      plan.map((point, index) => {
        const scene = toScene(point.x_m, point.y_m, point.alt_m);
        const ground = terrainHeight(scene[0], scene[2], seed);
        const completed = index < activeIndex;
        const active = index === activeIndex && index < plan.length - 1;
        return { point, index, scene, ground, completed, active };
      }),
    [plan, activeIndex, seed],
  );
  return (
    <group name="waypoints">
      {markers.map(({ index, scene, ground, completed, active }) => {
        const color = active ? "#7de3ff" : completed ? "#34d399" : "#5f7791";
        const ringRadius = active ? 2.4 : 1.55;
        return (
          <group key={`wp-${index}`} position={[scene[0], scene[1], scene[2]]}>
            <Line
              points={[
                [0, ground - scene[1], 0],
                [0, 0, 0],
              ]}
              color={color}
              lineWidth={active ? 1.3 : 0.7}
              transparent
              opacity={active ? 0.75 : 0.28}
              dashed={!active}
              dashSize={1.2}
              gapSize={1.2}
            />
            <mesh rotation={[-Math.PI / 2, 0, 0]}>
              <ringGeometry args={[ringRadius - 0.16, ringRadius, 28]} />
              <meshBasicMaterial
                color={color}
                transparent
                opacity={active ? 0.95 : completed ? 0.6 : 0.5}
                depthWrite={false}
              />
            </mesh>
            <mesh>
              <octahedronGeometry args={[active ? 0.85 : 0.55, 0]} />
              <meshStandardMaterial
                color={color}
                emissive={color}
                emissiveIntensity={active ? 1.6 : completed ? 0.5 : 0.25}
                roughness={0.4}
                metalness={0.3}
              />
            </mesh>
            {showLabels ? (
              (() => {
                // Endpoints are always labelled; every waypoint keeps its 3D marker,
                // while the active label follows mission progress without cluttering the scene.
                const isStart = index === 0;
                const isEnd = index === plan.length - 1;
                const showText = isStart || isEnd || active;
                if (!showText) return null;
                return (
                  <Html position={[0, active ? 4.2 : 3.2, 0]} center portal={labelPortal ?? undefined} style={{ pointerEvents: "none" }}>
                    <div className={`wp-tag ${active ? "active" : completed ? "done" : ""}`}>
                      {isStart ? "WP 0 · START" : isEnd ? `WP ${index} · END` : `WP ${index} · ACTIVE`}
                    </div>
                  </Html>
                );
              })()
            ) : null}
          </group>
        );
      })}
    </group>
  );
}
