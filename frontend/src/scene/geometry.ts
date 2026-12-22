import * as THREE from "three";

export type SceneVec3 = [number, number, number];
export type TelemetryVec3 = [number, number, number];

export interface PlanPoint {
  x_m: number;
  y_m: number;
  alt_m: number;
}

export interface NearestPlanResult {
  x_m: number;
  y_m: number;
  alt_m: number;
  distance_m: number;
  vertical_difference_m: number;
  distance_3d_m: number;
  segment_index: number;
  fraction: number;
}

/** World mapping used everywhere in the 3D scene: X=East, Y=Altitude, Z=-North. */
export function toScene(xEast: number, yNorth: number, alt: number): SceneVec3 {
  return [xEast, alt, -yNorth];
}

export function fromScene(scene: SceneVec3): TelemetryVec3 {
  return [scene[0], -scene[2], scene[1]];
}

export function degToRad(deg: number): number {
  return (deg * Math.PI) / 180;
}

export function wrapDeg(deg: number): number {
  return ((((deg + 180) % 360) + 360) % 360) - 180;
}

/**
 * Telemetry heading uses atan2(north, east): 0° = +X (east), +90° = +Y (north).
 * With X=East, Y=Altitude, Z=-North, yaw about +Y maps local +X forward to
 * (cos h, 0, -sin h) = east/north heading direction.
 */
export function headingRotationY(headingDeg: number): number {
  return degToRad(headingDeg);
}

export function droneQuaternion(headingDeg: number, rollDeg: number, pitchDeg: number): THREE.Quaternion {
  const yaw = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), degToRad(headingDeg));
  const pitch = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), degToRad(pitchDeg));
  const roll = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), degToRad(rollDeg));
  // Local roll around forward +X, then pitch around lateral +Z, then yaw.
  return yaw.multiply(pitch).multiply(roll).normalize();
}

export function headingForwardScene(headingDeg: number): SceneVec3 {
  const rad = degToRad(headingDeg);
  return [Math.cos(rad), 0, -Math.sin(rad)];
}

export function planToPoints(planWaypoints: number[][]): PlanPoint[] {
  return planWaypoints
    .filter((point) => Array.isArray(point) && point.length >= 3)
    .map((point) => ({ x_m: Number(point[0]), y_m: Number(point[1]), alt_m: Number(point[2]) }))
    .filter((point) => Number.isFinite(point.x_m) && Number.isFinite(point.y_m) && Number.isFinite(point.alt_m));
}

/** Nearest point on the horizontal projection of the planned route (interpolated altitude). */
export function nearestOnPlan(
  plan: PlanPoint[],
  x: number,
  y: number,
  alt: number | null = null,
): NearestPlanResult | null {
  if (!plan.length) return null;
  if (plan.length === 1) {
    const p = plan[0];
    const dist = Math.hypot(x - p.x_m, y - p.y_m);
    const vertical = alt === null ? 0 : alt - p.alt_m;
    return {
      x_m: p.x_m,
      y_m: p.y_m,
      alt_m: p.alt_m,
      distance_m: dist,
      vertical_difference_m: vertical,
      distance_3d_m: Math.hypot(dist, vertical),
      segment_index: 0,
      fraction: 0,
    };
  }
  let best: NearestPlanResult | null = null;
  for (let index = 1; index < plan.length; index += 1) {
    const a = plan[index - 1];
    const b = plan[index];
    const dx = b.x_m - a.x_m;
    const dy = b.y_m - a.y_m;
    const lenSq = dx * dx + dy * dy;
    let t = 0;
    if (lenSq > 1e-12) {
      t = Math.max(0, Math.min(1, ((x - a.x_m) * dx + (y - a.y_m) * dy) / lenSq));
    }
    const px = a.x_m + t * dx;
    const py = a.y_m + t * dy;
    const pz = a.alt_m + t * (b.alt_m - a.alt_m);
    const dist = Math.hypot(x - px, y - py);
    const vertical = alt === null ? 0 : alt - pz;
    const candidate: NearestPlanResult = {
      x_m: px,
      y_m: py,
      alt_m: pz,
      distance_m: dist,
      vertical_difference_m: vertical,
      distance_3d_m: Math.hypot(dist, vertical),
      segment_index: index - 1,
      fraction: t,
    };
    if (!best || candidate.distance_m < best.distance_m) best = candidate;
  }
  return best;
}

export function distanceTelemetry(a: TelemetryVec3, b: TelemetryVec3): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

export interface SceneBounds {
  center: SceneVec3;
  span: number;
  planMin: SceneVec3;
  planMax: SceneVec3;
  maxAltitude: number;
}

export function computeSceneBounds(
  plan: PlanPoint[],
  measuredPoints: SceneVec3[],
  physicalPoints: SceneVec3[],
): SceneBounds {
  const points: SceneVec3[] = [
    ...plan.map((point) => toScene(point.x_m, point.y_m, point.alt_m)),
    ...measuredPoints,
    ...physicalPoints,
  ];
  if (!points.length) {
    return {
      center: [0, 20, 0],
      span: 120,
      planMin: [-50, 0, -50],
      planMax: [50, 60, 50],
      maxAltitude: 40,
    };
  }
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = 0;
  let maxY = 0;
  let minZ = Infinity;
  let maxZ = -Infinity;
  for (const p of points) {
    if (!Number.isFinite(p[0]) || !Number.isFinite(p[1]) || !Number.isFinite(p[2])) continue;
    minX = Math.min(minX, p[0]); maxX = Math.max(maxX, p[0]);
    minY = Math.min(minY, p[1]); maxY = Math.max(maxY, p[1]);
    minZ = Math.min(minZ, p[2]); maxZ = Math.max(maxZ, p[2]);
  }
  if (!Number.isFinite(minX)) {
    return { center: [0, 20, 0], span: 120, planMin: [-50, 0, -50], planMax: [50, 60, 50], maxAltitude: 40 };
  }
  const horizontal = Math.max(maxX - minX, maxZ - minZ);
  const vertical = Math.max(1, maxY - minY);
  const span = Math.max(80, horizontal, vertical * 2.2);
  return {
    center: [(minX + maxX) / 2, Math.max(0, maxY) * 0.43, (minZ + maxZ) / 2],
    span,
    planMin: [minX, minY, minZ],
    planMax: [maxX, maxY, maxZ],
    maxAltitude: maxY,
  };
}

export function cameraAspectZoom(aspect: number): number {
  if (!Number.isFinite(aspect) || aspect <= 0) return 1;
  // Narrow viewports have a smaller horizontal field of view at a fixed
  // vertical FOV, so pull the chase/top cameras back to keep routes and
  // labels inside the frame.
  return Math.max(1, Math.min(2.2, 1.4 / aspect));
}

export function cameraStanceForMode(
  mode: "orbit" | "follow" | "fpv" | "top",
  droneScene: SceneVec3,
  forward: SceneVec3,
  bounds: SceneBounds,
  zoom = 1,
): { position: SceneVec3; lookAt: SceneVec3; up: SceneVec3 } {
  const [cx, cy, cz] = bounds.center;
  if (mode === "top") {
    const height = (bounds.span * 1.45 + 60) * zoom;
    return {
      position: [cx, height, cz],
      lookAt: [cx, 0, cz],
      up: [0, 0, -1],
    };
  }
  if (mode === "follow") {
    const back = (24 + bounds.span * 0.06) * zoom;
    const up = (10 + bounds.span * 0.025) * zoom;
    return {
      position: [
        droneScene[0] - forward[0] * back,
        droneScene[1] + up,
        droneScene[2] - forward[2] * back,
      ],
      lookAt: [droneScene[0] + forward[0] * 12, droneScene[1] + 1.5, droneScene[2] + forward[2] * 12],
      up: [0, 1, 0],
    };
  }
  if (mode === "fpv") {
    return {
      position: [droneScene[0] + forward[0] * 0.35, droneScene[1] + 0.1, droneScene[2] + forward[2] * 0.35],
      lookAt: [droneScene[0] + forward[0] * 60, droneScene[1] - 2, droneScene[2] + forward[2] * 60],
      up: [0, 1, 0],
    };
  }
  // Orbit default stance around mission center, pulled back for narrow aspect ratios.
  const diagonal = bounds.span * 0.95 * zoom;
  return {
    position: [cx + diagonal, cy + (bounds.span * 0.55 + 25 - cy) * zoom, cz + diagonal],
    lookAt: [cx, cy, cz],
    up: [0, 1, 0],
  };
}

export function pointInSpans(
  timeS: number,
  spans: Array<{ start_s: number; end_s: number }>,
  tolerance = 0,
): boolean {
  return spans.some((span) => timeS >= span.start_s - tolerance && timeS <= span.end_s + tolerance);
}

export function selectPathPointsInRange<T extends { t_s: number }>(
  points: T[],
  startS: number,
  endS: number,
  paddingS = 0.25,
): T[] {
  const selected: T[] = [];
  let previous: T | null = null;
  for (const point of points) {
    if (point.t_s >= startS - paddingS && point.t_s <= endS + paddingS) {
      if (!selected.length && previous) selected.push(previous);
      selected.push(point);
    } else if (selected.length && point.t_s > endS + paddingS) {
      break;
    }
    previous = point;
  }
  return selected;
}
