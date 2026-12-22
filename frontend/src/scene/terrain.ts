import type { PlanPoint, SceneVec3 } from "./geometry";
import { toScene } from "./geometry";

export function hashSeed(input: string): number {
  let hash = 2166136261;
  for (let index = 0; index < input.length; index += 1) {
    hash ^= input.charCodeAt(index);
    hash = Math.imul(hash, 16777619);
  }
  return hash >>> 0;
}

export function mulberry32(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Deterministic gentle terrain height (metres) in scene coordinates (X=East, Z=-North). */
export function terrainHeight(x: number, z: number, seed: number): number {
  const east = x;
  const north = -z;
  const phase = (seed % 1000) * 0.013;
  const low = Math.sin(east * 0.006 + phase) * Math.cos(north * 0.007 - phase * 0.7) * 2.2;
  const mid = Math.sin(east * 0.021 + north * 0.013 + phase) * 0.7;
  const fine = Math.sin(east * 0.09 - north * 0.07 + phase * 2.1) * 0.12;
  const distanceFromOrigin = Math.hypot(east, north);
  const flatten = Math.min(1, distanceFromOrigin / 70);
  return Math.max(-0.4, (low + mid + fine) * flatten);
}

export interface BuildingSpec {
  x: number;
  z: number;
  width: number;
  depth: number;
  height: number;
  rotation: number;
  color: number;
  roofHeight: number;
}

export interface TreeSpec {
  x: number;
  z: number;
  height: number;
  radius: number;
  color: number;
}

export interface EnvironmentLayout {
  seed: number;
  terrainHalf: number;
  buildings: BuildingSpec[];
  trees: TreeSpec[];
  lights: Array<{ x: number; z: number }>;
}

function distanceToSegment2D(px: number, pz: number, ax: number, az: number, bx: number, bz: number): number {
  const dx = bx - ax;
  const dz = bz - az;
  const lenSq = dx * dx + dz * dz;
  if (lenSq <= 1e-9) return Math.hypot(px - ax, pz - az);
  const t = Math.max(0, Math.min(1, ((px - ax) * dx + (pz - az) * dz) / lenSq));
  return Math.hypot(px - (ax + t * dx), pz - (az + t * dz));
}

function distanceToPlanScene(planScene: SceneVec3[], x: number, z: number): number {
  if (!planScene.length) return Infinity;
  if (planScene.length === 1) return Math.hypot(x - planScene[0][0], z - planScene[0][2]);
  let best = Infinity;
  for (let index = 1; index < planScene.length; index += 1) {
    const d = distanceToSegment2D(
      x, z,
      planScene[index - 1][0], planScene[index - 1][2],
      planScene[index][0], planScene[index][2],
    );
    if (d < best) best = d;
  }
  return best;
}

/** Deterministic instanced building/tree/light layout placed outside the route corridor. */
export function buildEnvironmentLayout(
  plan: PlanPoint[],
  seedInput: string,
  quality: "high" | "balanced" | "performance" = "balanced",
): EnvironmentLayout {
  const seed = hashSeed(seedInput);
  const rng = mulberry32(seed);
  const planScene = plan.map((point) => toScene(point.x_m, point.y_m, point.alt_m));
  let centerX = 0;
  let centerZ = 0;
  let extent = 120;
  if (planScene.length) {
    const xs = planScene.map((p) => p[0]);
    const zs = planScene.map((p) => p[2]);
    centerX = (Math.min(...xs) + Math.max(...xs)) / 2;
    centerZ = (Math.min(...zs) + Math.max(...zs)) / 2;
    extent = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...zs) - Math.min(...zs), 90);
  }
  const terrainHalf = Math.max(260, extent * 2.1);
  const buildingCount = quality === "high" ? 34 : quality === "balanced" ? 24 : 12;
  const treeCount = quality === "high" ? 110 : quality === "balanced" ? 68 : 28;
  const buildings: BuildingSpec[] = [];
  let attempts = 0;
  while (buildings.length < buildingCount && attempts < buildingCount * 18) {
    attempts += 1;
    const angle = rng() * Math.PI * 2;
    const radius = extent * (0.45 + rng() * 1.35);
    const x = centerX + Math.cos(angle) * radius;
    const z = centerZ + Math.sin(angle) * radius;
    if (Math.abs(x) > terrainHalf * 0.88 || Math.abs(z) > terrainHalf * 0.88) continue;
    const clearance = distanceToPlanScene(planScene, x, z);
    if (clearance < 52) continue;
    if (buildings.some((b) => Math.hypot(b.x - x, b.z - z) < 26)) continue;
    const width = 8 + rng() * 12;
    const depth = 8 + rng() * 12;
    const height = 6 + rng() * 14;
    const palette = [0x1b2632, 0x18212c, 0x202b36, 0x161f29];
    buildings.push({
      x,
      z,
      width,
      depth,
      height,
      rotation: Math.round(rng() * 4) * (Math.PI / 2) + (rng() - 0.5) * 0.12,
      color: palette[Math.floor(rng() * palette.length)],
      roofHeight: 0.6 + rng() * 1.4,
    });
  }
  const trees: TreeSpec[] = [];
  attempts = 0;
  while (trees.length < treeCount && attempts < treeCount * 12) {
    attempts += 1;
    const angle = rng() * Math.PI * 2;
    const radius = extent * (0.25 + rng() * 1.55);
    const x = centerX + Math.cos(angle) * radius;
    const z = centerZ + Math.sin(angle) * radius;
    if (Math.abs(x) > terrainHalf * 0.95 || Math.abs(z) > terrainHalf * 0.95) continue;
    if (distanceToPlanScene(planScene, x, z) < 15) continue;
    if (buildings.some((b) => Math.hypot(b.x - x, b.z - z) < 10 + b.width * 0.5)) continue;
    if (trees.some((t) => Math.hypot(t.x - x, t.z - z) < 4.5)) continue;
    trees.push({
      x,
      z,
      height: 4.5 + rng() * 6.5,
      radius: 1.7 + rng() * 1.9,
      color: [0x123328, 0x183d2e, 0x1b4635, 0x142e26][Math.floor(rng() * 4)],
    });
  }
  const lights: Array<{ x: number; z: number }> = [];
  const start = planScene[0];
  if (start) {
    for (let index = 0; index < 8; index += 1) {
      const angle = (index / 8) * Math.PI * 2;
      lights.push({ x: start[0] + Math.cos(angle) * 22, z: start[2] + Math.sin(angle) * 22 });
    }
  }
  return { seed, terrainHalf, buildings, trees, lights };
}
