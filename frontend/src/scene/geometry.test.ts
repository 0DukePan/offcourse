import { describe, expect, it } from "vitest";
import * as THREE from "three";
import {
  cameraAspectZoom,
  cameraStanceForMode,
  computeSceneBounds,
  degToRad,
  distanceTelemetry,
  droneQuaternion,
  fromScene,
  headingForwardScene,
  nearestOnPlan,
  planToPoints,
  pointInSpans,
  selectPathPointsInRange,
  toScene,
  wrapDeg,
  type PlanPoint,
} from "./geometry";

describe("coordinate mapping", () => {
  it("maps telemetry east/north/altitude to scene X/Y/Z with Z=-north", () => {
    expect(toScene(10, 20, 30)).toEqual([10, 30, -20]);
    const roundTrip = fromScene(toScene(12.5, -8.25, 64.0));
    expect(roundTrip[0]).toBeCloseTo(12.5);
    expect(roundTrip[1]).toBeCloseTo(-8.25);
    expect(roundTrip[2]).toBeCloseTo(64.0);
  });

  it("uses heading atan2(north, east) and maps forward onto scene axes", () => {
    const east = headingForwardScene(0);
    expect(east[0]).toBeCloseTo(1);
    expect(east[1]).toBeCloseTo(0);
    expect(east[2]).toBeCloseTo(0);

    const north = headingForwardScene(90);
    expect(north[0]).toBeCloseTo(0);
    expect(north[1]).toBeCloseTo(0);
    expect(north[2]).toBeCloseTo(-1);
  });

  it("rotates the drone's local +X forward axis by yaw", () => {
    const q = droneQuaternion(90, 0, 0);
    const forward = new THREE.Vector3(1, 0, 0).applyQuaternion(q);
    expect(forward.x).toBeCloseTo(0, 5);
    expect(forward.y).toBeCloseTo(0, 5);
    expect(forward.z).toBeCloseTo(-1, 5);
    expect(q.length()).toBeCloseTo(1, 6);
  });

  it("applies roll and pitch as a normalized attitude quaternion", () => {
    const q = droneQuaternion(45, 12, -7);
    expect(q.length()).toBeCloseTo(1, 6);
    const localUp = new THREE.Vector3(0, 1, 0).applyQuaternion(q);
    expect(localUp.y).toBeLessThan(1);
  });

  it("wraps angles into [-180, 180) and converts degrees", () => {
    expect(wrapDeg(190)).toBeCloseTo(-170);
    expect(wrapDeg(-190)).toBeCloseTo(170);
    expect(wrapDeg(45)).toBeCloseTo(45);
    expect(degToRad(180)).toBeCloseTo(Math.PI);
  });
});

describe("plan helpers", () => {
  const plan: PlanPoint[] = [
    { x_m: 0, y_m: 0, alt_m: 30 },
    { x_m: 100, y_m: 0, alt_m: 50 },
  ];

  it("parses plan waypoint arrays and rejects malformed entries", () => {
    expect(planToPoints([[1, 2, 3], [4, 5], [Number.NaN, 2, 3]])).toEqual([
      { x_m: 1, y_m: 2, alt_m: 3 },
    ]);
  });

  it("finds the nearest point on a planned segment with interpolated altitude", () => {
    const nearest = nearestOnPlan(plan, 50, 10, 45);
    expect(nearest).not.toBeNull();
    expect(nearest!.distance_m).toBeCloseTo(10);
    expect(nearest!.x_m).toBeCloseTo(50);
    expect(nearest!.y_m).toBeCloseTo(0);
    expect(nearest!.alt_m).toBeCloseTo(40);
    expect(nearest!.fraction).toBeCloseTo(0.5);
    expect(nearest!.vertical_difference_m).toBeCloseTo(5);
  });

  it("computes scene bounds from the planned route", () => {
    const bounds = computeSceneBounds(plan, [], []);
    // Vertical altitude range (50m) * 2.2 = 110m outweighs the 100m horizontal span.
    expect(bounds.span).toBeCloseTo(110);
    expect(bounds.center[0]).toBeCloseTo(50);
    expect(bounds.center[1]).toBeCloseTo(50 * 0.43);
    expect(bounds.center[2]).toBeCloseTo(0);
    expect(bounds.maxAltitude).toBeCloseTo(50);
  });

  it("builds camera stances for orbit, follow, fpv and top modes", () => {
    const bounds = computeSceneBounds(plan, [], []);
    const drone: [number, number, number] = [20, 35, -10];
    const forward = headingForwardScene(90);

    const top = cameraStanceForMode("top", drone, forward, bounds);
    expect(top.position[1]).toBeGreaterThan(bounds.span);
    expect(top.lookAt).toEqual([bounds.center[0], 0, bounds.center[2]]);
    expect(top.up).toEqual([0, 0, -1]);

    const follow = cameraStanceForMode("follow", drone, forward, bounds);
    expect(follow.position[2]).toBeGreaterThan(drone[2]);
    expect(follow.lookAt[2]).toBeLessThan(drone[2]);

    const fpv = cameraStanceForMode("fpv", drone, forward, bounds);
    expect(fpv.position[2]).toBeLessThan(drone[2]);
    expect(fpv.lookAt[2]).toBeLessThan(fpv.position[2]);

    const orbit = cameraStanceForMode("orbit", drone, forward, bounds);
    expect(orbit.position[0]).toBeGreaterThan(bounds.center[0]);
    expect(orbit.lookAt).toEqual(bounds.center);
  });

  it("pulls chase and top cameras back for narrow aspect ratios", () => {
    expect(cameraAspectZoom(1.6)).toBe(1);
    expect(cameraAspectZoom(1.4)).toBe(1);
    expect(cameraAspectZoom(1.0)).toBeCloseTo(1.4);
    expect(cameraAspectZoom(0.5)).toBeCloseTo(2.2);
    expect(cameraAspectZoom(Number.NaN)).toBe(1);

    const bounds = computeSceneBounds(plan, [], []);
    const drone: [number, number, number] = [20, 35, -10];
    const forward = headingForwardScene(90);
    const narrowZoom = cameraAspectZoom(1.0);
    const orbitWide = cameraStanceForMode("orbit", drone, forward, bounds, 1);
    const orbitNarrow = cameraStanceForMode("orbit", drone, forward, bounds, narrowZoom);
    expect(orbitNarrow.position[0]).toBeGreaterThan(orbitWide.position[0]);
    expect(orbitNarrow.position[1]).toBeGreaterThan(orbitWide.position[1]);
    const topWide = cameraStanceForMode("top", drone, forward, bounds, 1);
    const topNarrow = cameraStanceForMode("top", drone, forward, bounds, narrowZoom);
    expect(topNarrow.position[1]).toBeGreaterThan(topWide.position[1]);
  });

  it("slices path points inside a span including the preceding point", () => {
    const points = [0, 1, 2, 3, 4, 5].map((t_s) => ({ t_s }));
    expect(selectPathPointsInRange(points, 1.5, 3.5, 0.25).map((p) => p.t_s)).toEqual([1, 2, 3]);
    expect(pointInSpans(2, [{ start_s: 1, end_s: 2 }])).toBe(true);
    expect(pointInSpans(3, [{ start_s: 1, end_s: 2 }])).toBe(false);
    expect(distanceTelemetry([0, 0, 0], [3, 4, 12])).toBeCloseTo(13);
  });
});
