import { describe, expect, it } from "vitest";
import {
  entryAtTick,
  findSpanLatency,
  findSpanPrediction,
  gpsQualityIndicator,
  groundSpeed,
  navigationErrorSummary,
  waypointProgress,
} from "./analysis";
import {
  baseMetrics,
  baseNav,
  makeEntry,
  makePrediction,
  makeRow,
  makeSpan,
  unavailableMetrics,
} from "../test/fixtures";

describe("analysis helpers", () => {
  it("selects the highest-score detected prediction overlapping a span", () => {
    const detected = { ...makePrediction(), tick: 81, anomaly_prob: 0.98, detected: true };
    const undetected = { ...makePrediction(), tick: 75, anomaly_prob: 0.4, detected: false };
    const outside = {
      ...makePrediction(),
      tick: 200,
      window_start_s: 30,
      window_end_s: 35,
      anomaly_prob: 0.99,
      detected: true,
    };
    expect(findSpanPrediction([undetected, detected, outside], makeSpan())).toBe(detected);
    expect(findSpanPrediction([undetected], makeSpan())).toBe(undetected);
    expect(findSpanPrediction([outside], makeSpan())).toBeNull();
    expect(findSpanPrediction([], makeSpan())).toBeNull();
  });

  it("extracts signed detection latency from available metrics and null otherwise", () => {
    expect(findSpanLatency(0, baseMetrics)).toBe(2.94);
    expect(findSpanLatency(5, baseMetrics)).toBeNull();
    expect(findSpanLatency(0, unavailableMetrics)).toBeNull();
    expect(findSpanLatency(0, null)).toBeNull();
  });

  it("looks up telemetry by tick and falls back to the nearest retained sample", () => {
    const history = [makeEntry(0, { t_s: 0 }), makeEntry(3, { t_s: 0.6 }), makeEntry(6, { t_s: 1.2 })];
    expect(entryAtTick(history, 3)?.tick).toBe(3);
    expect(entryAtTick(history, 5)?.tick).toBe(6);
    expect(entryAtTick([], 1)).toBeNull();
  });

  it("derives ground speed and waypoint progress from measured telemetry only", () => {
    const row = makeRow({ vx_mps: 3, vy_mps: 4, wp_index: 2 });
    expect(groundSpeed(row)).toBeCloseTo(5);
    expect(waypointProgress(row, 5)).toBeCloseTo(0.5);
    expect(waypointProgress(null, 5)).toBe(0);
    expect(waypointProgress(row, 1)).toBe(0);
  });

  it("labels raw GPS quality without calling it a calibrated uncertainty", () => {
    const ok = gpsQualityIndicator(makeRow({ gps_sats: 12, gps_hdop: 1.0 }));
    expect(ok.tone).toBe("ok");
    expect(ok.label).toBe("12 sats · HDOP 1.00");
    expect(ok.note.toLowerCase()).toContain("not a calibrated");

    expect(gpsQualityIndicator(makeRow({ gps_sats: 7, gps_hdop: 2.8 })).tone).toBe("warn");
    expect(gpsQualityIndicator(makeRow({ gps_sats: 4, gps_hdop: 5 })).tone).toBe("bad");
    expect(gpsQualityIndicator(null).label).toBe("—");
  });

  it("summarizes live navigation errors with explicit signs", () => {
    const summary = navigationErrorSummary(baseNav);
    expect(summary[0]).toContain("spatial deviation 1.2 m");
    expect(summary[1]).toContain("+0.4 m");
    expect(summary[2]).toContain("-4.2");
    expect(navigationErrorSummary(null)).toEqual([]);
  });
});
