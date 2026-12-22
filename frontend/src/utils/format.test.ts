import { describe, expect, it } from "vitest";
import {
  appendBounded,
  downsampleForDisplay,
  fmtDuration,
  fmtNumber,
  fmtPercent,
  fmtSigned,
  labelOf,
  sourceModeLabel,
  sourceModeShort,
  spanKey,
  truthOriginLabel,
} from "./format";

describe("formatting helpers", () => {
  it("marks unavailable or non-finite numbers with an em dash", () => {
    expect(fmtNumber(null)).toBe("—");
    expect(fmtNumber(undefined)).toBe("—");
    expect(fmtNumber(Number.NaN)).toBe("—");
    expect(fmtNumber(12, 1)).toBe("12");
    expect(fmtNumber(12.345, 2)).toBe("12.35");
    expect(fmtPercent(0.973, 1)).toBe("97.3%");
    expect(fmtSigned(2.5, 2)).toBe("+2.50");
    expect(fmtSigned(-2.5, 2)).toBe("-2.50");
    expect(fmtDuration(65.2)).toBe("1:05.2");
    expect(fmtDuration(null)).toBe("—");
  });

  it("labels backends, faults and truth origins", () => {
    expect(labelOf("gps_spoofing")).toBe("GPS spoofing");
    expect(labelOf("isolation_forest")).toBe("Isolation Forest");
    expect(labelOf("temporal")).toBe("LSTM autoencoder");
    expect(labelOf("waypoint_skip")).toBe("Waypoint skip");
    expect(truthOriginLabel("simulator_ground_truth")).toContain("simulation only");
    expect(truthOriginLabel("dataset_manifest_simulation")).toContain("manifest");
    expect(truthOriginLabel(null)).toBe("Unknown truth origin");
  });

  it("never calls precomputed rows live telemetry", () => {
    const simulation = sourceModeLabel("precomputed_simulation_playback");
    expect(simulation).toContain("PRECOMPUTED SIMULATION PLAYBACK");
    expect(simulation).toContain("inference online");
    expect(simulation.toLowerCase()).not.toContain("live telemetry");

    const independent = sourceModeLabel("precomputed_independent_playback");
    expect(independent).toContain("INDEPENDENT SIMULATOR PLAYBACK");
    expect(independent.toLowerCase()).not.toContain("live telemetry");

    const recording = sourceModeLabel("recording_replay");
    expect(recording).toContain("RECORDING REPLAY");
    expect(recording.toLowerCase()).not.toContain("live telemetry");
    expect(sourceModeShort("recording_replay")).toBe("Recording replay");
    expect(sourceModeLabel(null)).toBe("NO ACTIVE SOURCE");
  });

  it("creates unique span keys across branches and windows", () => {
    const base = { label: "gps_spoofing", start_s: 9.6, first_detected_s: 14.6 };
    expect(spanKey({ ...base, model: "supervised" })).not.toBe(
      spanKey({ ...base, model: "isolation_forest" }),
    );
    expect(spanKey({ ...base, model: "supervised" })).toBe(spanKey({ ...base, model: "supervised" }));
    expect(spanKey({ ...base, model: "supervised", start_s: 9.61 })).not.toBe(
      spanKey({ ...base, model: "supervised" }),
    );
  });
});

describe("bounded buffers and display downsampling", () => {
  it("downsamples for display while preserving first and last samples", () => {
    const items = Array.from({ length: 1000 }, (_, index) => index);
    const sampled = downsampleForDisplay(items, 320);
    expect(sampled).toHaveLength(320);
    expect(sampled[0]).toBe(0);
    expect(sampled[sampled.length - 1]).toBe(999);
    expect(downsampleForDisplay([1, 2, 3], 10)).toEqual([1, 2, 3]);
  });

  it("appends while capping the retained history length", () => {
    expect(appendBounded([1, 2], 3, 2)).toEqual([2, 3]);
    expect(appendBounded([1, 2], 3, 3)).toEqual([1, 2, 3]);
    expect(appendBounded([1], 2, 5)).toEqual([1, 2]);
  });
});
