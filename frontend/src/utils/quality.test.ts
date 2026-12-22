import { describe, expect, it } from "vitest";
import {
  dprRangeFor,
  pipVisibleFor,
  qualityTierLabel,
  resolveQualityTier,
  shadowsEnabledFor,
} from "./quality";

describe("adaptive rendering quality", () => {
  it("maps measured FPS tiers when Auto is selected", () => {
    expect(resolveQualityTier("auto", null)).toBe("high");
    expect(resolveQualityTier("auto", 18)).toBe("performance");
    expect(resolveQualityTier("auto", 24)).toBe("balanced");
    expect(resolveQualityTier("auto", 44.9)).toBe("balanced");
    expect(resolveQualityTier("auto", 45)).toBe("high");
    expect(resolveQualityTier("auto", 120)).toBe("high");
  });

  it("honors an explicit manual quality preference regardless of FPS", () => {
    expect(resolveQualityTier("high", 10)).toBe("high");
    expect(resolveQualityTier("balanced", 120)).toBe("balanced");
    expect(resolveQualityTier("performance", 120)).toBe("performance");
  });

  it("adjusts DPR, shadows and PiP per tier", () => {
    expect(dprRangeFor("high")).toEqual([1, 2]);
    expect(dprRangeFor("balanced")).toEqual([1, 1.5]);
    expect(dprRangeFor("performance")).toEqual([1, 1]);
    expect(shadowsEnabledFor("high", false)).toBe(true);
    expect(shadowsEnabledFor("balanced", false)).toBe(true);
    expect(shadowsEnabledFor("performance", false)).toBe(false);
    expect(shadowsEnabledFor("high", true)).toBe(false);

    expect(pipVisibleFor("high", true, true, true)).toBe(true);
    expect(pipVisibleFor("performance", true, true, true)).toBe(false);
    expect(pipVisibleFor("high", false, true, true)).toBe(false);
    expect(pipVisibleFor("high", true, false, true)).toBe(false);
    expect(pipVisibleFor("high", true, true, false)).toBe(false);
  });

  it("labels auto tiers as Auto with the resolved tier", () => {
    expect(qualityTierLabel("auto", "balanced")).toBe("Auto · balanced");
    expect(qualityTierLabel("performance", "performance")).toBe("performance");
  });
});
