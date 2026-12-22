import type { QualityPreference, QualityTier } from "../types";

export const AUTO_QUALITY_FALLBACK: QualityTier = "high";

export function resolveQualityTier(
  preference: QualityPreference,
  fps: number | null,
): QualityTier {
  if (preference !== "auto") return preference;
  if (fps === null || !Number.isFinite(fps)) return AUTO_QUALITY_FALLBACK;
  if (fps < 24) return "performance";
  if (fps < 45) return "balanced";
  return "high";
}

export function qualityTierLabel(preference: QualityPreference, tier: QualityTier): string {
  return preference === "auto" ? `Auto · ${tier}` : tier;
}

export function pipVisibleFor(
  tier: QualityTier,
  enabled: boolean,
  hasSession: boolean,
  hasTelemetry: boolean,
): boolean {
  return enabled && tier !== "performance" && hasSession && hasTelemetry;
}

export function shadowsEnabledFor(tier: QualityTier, simplified: boolean): boolean {
  return !simplified && tier !== "performance";
}

export function dprRangeFor(tier: QualityTier): [number, number] {
  if (tier === "high") return [1, 2];
  if (tier === "balanced") return [1, 1.5];
  return [1, 1];
}
