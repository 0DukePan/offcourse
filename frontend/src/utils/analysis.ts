import type {
  AnomalySpan,
  EventMetrics,
  NavigationMetrics,
  PredictionEvent,
  TelemetryEntry,
  TelemetryRow,
} from "../types";

export function findSpanPrediction(
  predictions: PredictionEvent[],
  span: AnomalySpan | null | undefined,
): PredictionEvent | null {
  if (!span) return null;
  const inside = predictions.filter(
    (prediction) =>
      prediction.window_end_s >= span.start_s - 0.01 &&
      prediction.window_start_s <= span.end_s + 0.01,
  );
  if (!inside.length) return null;
  const detected = inside.filter((prediction) => prediction.detected);
  const pool = detected.length ? detected : inside;
  return pool.reduce((best, current) =>
    current.anomaly_prob > best.anomaly_prob ? current : best,
  );
}

export function findSpanLatency(
  spanIndex: number,
  metrics: EventMetrics | null | undefined,
): number | null {
  if (!metrics || !metrics.available || !metrics.matches) return null;
  const match = metrics.matches.find((item) => Number(item.span_index) === spanIndex);
  if (!match) return null;
  const latency = Number(match.latency_s);
  return Number.isFinite(latency) ? latency : null;
}

export function entryAtTick(history: TelemetryEntry[], tick: number): TelemetryEntry | null {
  if (!history.length) return null;
  if (tick < history[0].tick) {
    if (history[0].tick - tick > 500) return null;
  }
  const direct = history.find((entry) => entry.tick === tick);
  if (direct) return direct;
  let best: TelemetryEntry | null = null;
  let bestDelta = Infinity;
  for (const entry of history) {
    const delta = Math.abs(entry.tick - tick);
    if (delta < bestDelta) {
      bestDelta = delta;
      best = entry;
    }
  }
  return best;
}

export function groundSpeed(row: TelemetryRow): number {
  return Math.hypot(row.vx_mps, row.vy_mps);
}

export function waypointProgress(row: TelemetryRow | null, planLength: number): number {
  if (!row || planLength < 2) return 0;
  return Math.max(0, Math.min(1, row.wp_index / (planLength - 1)));
}

export function gpsQualityIndicator(row: TelemetryRow | null): {
  label: string;
  tone: "ok" | "warn" | "bad" | "unknown";
  note: string;
} {
  if (!row) return { label: "—", tone: "unknown", note: "No telemetry yet" };
  const sats = row.gps_sats;
  const hdop = row.gps_hdop;
  let tone: "ok" | "warn" | "bad" = "ok";
  if (sats < 5 || hdop > 4.5) tone = "bad";
  else if (sats < 8 || hdop > 2.5) tone = "warn";
  return {
    label: `${sats.toFixed(0)} sats · HDOP ${hdop.toFixed(2)}`,
    tone,
    note: "Raw receiver quality indicator (not a calibrated position-uncertainty estimate)",
  };
}

export function navigationErrorSummary(navigation: NavigationMetrics | null): string[] {
  if (!navigation) return [];
  const items = [
    `spatial deviation ${navigation.spatial_deviation_m.toFixed(1)} m`,
    `altitude error ${navigation.altitude_error_m >= 0 ? "+" : ""}${navigation.altitude_error_m.toFixed(1)} m`,
    `heading error ${navigation.heading_error_deg >= 0 ? "+" : ""}${navigation.heading_error_deg.toFixed(1)}°`,
  ];
  return items;
}
