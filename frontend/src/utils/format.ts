export function fmtNumber(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return "—";
  const numeric = Number(value);
  if (Math.abs(numeric - Math.round(numeric)) < 1e-9 && digits <= 2) return String(Math.round(numeric));
  return numeric.toFixed(digits);
}

export function fmtPercent(value: number | null | undefined, digits = 0): string {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return "—";
  return `${(Number(value) * 100).toFixed(digits)}%`;
}

export function fmtSigned(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return "—";
  const numeric = Number(value);
  return `${numeric >= 0 ? "+" : ""}${numeric.toFixed(digits)}`;
}

export function fmtDuration(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(Number(seconds))) return "—";
  const total = Math.max(0, Number(seconds));
  const mins = Math.floor(total / 60);
  const secs = total - mins * 60;
  return mins > 0 ? `${mins}:${secs.toFixed(1).padStart(4, "0")}` : `${secs.toFixed(1)} s`;
}

const LABELS: Record<string, string> = {
  normal: "Normal",
  gps_spoofing: "GPS spoofing",
  gps_jamming: "GPS jamming",
  wind_gust: "Wind gust",
  motor_fault: "Motor fault",
  compass_fault: "Compass fault",
  waypoint_skip: "Waypoint skip",
  isolation_forest: "Isolation Forest",
  autoencoder: "MLP autoencoder",
  temporal: "LSTM autoencoder",
  supervised: "Supervised HGB",
};

export function labelOf(value: string | null | undefined): string {
  if (!value) return "—";
  return LABELS[value] ?? value.replaceAll("_", " ");
}

export function sourceModeLabel(sourceMode: string | null | undefined): string {
  switch (sourceMode) {
    case "precomputed_simulation_playback":
      return "PRECOMPUTED SIMULATION PLAYBACK · inference online";
    case "precomputed_independent_playback":
      return "INDEPENDENT SIMULATOR PLAYBACK · inference online";
    case "recording_replay":
      return "RECORDING REPLAY · inference online";
    case "live_telemetry":
      return "LIVE TELEMETRY";
    default:
      return "NO ACTIVE SOURCE";
  }
}

export function sourceModeShort(sourceMode: string | null | undefined): string {
  switch (sourceMode) {
    case "precomputed_simulation_playback":
      return "Precomputed simulation playback";
    case "precomputed_independent_playback":
      return "Independent simulator playback";
    case "recording_replay":
      return "Recording replay";
    case "live_telemetry":
      return "Live telemetry";
    default:
      return "No source";
  }
}

export function branchLabel(branch: string): string {
  return labelOf(branch);
}

export function spanKey(span: { model?: string; label: string; start_s: number; first_detected_s: number }): string {
  return `${span.model ?? "supervised"}|${span.label}|${span.start_s.toFixed(3)}|${span.first_detected_s.toFixed(3)}`;
}

export function downsampleForDisplay<T>(items: T[], maxPoints: number): T[] {
  if (maxPoints <= 1 || items.length <= maxPoints) return items.slice();
  const result: T[] = [];
  const step = (items.length - 1) / (maxPoints - 1);
  for (let index = 0; index < maxPoints; index += 1) {
    const position = Math.round(index * step);
    result.push(items[Math.min(position, items.length - 1)]);
  }
  return result;
}

export function appendBounded<T>(items: T[], item: T, maxLength: number): T[] {
  const next = [...items, item];
  return next.length > maxLength ? next.slice(next.length - maxLength) : next;
}

export function truthOriginLabel(origin: string | null | undefined): string {
  switch (origin) {
    case "simulator_ground_truth":
      return "Simulator ground truth (simulation only)";
    case "alternate_simulator_ground_truth":
      return "Alternate simulator ground truth (cross-source)";
    case "dataset_manifest_simulation":
      return "Dataset manifest simulated truth";
    case "sidecar_label_user_provided":
      return "User-provided sidecar label";
    default:
      return origin ?? "Unknown truth origin";
  }
}
