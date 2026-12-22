import type {
  AnomalySpan,
  ConnectionState,
  ControlMessage,
  EventMetrics,
  MissionCompleteMessage,
  ModelInfo,
  NavigationMetrics,
  PredictionEvent,
  PredictionMessage,
  SessionSnapshot,
  SnapshotMessage,
  Summary,
  TelemetryEntry,
  TelemetryMessage,
  Truth,
  WsMessage,
} from "../types";
import { appendBounded, spanKey } from "../utils/format";

export const CLIENT_MAX_TELEMETRY = 5000;
export const CLIENT_MAX_PREDICTIONS = 2000;

export interface MissionState {
  sessionId: string | null;
  title: string;
  source: string | null;
  sourceMode: string | null;
  sourceDescription: string | null;
  sourceModeNote: string | null;
  metadata: Record<string, unknown>;
  model: ModelInfo | null;
  planWaypoints: number[][];
  hasPhysicalTruth: boolean;
  truth: Truth | null;
  truthKnown: boolean;
  status: string;
  paused: boolean;
  speed: number;
  threshold: number;
  tick: number;
  tickCount: number;
  tS: number;
  durationS: number;
  generation: number;
  lastSeq: number;
  connection: ConnectionState;
  telemetryHistory: TelemetryEntry[];
  predictions: PredictionEvent[];
  currentEntry: TelemetryEntry | null;
  navigation: NavigationMetrics | null;
  spans: AnomalySpan[];
  modelSpans: Record<string, AnomalySpan[]>;
  modelMetrics: Record<string, EventMetrics>;
  eventMetrics: EventMetrics | null;
  summary: Summary | null;
  lastError: string | null;
  scoreDefinitions: Record<string, string>;
  maxTelemetryHistory: number;
  maxPredictions: number;
  selectedSpanKey: string | null;
}

export type MissionAction =
  | { type: "connection"; connection: ConnectionState }
  | { type: "ws"; message: WsMessage }
  | { type: "session_init"; snapshot: SessionSnapshot }
  | { type: "rest_snapshot"; snapshot: SessionSnapshot }
  | { type: "select_span"; key: string | null }
  | { type: "clear_error" }
  | { type: "detach" };

export function initialMissionState(): MissionState {
  return {
    sessionId: null,
    title: "",
    source: null,
    sourceMode: null,
    sourceDescription: null,
    sourceModeNote: null,
    metadata: {},
    model: null,
    planWaypoints: [],
    hasPhysicalTruth: false,
    truth: null,
    truthKnown: false,
    status: "idle",
    paused: true,
    speed: 1,
    threshold: 0.5,
    tick: -1,
    tickCount: 0,
    tS: 0,
    durationS: 0,
    generation: 0,
    lastSeq: 0,
    connection: "idle",
    telemetryHistory: [],
    predictions: [],
    currentEntry: null,
    navigation: null,
    spans: [],
    modelSpans: {},
    modelMetrics: {},
    eventMetrics: null,
    summary: null,
    lastError: null,
    scoreDefinitions: {},
    maxTelemetryHistory: CLIENT_MAX_TELEMETRY,
    maxPredictions: CLIENT_MAX_PREDICTIONS,
    selectedSpanKey: null,
  };
}

function stateFromSnapshot(
  snapshot: SessionSnapshot,
  generation: number,
  lastSeq: number,
  connection: ConnectionState,
  selectedKey: string | null,
): MissionState {
  const maxTelemetry = Math.min(
    CLIENT_MAX_TELEMETRY,
    snapshot.telemetry_buffer_limits?.max_telemetry_history ?? CLIENT_MAX_TELEMETRY,
  );
  const maxPredictions = Math.min(
    CLIENT_MAX_PREDICTIONS,
    snapshot.telemetry_buffer_limits?.max_predictions ?? CLIENT_MAX_PREDICTIONS,
  );
  const history = snapshot.telemetry_history.slice(-maxTelemetry);
  const predictions = snapshot.predictions.slice(-maxPredictions);
  const spans = snapshot.spans ?? [];
  const spanKeys = new Set(spans.map((span) => spanKey(span)));
  const keptSelection = selectedKey && spanKeys.has(selectedKey) ? selectedKey : null;
  return {
    sessionId: snapshot.session_id,
    title: snapshot.title,
    source: snapshot.source,
    sourceMode: snapshot.source_mode,
    sourceDescription: snapshot.source_description,
    sourceModeNote: snapshot.source_mode_note,
    metadata: snapshot.metadata ?? {},
    model: snapshot.model,
    planWaypoints: snapshot.plan_waypoints ?? [],
    hasPhysicalTruth: snapshot.has_physical_truth,
    truth: snapshot.truth,
    truthKnown: snapshot.truth_known,
    status: snapshot.status,
    paused: snapshot.paused,
    speed: snapshot.speed,
    threshold: snapshot.threshold,
    tick: snapshot.tick,
    tickCount: snapshot.tick_count,
    tS: snapshot.t_s,
    durationS: snapshot.duration_s,
    generation,
    lastSeq,
    connection,
    telemetryHistory: history,
    predictions,
    currentEntry: snapshot.current_telemetry ?? history[history.length - 1] ?? null,
    navigation: snapshot.navigation ?? snapshot.current_telemetry?.navigation ?? null,
    spans,
    modelSpans: snapshot.model_spans ?? {},
    modelMetrics: snapshot.model_metrics ?? {},
    eventMetrics: snapshot.event_metrics,
    summary: snapshot.summary,
    lastError: snapshot.last_error,
    scoreDefinitions: snapshot.score_definitions ?? {},
    maxTelemetryHistory: maxTelemetry,
    maxPredictions,
    selectedSpanKey: keptSelection,
  };
}

function applyIncremental(state: MissionState, message: WsMessage): MissionState {
  if (
    message.type === "pong" ||
    message.type === "snapshot" ||
    message.type === "session_reset"
  ) {
    return state;
  }
  if (message.session_id !== state.sessionId) return state;
  if (message.generation !== state.generation) return state;
  if (message.seq <= state.lastSeq) return state;
  const base = { ...state, lastSeq: message.seq };

  if (message.type === "telemetry") {
    const msg = message as TelemetryMessage;
    const entry = msg.data;
    const lastTick = state.currentEntry?.tick ?? (state.telemetryHistory.length ? state.telemetryHistory[state.telemetryHistory.length - 1].tick : -1);
    if (entry.tick <= lastTick) return base; // duplicate tick (defensive)
    const history = appendBounded(state.telemetryHistory, entry, state.maxTelemetryHistory);
    return {
      ...base,
      telemetryHistory: history,
      currentEntry: entry,
      navigation: entry.navigation,
      tick: entry.tick,
      tS: entry.t_s,
    };
  }
  if (message.type === "prediction") {
    const msg = message as PredictionMessage;
    const prediction = msg.data.prediction;
    const already = state.predictions.some((item) => item.tick === prediction.tick);
    const predictions = already
      ? state.predictions
      : appendBounded(state.predictions, prediction, state.maxPredictions);
    const spanKeys = new Set(msg.data.spans.map((span) => spanKey(span)));
    const selected = state.selectedSpanKey && spanKeys.has(state.selectedSpanKey) ? state.selectedSpanKey : null;
    return {
      ...base,
      predictions,
      spans: msg.data.spans,
      modelSpans: msg.data.model_spans,
      modelMetrics: msg.data.model_metrics,
      eventMetrics: msg.data.event_metrics,
      selectedSpanKey: selected,
    };
  }
  if (message.type === "control") {
    const msg = message as ControlMessage;
    return {
      ...base,
      status: msg.data.status,
      paused: msg.data.paused,
      speed: msg.data.speed,
      threshold: msg.data.threshold,
      tick: msg.data.tick,
    };
  }
  if (message.type === "mission_complete") {
    const msg = message as MissionCompleteMessage;
    return {
      ...base,
      summary: msg.data.summary,
      spans: msg.data.spans,
      modelSpans: msg.data.model_spans,
      modelMetrics: msg.data.model_metrics,
      eventMetrics: msg.data.event_metrics,
      truth: msg.data.truth,
      truthKnown: msg.data.truth_known,
      status: "completed",
      paused: false,
    };
  }
  if (message.type === "error") {
    return {
      ...base,
      lastError: message.data.message,
      status: message.data.code === "session_error" ? "error" : state.status,
    };
  }
  return base;
}

export function missionReducer(state: MissionState, action: MissionAction): MissionState {
  switch (action.type) {
    case "connection":
      return { ...state, connection: action.connection };
    case "detach":
      return initialMissionState();
    case "clear_error":
      return { ...state, lastError: null };
    case "select_span":
      return { ...state, selectedSpanKey: action.key };
    case "session_init": {
      const snapshot = action.snapshot;
      return stateFromSnapshot(
        snapshot,
        snapshot.generation,
        snapshot.last_seq,
        "connecting",
        null,
      );
    }
    case "rest_snapshot": {
      const snapshot = action.snapshot;
      if (state.sessionId && snapshot.session_id !== state.sessionId) return state;
      const newerGeneration = snapshot.generation > state.generation;
      const sameGeneration = snapshot.generation === state.generation;
      if (!newerGeneration && !(sameGeneration && snapshot.last_seq >= state.lastSeq)) {
        return state;
      }
      return stateFromSnapshot(
        snapshot,
        snapshot.generation,
        snapshot.last_seq,
        state.connection,
        state.selectedSpanKey,
      );
    }
    case "ws": {
      const message = action.message;
      if (message.type === "pong") return state;
      if (message.type === "snapshot" || message.type === "session_reset") {
        const msg = message as SnapshotMessage;
        if (state.sessionId && msg.session_id !== state.sessionId) return state;
        return stateFromSnapshot(
          msg.data,
          msg.generation,
          msg.seq,
          state.connection === "idle" ? "open" : state.connection,
          state.selectedSpanKey,
        );
      }
      return applyIncremental(state, message);
    }
    default:
      return state;
  }
}
