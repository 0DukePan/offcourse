import { describe, expect, it } from "vitest";
import type {
  ControlMessage,
  ErrorMessage,
  MissionCompleteMessage,
  PredictionEvent,
  PredictionMessage,
  SessionSnapshot,
  SnapshotMessage,
  SnapshotMessage as ResetMessage,
  TelemetryEntry,
  TelemetryMessage,
  WsMessage,
} from "../types";
import {
  baseMetrics,
  makeEntry,
  makeMissionState,
  makePrediction,
  makeSnapshot,
  makeSpan,
  makeSummary,
} from "../test/fixtures";
import { spanKey } from "../utils/format";
import { initialMissionState, missionReducer, type MissionState } from "./missionReducer";

function snapshotMessage(
  snapshot: SessionSnapshot = makeSnapshot(),
  seq: number = snapshot.last_seq,
  generation: number = snapshot.generation,
): SnapshotMessage {
  return { type: "snapshot", seq, generation, session_id: snapshot.session_id, data: snapshot };
}

function resetMessage(
  snapshot: SessionSnapshot,
  seq: number,
  generation: number,
): ResetMessage {
  return { type: "session_reset", seq, generation, session_id: snapshot.session_id, data: snapshot };
}

function telemetryMessage(entry: TelemetryEntry, seq: number, generation = 1): TelemetryMessage {
  return { type: "telemetry", seq, generation, session_id: "abc123", data: entry };
}

function predictionMessage(
  prediction: PredictionEvent,
  seq: number,
  generation = 1,
  spans = [makeSpan()],
): PredictionMessage {
  return {
    type: "prediction",
    seq,
    generation,
    session_id: "abc123",
    data: {
      prediction,
      spans,
      model_spans: { supervised: spans },
      model_metrics: { supervised: baseMetrics },
      event_metrics: baseMetrics,
    },
  };
}

function apply(state: MissionState, message: WsMessage): MissionState {
  return missionReducer(state, { type: "ws", message });
}

describe("mission reducer protocol dedupe", () => {
  it("applies the initial snapshot and marks the stream open", () => {
    const snapshot = makeSnapshot({ last_seq: 5, generation: 2 });
    const state = apply(initialMissionState(), snapshotMessage(snapshot, 5, 2));
    expect(state.sessionId).toBe("abc123");
    expect(state.generation).toBe(2);
    expect(state.lastSeq).toBe(5);
    expect(state.connection).toBe("open");
    expect(state.telemetryHistory).toHaveLength(1);
    expect(state.currentEntry?.tick).toBe(0);
  });

  it("applies increasing telemetry seq and ignores duplicates or out-of-order messages", () => {
    let state = makeMissionState();
    const next = makeEntry(1, { t_s: 0.2 });
    state = apply(state, telemetryMessage(next, 2));
    expect(state.currentEntry?.tick).toBe(1);
    expect(state.lastSeq).toBe(2);
    expect(state.telemetryHistory.map((entry) => entry.tick)).toEqual([0, 1]);

    const duplicate = apply(state, telemetryMessage(makeEntry(2, { t_s: 0.4 }), 2));
    expect(duplicate).toBe(state);

    const outOfOrder = apply(state, telemetryMessage(makeEntry(2, { t_s: 0.4 }), 1));
    expect(outOfOrder).toBe(state);

    const staleGeneration = apply(state, telemetryMessage(makeEntry(2, { t_s: 0.4 }), 3, 0));
    expect(staleGeneration).toBe(state);

    const wrongSession = apply(state, {
      ...telemetryMessage(makeEntry(2, { t_s: 0.4 }), 3),
      session_id: "other",
    });
    expect(wrongSession).toBe(state);
  });

  it("advances seq while defensively ignoring a duplicate tick", () => {
    const state = makeMissionState();
    const duplicateTick = apply(state, telemetryMessage(makeEntry(0), 2));
    expect(duplicateTick.lastSeq).toBe(2);
    expect(duplicateTick.telemetryHistory.map((entry) => entry.tick)).toEqual([0]);
  });

  it("dedupes predictions by tick while still updating spans and metrics", () => {
    let state = makeMissionState();
    const prediction = makePrediction();
    state = apply(state, predictionMessage(prediction, 2));
    expect(state.predictions).toHaveLength(1);
    expect(state.spans).toHaveLength(1);

    const duplicate = apply(state, predictionMessage(prediction, 3, 1, []));
    expect(duplicate.lastSeq).toBe(3);
    expect(duplicate.predictions).toHaveLength(1);
    expect(duplicate.spans).toHaveLength(0);
  });

  it("caps client telemetry and prediction buffers", () => {
    let state = makeMissionState({
      telemetry_history: [makeEntry(0)],
      predictions: [],
      telemetry_buffer_limits: { max_telemetry_history: 2, max_predictions: 1 },
    });
    state = apply(state, telemetryMessage(makeEntry(1), 2));
    state = apply(state, telemetryMessage(makeEntry(2), 3));
    expect(state.telemetryHistory.map((entry) => entry.tick)).toEqual([1, 2]);

    const p1 = { ...makePrediction(), tick: 10 };
    const p2 = { ...makePrediction(), tick: 20 };
    state = apply(state, predictionMessage(p1, 4, 1, []));
    state = apply(state, predictionMessage(p2, 5, 1, []));
    expect(state.predictions.map((prediction) => prediction.tick)).toEqual([20]);
  });

  it("applies control updates, completion and errors", () => {
    let state = makeMissionState();
    const control: ControlMessage = {
      type: "control",
      seq: 2,
      generation: 1,
      session_id: "abc123",
      data: {
        status: "paused",
        paused: true,
        speed: 0.5,
        threshold: 0.5,
        tick: 0,
        tick_count: 164,
        generation: 1,
        summary_available: false,
      },
    };
    state = apply(state, control);
    expect(state.status).toBe("paused");
    expect(state.paused).toBe(true);
    expect(state.speed).toBe(0.5);

    const summary = makeSummary();
    const complete: MissionCompleteMessage = {
      type: "mission_complete",
      seq: 3,
      generation: 1,
      session_id: "abc123",
      data: {
        summary,
        spans: [makeSpan()],
        model_spans: { supervised: [makeSpan()] },
        model_metrics: { supervised: baseMetrics },
        event_metrics: baseMetrics,
        truth: summary.truth,
        truth_known: true,
      },
    };
    state = apply(state, complete);
    expect(state.status).toBe("completed");
    expect(state.summary).toBe(summary);

    const error: ErrorMessage = {
      type: "error",
      seq: 4,
      generation: 1,
      session_id: "abc123",
      data: { code: "session_error", message: "detector failed" },
    };
    state = apply(state, error);
    expect(state.lastError).toBe("detector failed");
    expect(state.status).toBe("error");
    expect(missionReducer(state, { type: "clear_error" }).lastError).toBeNull();
  });

  it("atomically replaces state on session_reset and ignores old-generation noise", () => {
    let state = makeMissionState({ last_seq: 8, generation: 1 });
    const resetSnapshot = makeSnapshot({
      tick: 40,
      t_s: 8,
      last_seq: 1,
      generation: 2,
      telemetry_history: [makeEntry(39, { t_s: 7.8 }), makeEntry(40, { t_s: 8 })],
      current_telemetry: makeEntry(40, { t_s: 8 }),
      spans: [],
      predictions: [],
      status: "paused",
    });
    const reset = resetMessage(resetSnapshot, 20, 2);
    state = apply(state, reset);
    expect(state.generation).toBe(2);
    expect(state.lastSeq).toBe(20);
    expect(state.tick).toBe(40);
    expect(state.telemetryHistory.map((entry) => entry.tick)).toEqual([39, 40]);
    expect(state.status).toBe("paused");

    // Old-generation messages arriving late must not mutate reset state.
    const stale = apply(state, telemetryMessage(makeEntry(41, { t_s: 8.2 }), 21, 1));
    expect(stale).toBe(state);
    const newer = apply(state, telemetryMessage(makeEntry(41, { t_s: 8.2 }), 21, 2));
    expect(newer.tick).toBe(41);
  });

  it("reconnect snapshot is atomic and preserves a valid selected span", () => {
    const span = makeSpan();
    let state = makeMissionState({ spans: [span] });
    state = missionReducer(state, { type: "select_span", key: spanKey(span) });
    expect(state.selectedSpanKey).toBe(spanKey(span));

    const reconnect = makeSnapshot({
      last_seq: 12,
      generation: 1,
      spans: [span],
      telemetry_history: [makeEntry(0), makeEntry(1)],
      current_telemetry: makeEntry(1),
    });
    const reconnected = apply(state, snapshotMessage(reconnect, 12, 1));
    expect(reconnected.lastSeq).toBe(12);
    expect(reconnected.telemetryHistory).toHaveLength(2);
    expect(reconnected.selectedSpanKey).toBe(spanKey(span));

    const reconnectWithoutSpan = makeSnapshot({
      last_seq: 13,
      generation: 1,
      spans: [],
      telemetry_history: [makeEntry(0), makeEntry(1)],
      current_telemetry: makeEntry(1),
    });
    const cleared = apply(reconnected, snapshotMessage(reconnectWithoutSpan, 13, 1));
    expect(cleared.selectedSpanKey).toBeNull();
  });

  it("accepts REST snapshots only when they are newer", () => {
    const state = makeMissionState({ last_seq: 10, generation: 3 });
    const olderGeneration = makeSnapshot({ last_seq: 11, generation: 2 });
    expect(missionReducer(state, { type: "rest_snapshot", snapshot: olderGeneration })).toBe(state);

    const olderSeq = makeSnapshot({ last_seq: 9, generation: 3 });
    expect(missionReducer(state, { type: "rest_snapshot", snapshot: olderSeq })).toBe(state);

    const newerSeq = makeSnapshot({ last_seq: 12, generation: 3, tick: 7 });
    const updated = missionReducer(state, { type: "rest_snapshot", snapshot: newerSeq });
    expect(updated.lastSeq).toBe(12);
    expect(updated.tick).toBe(7);

    const detach = missionReducer(updated, { type: "detach" });
    expect(detach.sessionId).toBeNull();
    expect(detach.lastSeq).toBe(0);
  });
});
