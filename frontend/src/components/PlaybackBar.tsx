import type { ControlAction } from "../types";
import type { MissionState as ReducerMissionState } from "../state/missionReducer";
import { fmtDuration } from "../utils/format";

interface PlaybackBarProps {
  state: ReducerMissionState;
  onControl: (action: ControlAction, extra?: { tick?: number; t_s?: number; speed?: number }) => Promise<unknown>;
  pending?: string | null;
}

const SPEEDS = [0.25, 0.5, 1, 2, 4, 8];

export default function PlaybackBar({ state, onControl, pending }: PlaybackBarProps) {
  const sessionId = state.sessionId;
  const running = state.status === "running";
  const paused = state.status === "paused";
  const completed = state.status === "completed";
  const disabled = !sessionId || state.status === "stopped" || state.status === "error";
  const progressPct = state.durationS > 0 ? Math.max(0, Math.min(100, (state.tS / state.durationS) * 100)) : 0;
  const tickDisplay = state.tick >= 0 ? state.tick + 1 : 0;

  const togglePlayback = () => {
    if (!sessionId) return;
    if (running) void onControl("pause");
    else if (paused) void onControl("resume");
  };

  return (
    <div className="playback-bar" data-testid="playback-bar">
      <div className="playback-buttons">
        <button
          type="button"
          className="btn primary"
          data-testid="playback-toggle"
          disabled={disabled || completed}
          onClick={togglePlayback}
          title={running ? "Pause playback (Space)" : "Resume playback (Space)"}
        >
          {running ? "❚❚ PAUSE" : completed ? "■ COMPLETE" : "▶ RESUME"}
        </button>
        <button
          type="button"
          className="btn"
          data-testid="playback-restart"
          disabled={disabled}
          onClick={() => void onControl("restart")}
          title="Restart mission from tick 0 (R)"
        >
          ↺ RESTART
        </button>
        <label className="playback-field">
          <span>SPEED</span>
          <select
            data-testid="speed-select"
            aria-label="Playback speed"
            value={state.speed}
            disabled={disabled || completed}
            onChange={(event) => void onControl("speed", { speed: Number(event.target.value) })}
          >
            {SPEEDS.map((speed) => (
              <option key={speed} value={speed}>
                {speed}×{speed < 1 ? " slow-mo" : ""}
              </option>
            ))}
          </select>
        </label>
        <div className="playback-status">
          <span className={`status-pill status-${state.status}`} data-testid="playback-status">
            {pending ? `${pending.toUpperCase()}…` : state.status.toUpperCase()}
          </span>
          <span className="mono muted" data-testid="playback-time">
            {fmtDuration(state.tS)} / {fmtDuration(state.durationS)}
          </span>
          <span className="mono muted">
            tick {tickDisplay}/{state.tickCount}
          </span>
        </div>
      </div>
      <div className="playback-progress" aria-hidden="true">
        <div className="playback-progress-fill" style={{ width: `${progressPct}%` }} />
      </div>
    </div>
  );
}
