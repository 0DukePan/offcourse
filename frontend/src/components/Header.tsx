import type { MetaPayload } from "../types";
import type { MissionState } from "../state/missionReducer";
import { fmtDuration } from "../utils/format";

interface HeaderProps {
  meta: MetaPayload | null;
  state: MissionState;
  onOpenInsights: () => void;
  onOpenSummary: () => void;
}

function connectionLabel(connection: MissionState["connection"], hasSession: boolean): string {
  if (!hasSession) return "STANDBY";
  switch (connection) {
    case "open":
      return "WS OPEN";
    case "connecting":
      return "WS CONNECTING";
    case "reconnecting":
      return "WS RECONNECTING";
    case "closed":
      return "WS CLOSED";
    default:
      return "WS IDLE";
  }
}

export default function Header({ meta, state, onOpenInsights, onOpenSummary }: HeaderProps) {
  const hasSession = Boolean(state.sessionId);
  const statusLabel = connectionLabel(state.connection, hasSession);
  return (
    <header className="app-header">
      <div className="brand">
        <svg className="brand-mark" viewBox="0 0 32 32" aria-hidden="true">
          <rect x="1" y="1" width="30" height="30" rx="7" fill="#0a1926" stroke="#22d3ee" strokeOpacity="0.65" />
          <path d="M7 21 L16 7 L25 21" fill="none" stroke="#22d3ee" strokeWidth="1.8" />
          <path d="M11 17 L21 17" stroke="#34d399" strokeWidth="1.6" />
          <circle cx="16" cy="7" r="2.1" fill="#f59e0b" />
        </svg>
        <div className="brand-copy">
          <div className="brand-name">OFFCOURSE</div>
          <div className="brand-sub">UAV MISSION CONTROL · 3D ANOMALY PLATFORM</div>
        </div>
      </div>

      <div className="header-center">
        {hasSession ? (
          <>
            <span className="header-chip" title={state.sourceDescription ?? ""}>{state.title}</span>
            <span className="header-chip mono">
              {fmtDuration(state.tS)} / {fmtDuration(state.durationS)}
            </span>
            <span className="header-chip mono">MODEL {state.model?.id ?? "—"}</span>
          </>
        ) : (
          <span className="header-chip muted">No active session</span>
        )}
      </div>

      <div className="header-actions">
        <span className={`ws-chip ws-${hasSession ? state.connection : "idle"}`} data-testid="ws-status" title="WebSocket stream status · reconnect receives atomic snapshot and seq-deduped events">
          <i className="ws-dot" />
          {statusLabel}
        </span>
        <button type="button" className="btn compact" data-testid="insights-open" onClick={onOpenInsights}>
          VALIDATION / INSIGHTS
        </button>
        <button
          type="button"
          className="btn compact primary-outline"
          data-testid="summary-open"
          disabled={!hasSession}
          onClick={onOpenSummary}
        >
          SUMMARY / EXPORT
        </button>
        <span className="version-chip" title="offcourse web platform version">v{meta?.version ?? "—"}</span>
      </div>
    </header>
  );
}
