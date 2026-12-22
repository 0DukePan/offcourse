import type { ConnectionState, WsMessage } from "../types";

export interface MissionSocketHandlers {
  onMessage: (message: WsMessage) => void;
  onStatus: (status: ConnectionState) => void;
  onProtocolError?: (message: string) => void;
}

/**
 * Reconnecting WebSocket client. Reconnect receives a fresh atomic snapshot;
 * duplicate/out-of-order events within a generation are rejected by the reducer
 * using seq/generation, so reconnects cannot double-apply telemetry or spans.
 */
export class MissionSocket {
  private ws: WebSocket | null = null;
  private closedByUser = false;
  private attempts = 0;
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private readonly url: string;
  private readonly handlers: MissionSocketHandlers;

  constructor(sessionId: string, handlers: MissionSocketHandlers) {
    const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    this.url = `${protocol}//${window.location.host}/ws/sessions/${sessionId}`;
    this.handlers = handlers;
  }

  connect(): void {
    if (this.closedByUser) return;
    this.handlers.onStatus(this.attempts === 0 ? "connecting" : "reconnecting");
    let socket: WebSocket;
    try {
      socket = new WebSocket(this.url);
    } catch {
      this.scheduleReconnect();
      return;
    }
    this.ws = socket;
    socket.onopen = () => {
      if (this.closedByUser) return;
      this.attempts = 0;
      this.handlers.onStatus("open");
    };
    socket.onmessage = (event) => {
      if (this.closedByUser) return;
      try {
        const parsed = JSON.parse(String(event.data)) as WsMessage;
        if (parsed && typeof parsed === "object" && "type" in parsed) {
          this.handlers.onMessage(parsed);
        }
      } catch {
        this.handlers.onProtocolError?.("Malformed WebSocket message ignored");
      }
    };
    socket.onerror = () => {
      // onclose follows and drives reconnect/backoff.
    };
    socket.onclose = () => {
      if (this.ws === socket) this.ws = null;
      if (this.closedByUser) {
        this.handlers.onStatus("closed");
        return;
      }
      this.scheduleReconnect();
    };
  }

  private scheduleReconnect(): void {
    if (this.closedByUser) return;
    this.attempts += 1;
    this.handlers.onStatus("reconnecting");
    const delay = Math.min(8000, 400 * 2 ** Math.min(this.attempts - 1, 5));
    if (this.reconnectTimer) clearTimeout(this.reconnectTimer);
    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = null;
      this.connect();
    }, delay);
  }

  send(payload: Record<string, unknown>): boolean {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify(payload));
      return true;
    }
    return false;
  }

  close(): void {
    this.closedByUser = true;
    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.ws) {
      this.ws.onclose = null;
      this.ws.onmessage = null;
      this.ws.onerror = null;
      this.ws.onopen = null;
      this.ws.close();
      this.ws = null;
    }
    this.handlers.onStatus("closed");
  }
}
