import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { WsMessage } from "../types";
import { MissionSocket } from "./ws";

class FakeWebSocket {
  static instances: FakeWebSocket[] = [];
  static OPEN = 1;
  static CLOSED = 3;
  readyState = 0;
  url: string;
  onopen: ((event: unknown) => void) | null = null;
  onmessage: ((event: { data: string }) => void) | null = null;
  onerror: ((event: unknown) => void) | null = null;
  onclose: ((event: unknown) => void) | null = null;
  sent: string[] = [];

  constructor(url: string) {
    this.url = url;
    FakeWebSocket.instances.push(this);
  }

  send(data: string): void {
    this.sent.push(data);
  }

  close(): void {
    this.readyState = FakeWebSocket.CLOSED;
    this.onclose?.({});
  }

  open(): void {
    this.readyState = FakeWebSocket.OPEN;
    this.onopen?.({});
  }

  drop(): void {
    this.readyState = FakeWebSocket.CLOSED;
    this.onclose?.({});
  }

  receive(payload: WsMessage | Record<string, unknown>): void {
    this.onmessage?.({ data: JSON.stringify(payload) });
  }

  receiveRaw(raw: string): void {
    this.onmessage?.({ data: raw });
  }
}

describe("MissionSocket", () => {
  beforeEach(() => {
    FakeWebSocket.instances = [];
    vi.useFakeTimers();
    vi.stubGlobal("WebSocket", FakeWebSocket);
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  it("connects, reports status, forwards parsed messages and ignores malformed payloads", () => {
    const onMessage = vi.fn();
    const onStatus = vi.fn();
    const onProtocolError = vi.fn();
    const socket = new MissionSocket("sess1", { onMessage, onStatus, onProtocolError });
    socket.connect();
    expect(onStatus).toHaveBeenLastCalledWith("connecting");
    expect(FakeWebSocket.instances).toHaveLength(1);
    const first = FakeWebSocket.instances[0];
    expect(first.url).toContain("/ws/sessions/sess1");

    first.open();
    expect(onStatus).toHaveBeenLastCalledWith("open");

    first.receive({ type: "pong" });
    expect(onMessage).toHaveBeenCalledWith({ type: "pong" });

    first.receiveRaw("{not json");
    expect(onProtocolError).toHaveBeenCalledWith(expect.stringContaining("Malformed"));

    expect(socket.send({ type: "ping" })).toBe(true);
    expect(first.sent).toEqual(['{"type":"ping"}']);

    socket.close();
    expect(onStatus).toHaveBeenLastCalledWith("closed");
    expect(socket.send({ type: "ping" })).toBe(false);
  });

  it("reconnects with exponential backoff, resets backoff after a successful open, and stops on close", () => {
    const onStatus = vi.fn();
    const socket = new MissionSocket("sess1", { onMessage: vi.fn(), onStatus });

    socket.connect();
    FakeWebSocket.instances[0].open();
    FakeWebSocket.instances[0].drop();
    expect(onStatus).toHaveBeenLastCalledWith("reconnecting");
    expect(FakeWebSocket.instances).toHaveLength(1);

    vi.advanceTimersByTime(399);
    expect(FakeWebSocket.instances).toHaveLength(1);
    vi.advanceTimersByTime(1);
    expect(FakeWebSocket.instances).toHaveLength(2);

    // Successful reopen resets attempts to zero.
    FakeWebSocket.instances[1].open();
    expect(onStatus).toHaveBeenLastCalledWith("open");
    FakeWebSocket.instances[1].drop();
    vi.advanceTimersByTime(400);
    expect(FakeWebSocket.instances).toHaveLength(3);

    // Two consecutive failures double the delay (400ms -> 800ms).
    FakeWebSocket.instances[2].drop();
    vi.advanceTimersByTime(400);
    expect(FakeWebSocket.instances).toHaveLength(3);
    vi.advanceTimersByTime(400);
    expect(FakeWebSocket.instances).toHaveLength(4);

    socket.close();
    vi.advanceTimersByTime(60_000);
    expect(FakeWebSocket.instances).toHaveLength(4);
    expect(onStatus).toHaveBeenLastCalledWith("closed");
  });
});
