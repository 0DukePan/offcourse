import { act, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { makeEntry } from "../test/fixtures";

const echartsMocks = vi.hoisted(() => ({
  init: vi.fn(),
  setOption: vi.fn(),
  resize: vi.fn(),
  dispose: vi.fn(),
}));

vi.mock("echarts", () => ({
  init: (...args: unknown[]) => {
    echartsMocks.init(...args);
    return {
      setOption: echartsMocks.setOption,
      resize: echartsMocks.resize,
      dispose: echartsMocks.dispose,
    };
  },
}));

import TelemetryCharts from "./TelemetryCharts";

describe("TelemetryCharts", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("renders sampled telemetry into the four-panel ECharts overview", async () => {
    const history = [makeEntry(0), makeEntry(1), makeEntry(2)];
    const { unmount } = render(<TelemetryCharts history={history} durationS={30} />);

    expect(screen.getByTestId("telemetry-charts")).toHaveTextContent("3 samples");
    expect(screen.getByTestId("echarts-canvas")).toBeInTheDocument();
    expect(echartsMocks.init).toHaveBeenCalledTimes(1);

    await act(async () => {
      vi.advanceTimersByTime(120);
    });

    expect(echartsMocks.setOption).toHaveBeenCalledTimes(1);
    const option = echartsMocks.setOption.mock.calls[0][0] as {
      title: Array<{ text: string }>;
      series: Array<{ data: Array<[number, number]> }>;
    };
    expect(option.title.map((title) => title.text)).toEqual([
      "ALTITUDE (m)",
      "GROUND SPEED (m/s)",
      "BATTERY (%)",
      "GPS · SATS/HDOP",
    ]);
    expect(option.series).toHaveLength(5);
    expect(option.series.every((series) => series.data.length === 3)).toBe(true);

    unmount();
    expect(echartsMocks.dispose).toHaveBeenCalledTimes(1);
  });

  it("shows an empty-state overlay before telemetry arrives", () => {
    render(<TelemetryCharts history={[]} durationS={0} />);
    expect(screen.getByText(/Awaiting telemetry/)).toBeInTheDocument();
  });
});
