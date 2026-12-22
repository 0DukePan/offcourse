import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import Timeline from "./Timeline";
import { makeEntry, makeMissionState, makePrediction, makeSpan, truthGps } from "../test/fixtures";
import { spanKey } from "../utils/format";
import { initialMissionState } from "../state/missionReducer";

function timelineState() {
  return makeMissionState({
    tick: 10,
    t_s: 2,
    tick_count: 100,
    duration_s: 20,
    telemetry_history: [makeEntry(0), makeEntry(10)],
    predictions: [makePrediction()],
    spans: [makeSpan()],
    truth: truthGps,
    truth_known: true,
  });
}

describe("Timeline", () => {
  it("renders truth bands separately from prediction spans and score legend", () => {
    const state = timelineState();
    render(<Timeline state={state} onSelectSpan={vi.fn()} onSeek={vi.fn()} />);

    expect(screen.getByTestId("timeline-truth-band")).toBeInTheDocument();
    expect(screen.getByText(/TRUTH · GPS spoofing \(separate\)/)).toBeInTheDocument();
    expect(screen.getByText("anomaly score (uncalibrated)")).toBeInTheDocument();
    expect(screen.getByTestId("timeline-span-0")).toBeInTheDocument();
    expect(screen.getByTestId("seek-readout")).toHaveTextContent("tick 11/100");
  });

  it("seeks by exact tick from the slider and apply button", () => {
    const onSeek = vi.fn();
    const state = timelineState();
    render(<Timeline state={state} onSelectSpan={vi.fn()} onSeek={onSeek} />);

    const slider = screen.getByTestId("seek-slider");
    fireEvent.change(slider, { target: { value: "25" } });
    fireEvent.click(screen.getByTestId("seek-apply"));
    expect(onSeek).toHaveBeenLastCalledWith({ tick: 25 });
  });

  it("sends target time from timeline clicks so the backend maps t_s -> latest row", () => {
    const onSeek = vi.fn();
    const state = timelineState();
    render(<Timeline state={state} onSelectSpan={vi.fn()} onSeek={onSeek} />);

    const svg = screen.getByRole("group", { name: /Mission anomaly timeline/i });
    vi.spyOn(svg, "getBoundingClientRect").mockReturnValue({
      left: 0,
      top: 0,
      right: 1000,
      bottom: 150,
      width: 1000,
      height: 150,
      x: 0,
      y: 0,
      toJSON: () => ({}),
    } as DOMRect);

    // Plot area spans x=42..986 of the 1000-unit viewBox; x=514 is 50%.
    fireEvent.click(svg, { clientX: 514 });
    expect(onSeek).toHaveBeenLastCalledWith({ t_s: 10 });

    fireEvent.click(svg, { clientX: 0 });
    expect(onSeek).toHaveBeenLastCalledWith({ t_s: 0 });
  });

  it("selects a span without triggering a seek", () => {
    const onSeek = vi.fn();
    const onSelectSpan = vi.fn();
    const state = timelineState();
    render(<Timeline state={state} onSelectSpan={onSelectSpan} onSeek={onSeek} />);

    fireEvent.click(screen.getByTestId("timeline-span-0"));
    expect(onSelectSpan).toHaveBeenCalledWith(spanKey(makeSpan()));
    expect(onSeek).not.toHaveBeenCalled();
  });

  it("disables seeking for stopped or missing sessions", () => {
    const state = { ...timelineState(), status: "stopped" };
    const first = render(<Timeline state={state} onSelectSpan={vi.fn()} onSeek={vi.fn()} />);
    expect(screen.getByTestId("seek-slider")).toBeDisabled();
    expect(screen.getByTestId("seek-apply")).toBeDisabled();
    first.unmount();

    render(<Timeline state={initialMissionState()} onSelectSpan={vi.fn()} onSeek={vi.fn()} />);
    expect(screen.getByTestId("seek-apply")).toBeDisabled();
  });
});
