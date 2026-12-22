import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import AnomalyInspector from "./AnomalyInspector";
import Header from "./Header";
import MissionPanel from "./MissionPanel";
import ModelComparison from "./ModelComparison";
import PlaybackBar from "./PlaybackBar";
import SummaryExport from "./SummaryExport";
import TelemetryPanel from "./TelemetryPanel";
import type { MetaPayload, PredictionEvent } from "../types";
import { initialMissionState } from "../state/missionReducer";
import {
  baseMetrics,
  baseNav,
  makeEntry,
  makeMissionState,
  makePrediction,
  makeRow,
  makeSpan,
  makeSummary,
  modelInfo,
  truthGps,
  unavailableMetrics,
} from "../test/fixtures";

const meta: MetaPayload = {
  version: "0.3.0",
  mission_kinds: ["orbit", "corridor"],
  anomaly_kinds: ["gps_spoofing"],
  alt_shapes: ["spiral"],
  alt_source: "alt_pure_pursuit_v1",
  default_seed: 20261220,
  normal_label: "normal",
  source_modes: {},
  score_definitions: {},
  live_telemetry_available: false,
  live_telemetry_note: "No genuinely live external telemetry adapter is connected.",
};

describe("TelemetryPanel terminology and honesty", () => {
  it("labels motors as normalized output and separates measured vs simulation-only values", () => {
    const state = makeMissionState({
      telemetry_history: [makeEntry(0)],
      current_telemetry: makeEntry(0),
      predictions: [makePrediction()],
      navigation: baseNav,
    });
    render(<TelemetryPanel state={state} />);

    expect(screen.getByText("MEASURED TELEMETRY")).toBeInTheDocument();
    expect(screen.queryByText("LIVE TELEMETRY")).not.toBeInTheDocument();
    expect(screen.getByText(/MOTOR OUTPUT · NORMALIZED 0–1 \(NOT RPM\)/)).toBeInTheDocument();
    expect(screen.getByText(/no RPM sensor data is available/i)).toBeInTheDocument();
    expect(screen.getByTestId("telemetry-altitude")).toHaveTextContent("42 m");
    expect(screen.getByTestId("telemetry-speed")).toHaveTextContent("10.20 m/s");
    expect(screen.getByTestId("telemetry-gps")).toHaveTextContent("12 sats · HDOP 1.04");
    expect(screen.getByTestId("telemetry-altitude-error")).toHaveTextContent("+0.40 m");
    expect(screen.getByTestId("telemetry-heading-error")).toHaveTextContent("-4.20°");
    expect(screen.getByTestId("telemetry-sim-gps-error")).toHaveTextContent("SIMULATION-ONLY");
    expect(screen.getByTestId("telemetry-sim-gps-error")).toHaveTextContent("Never used by inference");
    expect(screen.getByText(/Confidence ≠ calibrated probability/)).toBeInTheDocument();
    expect(screen.getByText(/raw indicators, not formal uncertainty intervals/)).toBeInTheDocument();
  });

  it("shows explicit unavailable placeholders for missing telemetry and physical truth", () => {
    const state = makeMissionState({
      telemetry_history: [],
      current_telemetry: null,
      navigation: null,
      predictions: [],
      has_physical_truth: false,
    });
    render(<TelemetryPanel state={state} />);
    expect(screen.getByTestId("telemetry-altitude")).toHaveTextContent("—");
    expect(screen.getByTestId("telemetry-gps")).toHaveTextContent("—");
    expect(screen.getByText(/GPS vs simulator physical truth error unavailable/)).toBeInTheDocument();
    expect(screen.getByText("awaiting telemetry")).toBeInTheDocument();
  });
});

describe("ModelComparison", () => {
  it("shows every available branch with distinct score, threshold and verdict semantics", () => {
    const state = makeMissionState({ predictions: [makePrediction()] });
    render(<ModelComparison state={state} />);

    expect(screen.getByTestId("model-agreement")).toHaveTextContent("3/4 flags");
    expect(screen.getByTestId("model-row-supervised")).toHaveTextContent("Supervised HGB");
    expect(screen.getByTestId("model-row-isolation_forest")).toHaveTextContent("Isolation Forest");
    expect(screen.getByTestId("model-row-autoencoder")).toHaveTextContent("MLP autoencoder");
    expect(screen.getByTestId("model-row-temporal")).toHaveTextContent("LSTM autoencoder");
    expect(screen.getByTestId("model-verdict-supervised")).toHaveTextContent("DETECTED · GPS spoofing");
    expect(screen.getByTestId("model-verdict-autoencoder")).toHaveTextContent("FLAGGED");
    expect(screen.getByTestId("model-verdict-isolation_forest")).toHaveTextContent("clear");
    expect(screen.getByTitle(/1 - P\(normal\) from supervised classifier; uncalibrated/)).toBeInTheDocument();
    expect(screen.getByTitle(/Maximum class probability; uncalibrated confidence/)).toBeInTheDocument();
    expect(screen.getAllByTitle(/anomaly_score \/ threshold; not a probability/)).toHaveLength(3);
    expect(screen.getByText(/Operational severity shown in the inspector is a heuristic/)).toBeInTheDocument();
  });

  it("adapts when a bundle lacks optional branches", () => {
    const prediction = JSON.parse(JSON.stringify(makePrediction())) as PredictionEvent;
    delete prediction.detectors.autoencoder;
    delete prediction.detectors.temporal;
    const state = makeMissionState({ predictions: [prediction] });
    render(<ModelComparison state={state} />);

    expect(screen.getByTestId("model-row-supervised")).toBeInTheDocument();
    expect(screen.getByTestId("model-row-isolation_forest")).toBeInTheDocument();
    expect(screen.queryByTestId("model-row-autoencoder")).not.toBeInTheDocument();
    expect(screen.queryByTestId("model-row-temporal")).not.toBeInTheDocument();
    expect(screen.getByTestId("model-agreement")).toHaveTextContent("1/2 flags");
  });

  it("explains that no window is scored before the first full window arrives", () => {
    render(<ModelComparison state={makeMissionState({ predictions: [] })} />);
    expect(screen.getByText(/No scored window yet/)).toBeInTheDocument();
    expect(screen.getByText(/awaiting first complete 24-tick window/)).toBeInTheDocument();
  });
});

describe("AnomalyInspector", () => {
  const span = makeSpan();

  it("separates ML evidence, heuristic severity and simulated ground truth", () => {
    const state = makeMissionState({
      predictions: [makePrediction()],
      spans: [span],
      event_metrics: baseMetrics,
      truth: truthGps,
      truth_known: true,
    });
    render(<AnomalyInspector state={state} selectedSpan={span} onSelectSpan={vi.fn()} />);

    expect(screen.getByTestId("inspector-category")).toHaveTextContent("GPS spoofing");
    expect(screen.getByTestId("inspector-severity")).toHaveTextContent("SEVERITY (HEURISTIC): HIGH");
    expect(screen.getByTestId("inspector-confidence")).toHaveTextContent("0.980");
    expect(screen.getByTestId("inspector-confidence").parentElement).toHaveTextContent(
      "1 − P(normal) · uncalibrated",
    );
    expect(screen.getByTestId("inspector-latency")).toHaveTextContent("+2.94 s");
    expect(screen.getByTestId("inspector-signals")).toHaveTextContent(
      "GPS–IMU acceleration residual (mean)",
    );
    expect(screen.getByTestId("inspector-signals")).toHaveTextContent("normal μ");
    expect(screen.getByTestId("inspector-truth")).toHaveTextContent(
      "GROUND TRUTH · SEPARATE FROM ML PREDICTIONS",
    );
    expect(screen.getByTestId("inspector-truth")).toHaveTextContent(
      "Simulator ground truth (simulation only)",
    );
    expect(screen.getByTestId("inspector-truth")).toHaveTextContent("Injected fault");
    expect(screen.getByText(/Ground-truth labels\/markers are never passed/)).toBeInTheDocument();
    expect(screen.getByText(/Confidence and anomaly score are uncalibrated/)).toBeInTheDocument();
  });

  it("does not fabricate latency or truth for recordings without labels", () => {
    const state = makeMissionState({
      predictions: [makePrediction()],
      spans: [span],
      event_metrics: unavailableMetrics,
      truth: null,
      truth_known: false,
      has_physical_truth: false,
    });
    render(<AnomalyInspector state={state} selectedSpan={span} onSelectSpan={vi.fn()} />);
    expect(screen.getByTestId("inspector-latency")).toHaveTextContent("unavailable");
    expect(screen.getByTestId("inspector-truth")).toHaveTextContent(
      "Ground truth unavailable for this telemetry source",
    );
  });

  it("renders an empty state before any detection", () => {
    render(<AnomalyInspector state={makeMissionState({ spans: [], predictions: [] })} selectedSpan={null} onSelectSpan={vi.fn()} />);
    expect(screen.getByText(/No ML detection yet/)).toBeInTheDocument();
  });
});

describe("SummaryExport", () => {
  it("renders per-model metrics, keeps truth separate and links backend reports", () => {
    const summary = makeSummary({
      model_metrics: { supervised: baseMetrics, isolation_forest: unavailableMetrics },
      truth_known: true,
      truth: truthGps,
    });
    const state = makeMissionState({ summary, model_metrics: summary.model_metrics });
    const onClose = vi.fn();
    render(<SummaryExport state={state} onClose={onClose} />);

    const table = screen.getByTestId("summary-model-metrics");
    expect(within(table).getByText("Supervised HGB")).toBeInTheDocument();
    expect(within(table).getByText("Isolation Forest")).toBeInTheDocument();
    expect(within(table).getByText("truth unavailable")).toBeInTheDocument();
    expect(screen.getByTestId("export-html")).toHaveAttribute(
      "href",
      "/api/sessions/abc123/report?format=html",
    );
    expect(screen.getByTestId("export-json")).toHaveAttribute("download", "offcourse-abc123.json");
    expect(screen.getByText(/Synthetic or replayed telemetry; not real-flight validation/)).toBeInTheDocument();
    expect(screen.getByText(/Ground truth is unavailable for this source/)).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("summary-close"));
    expect(onClose).toHaveBeenCalled();
  });

  it("states when ground truth is unavailable instead of inventing accuracy", () => {
    const summary = makeSummary({
      model_metrics: { supervised: unavailableMetrics },
      truth_known: false,
      truth: null,
    });
    const state = makeMissionState({ summary, model_metrics: summary.model_metrics, truth_known: false, truth: null });
    render(<SummaryExport state={state} onClose={vi.fn()} />);
    expect(screen.getByText("Ground truth unavailable for this telemetry source.")).toBeInTheDocument();
  });

  it("explains that summary metrics populate at mission completion", () => {
    render(<SummaryExport state={makeMissionState({ summary: null })} onClose={vi.fn()} />);
    expect(screen.getByText(/Mission is still in progress/)).toBeInTheDocument();
  });
});

describe("PlaybackBar", () => {
  it("wires pause, restart and slow/fast speed controls", () => {
    const onControl = vi.fn(async () => null);
    const state = makeMissionState({
      status: "running",
      paused: false,
      speed: 1,
      tick: 10,
      t_s: 2,
      tick_count: 100,
      duration_s: 20,
    });
    render(<PlaybackBar state={state} onControl={onControl} />);

    expect(screen.getByTestId("playback-toggle")).toHaveTextContent("❚❚ PAUSE");
    fireEvent.click(screen.getByTestId("playback-toggle"));
    expect(onControl).toHaveBeenCalledWith("pause");
    fireEvent.click(screen.getByTestId("playback-restart"));
    expect(onControl).toHaveBeenCalledWith("restart");

    const select = screen.getByTestId("speed-select") as HTMLSelectElement;
    expect(Array.from(select.options).map((option) => Number(option.value))).toEqual([
      0.25, 0.5, 1, 2, 4, 8,
    ]);
    fireEvent.change(select, { target: { value: "0.25" } });
    expect(onControl).toHaveBeenCalledWith("speed", { speed: 0.25 });
    fireEvent.change(select, { target: { value: "8" } });
    expect(onControl).toHaveBeenCalledWith("speed", { speed: 8 });
    expect(screen.getByTestId("playback-status")).toHaveTextContent("RUNNING");
  });

  it("resumes when paused and disables controls when complete or idle", () => {
    const onControl = vi.fn(async () => null);
    const paused = makeMissionState({ status: "paused", paused: true });
    const { rerender } = render(<PlaybackBar state={paused} onControl={onControl} />);
    expect(screen.getByTestId("playback-toggle")).toHaveTextContent("▶ RESUME");
    fireEvent.click(screen.getByTestId("playback-toggle"));
    expect(onControl).toHaveBeenCalledWith("resume");

    const complete = makeMissionState({ status: "completed", paused: false });
    rerender(<PlaybackBar state={complete} onControl={onControl} pending="seeking" />);
    expect(screen.getByTestId("playback-status")).toHaveTextContent("SEEKING…");
    expect(screen.getByTestId("playback-toggle")).toBeDisabled();
    expect(screen.getByTestId("speed-select")).toBeDisabled();

    rerender(<PlaybackBar state={initialMissionState()} onControl={onControl} />);
    expect(screen.getByTestId("playback-toggle")).toBeDisabled();
    expect(screen.getByTestId("playback-restart")).toBeDisabled();
  });
});

describe("Header", () => {
  it("shows connection state, version and opens validation/summary modals", () => {
    const onOpenInsights = vi.fn();
    const onOpenSummary = vi.fn();
    const state = makeMissionState();
    render(
      <Header meta={meta} state={state} onOpenInsights={onOpenInsights} onOpenSummary={onOpenSummary} />,
    );
    expect(screen.getByTestId("ws-status")).toHaveTextContent("WS OPEN");
    expect(screen.getByText("v0.3.0")).toBeInTheDocument();
    expect(screen.getByTestId("summary-open")).toBeEnabled();
    fireEvent.click(screen.getByTestId("insights-open"));
    expect(onOpenInsights).toHaveBeenCalled();
    fireEvent.click(screen.getByTestId("summary-open"));
    expect(onOpenSummary).toHaveBeenCalled();
  });

  it("shows standby with summary disabled before a session exists", () => {
    render(
      <Header meta={meta} state={initialMissionState()} onOpenInsights={vi.fn()} onOpenSummary={vi.fn()} />,
    );
    expect(screen.getByTestId("ws-status")).toHaveTextContent("STANDBY");
    expect(screen.getByTestId("summary-open")).toBeDisabled();
    expect(screen.getByText("No active session")).toBeInTheDocument();
  });
});

describe("MissionPanel", () => {
  function renderPanel(overrides: Partial<Parameters<typeof MissionPanel>[0]> = {}) {
    const props: Parameters<typeof MissionPanel>[0] = {
      meta,
      models: [modelInfo],
      modelErrors: {},
      modelDetail: null,
      selectedModelId: "default",
      onModelChange: vi.fn(),
      validation: { available: false, reason: "validation artifact not found" },
      recordings: [],
      pendingAction: null,
      onStart: vi.fn(async () => null),
      onUploadRecording: vi.fn(async () => null),
      onRefreshRecordings: vi.fn(async () => undefined),
      ...overrides,
    };
    render(<MissionPanel {...props} />);
    return props;
  }

  it("disables the not-connected live adapter and labels simulation truth correctly", () => {
    renderPanel();
    const live = screen.getByTestId("live-telemetry-disabled");
    expect(live).toBeDisabled();
    expect(live).toHaveTextContent("Live telemetry · adapter not connected");
    expect(live).toHaveAttribute("title", expect.stringContaining("No genuinely live"));
    expect(screen.getByText(/PRECOMPUTED SIMULATION PLAYBACK/)).toBeInTheDocument();
    expect(screen.getByText(/not a live sensor feed/i)).toBeInTheDocument();
    expect(screen.getByText("ANOMALY INJECTION (SIMULATED TRUTH)")).toBeInTheDocument();
    expect(screen.getByTestId("validation-section")).toHaveTextContent("validation artifact not found");
    expect(screen.getByTestId("model-insights-section")).toHaveTextContent(
      "No companion model-info.json loaded",
    );
    expect(screen.getByTestId("live-telemetry-disabled")).toBeDisabled();
  });

  it("starts simulation, independent and recording sessions with honest source modes", async () => {
    const props = renderPanel();
    const start = screen.getByTestId("start-mission-button");
    fireEvent.click(start);
    await waitFor(() => expect(props.onStart).toHaveBeenCalledTimes(1));
    expect(props.onStart).toHaveBeenLastCalledWith(
      expect.objectContaining({
        source: "simulation",
        mission_kind: "orbit",
        anomaly_kind: "gps_spoofing",
        seed: 20261220,
        model_id: "default",
        autoplay: true,
      }),
    );

    fireEvent.click(screen.getByTestId("source-independent"));
    expect(screen.getByText(/UNSEEN SHAPE/)).toBeInTheDocument();
    expect(screen.getByTestId("shape-select")).toHaveValue("spiral");
    fireEvent.click(start);
    await waitFor(() => expect(props.onStart).toHaveBeenCalledTimes(2));
    expect(props.onStart).toHaveBeenLastCalledWith(
      expect.objectContaining({ source: "independent", shape: "spiral" }),
    );

    fireEvent.click(screen.getByTestId("source-recording"));
    expect(screen.getByTestId("recording-select")).toBeInTheDocument();
    expect(screen.getByText("No recordings discovered")).toBeInTheDocument();
    expect(screen.getByTestId("upload-recording-input")).toBeInTheDocument();
    fireEvent.click(start);
    await waitFor(() =>
      expect(screen.getByText("Select a recording or upload a CSV first.")).toBeInTheDocument(),
    );
    expect(props.onStart).toHaveBeenCalledTimes(2);
  });
});
