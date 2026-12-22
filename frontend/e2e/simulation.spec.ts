import { readFileSync } from "node:fs";
import { expect, test } from "@playwright/test";
import {
  apiSnapshot,
  deleteSession,
  gotoApp,
  setSpeed,
  startSimulation,
  waitForCompleted,
} from "./helpers";

test.describe("simulation playback, causal detection and reports", () => {
  test("streams telemetry, renders the digital twin and three trajectories, detects, inspects and exports", async ({
    page,
  }) => {
    const externalRequests: string[] = [];
    page.on("request", (request) => {
      const url = new URL(request.url());
      if (
        !["127.0.0.1", "localhost"].includes(url.hostname) &&
        url.protocol !== "data:" &&
        url.protocol !== "blob:"
      ) {
        externalRequests.push(request.url());
      }
    });
    await gotoApp(page);

    // The unavailable live feed is disabled and never implied to be connected.
    const liveTab = page.getByTestId("live-telemetry-disabled");
    await expect(liveTab).toBeDisabled();
    await expect(liveTab).toContainText("Live telemetry · adapter not connected");
    await expect(page.getByTestId("mission-panel")).toContainText("PRECOMPUTED SIMULATION PLAYBACK");

    const snapshot = await startSimulation(page, {
      missionKind: "orbit",
      anomalyKind: "gps_spoofing",
      seed: 20261220,
    });
    expect(snapshot.source_mode).toBe("precomputed_simulation_playback");
    expect(snapshot.has_physical_truth).toBe(true);
    expect(snapshot.truth?.origin).toBe("simulator_ground_truth");

    // Source-mode badge and trajectory semantics are explicit and distinct.
    const badge = page.getByTestId("source-mode-badge");
    await expect(badge).toContainText("PRECOMPUTED SIMULATION PLAYBACK · inference online");
    await expect(badge).not.toContainText(/LIVE TELEMETRY/i);
    await expect(page.getByTestId("pose-source")).toContainText("simulator physical truth");
    const legend = page.getByTestId("viewport-legend");
    await expect(legend).toContainText("planned route");
    await expect(legend).toContainText("simulator physical truth");
    await expect(legend).toContainText("measured GPS");
    await expect(legend).toContainText("ML-detected anomaly");
    await expect(legend).toContainText("simulated ground truth");

    // GLB digital twin loaded with four named rotor nodes.
    await expect(page.getByTestId("scene-ready")).toContainText("4 rotor nodes", {
      timeout: 20_000,
    });
    await expect(page.getByTestId("scene-ready")).toContainText("GLB digital twin");

    // HUD contains finite actual telemetry values.
    const hud = await page.getByTestId("hud-readout").innerText();
    expect(hud).toMatch(/ALT \d+(\.\d+)? m/);
    expect(hud).toMatch(/GS \d+(\.\d+)? m\/s/);
    expect(hud).toMatch(/HDG -?\d+(\.\d+)?°/);
    expect(hud).toMatch(/DEV \d+(\.\d+)? m/);
    expect(hud).not.toMatch(/NaN|undefined/);

    await setSpeed(page, 8);
    await waitForCompleted(page);

    // Per-branch comparison and charts are populated from real windows.
    await expect(page.getByTestId("model-row-supervised")).toContainText("Supervised HGB");
    await expect(page.getByTestId("model-row-isolation_forest")).toContainText("Isolation Forest");
    await expect(page.getByTestId("model-row-autoencoder")).toContainText("MLP autoencoder");
    await expect(page.getByTestId("model-row-temporal")).toContainText("LSTM autoencoder");
    await expect(page.getByTestId("model-agreement")).toContainText(/\/4 flags/);
    await expect(page.locator("[data-testid=echarts-canvas] canvas")).toHaveCount(1, {
      timeout: 10_000,
    });
    await expect(page.getByTestId("telemetry-charts")).not.toContainText("Awaiting telemetry");

    // Telemetry terminology is honest: normalized motor output, measured telemetry.
    const panel = page.getByTestId("telemetry-panel");
    await expect(panel).toContainText("MEASURED TELEMETRY");
    await expect(panel).not.toContainText(/LIVE TELEMETRY/i);
    await expect(panel).toContainText("MOTOR OUTPUT · NORMALIZED 0–1 (NOT RPM)");
    await expect(panel).toContainText("no RPM sensor data is available");
    await expect(page.getByTestId("telemetry-sim-gps-error")).toContainText("SIMULATION-ONLY");

    // Timeline has ML-detected spans and a separate simulated truth band.
    // This fixed seed yields two supervised spans (an early wind-gust false
    // positive and the true GPS-spoofing span), which also exercises FP/truth
    // separation.
    const spans = page.locator("[data-testid^=timeline-span-]");
    await expect(spans.first()).toBeVisible();
    expect(await spans.count()).toBeGreaterThanOrEqual(2);
    await expect(page.getByTestId("timeline-truth-band")).toBeVisible();
    await expect(page.getByTestId("anomaly-timeline")).toContainText(
      "TRUTH · GPS spoofing (separate)",
    );

    // Select the GPS-spoofing ML span -> inspector shows evidence, category,
    // heuristic severity, uncalibrated score/confidence and separate truth.
    const spoofSpan = spans.filter({ hasText: "GPS SPOOFING" });
    await expect(spoofSpan).toHaveCount(1);
    await spoofSpan.click();
    const inspector = page.getByTestId("inspector");
    await expect(inspector.getByTestId("inspector-category")).toContainText("GPS spoofing");
    await expect(inspector.getByTestId("inspector-severity")).toContainText(
      "SEVERITY (HEURISTIC):",
    );
    await expect(inspector).toContainText("1 − P(normal) · uncalibrated");
    await expect(inspector).toContainText("max class prob. · uncalibrated");
    await expect(inspector.getByTestId("inspector-latency")).toContainText(/\d+\.\d+ s/);
    await expect(inspector.getByTestId("inspector-signals")).toContainText("normal μ");
    const truthCard = inspector.getByTestId("inspector-truth");
    await expect(truthCard).toContainText("GROUND TRUTH · SEPARATE FROM ML PREDICTIONS");
    await expect(truthCard).toContainText("Simulator ground truth (simulation only)");
    await expect(truthCard).toContainText("Injected fault");
    await expect(truthCard).toContainText("GPS spoofing");
    await expect(truthCard).toContainText("never passed to the streaming detector");

    // Red ML markers and the amber simulated truth marker are distinct scene objects.
    const markers = page.locator("[data-testid^=anomaly-marker-]");
    await expect(markers).toHaveCount(2);
    const spoofMarker = markers.filter({ hasText: "DETECTED · GPS spoofing" });
    await expect(spoofMarker).toHaveCount(1);
    await expect(page.getByTestId("truth-marker-label")).toContainText("SIM TRUTH · GPS spoofing");

    // GPS-spoofing-specific cue derives from measured GPS vs labeled simulation truth.
    await expect(
      page.getByTestId("anomaly-cue").filter({ hasText: "GPS↔physical offset" }).first(),
    ).toBeVisible();

    // Clicking a 3D marker label selects that detection in the inspector.
    await spoofMarker.click();
    await expect(inspector).toContainText("selected ML detection");

    // Summary modal: per-model event metrics and truth separation, actual downloads.
    await page.getByTestId("summary-open").click();
    const summaryModal = page.getByTestId("summary-modal");
    await expect(summaryModal).toBeVisible();
    await expect(page.getByTestId("summary-model-metrics").locator("tbody tr")).toHaveCount(4);
    const metricsTable = page.getByTestId("summary-model-metrics");
    await expect(metricsTable).toContainText("Supervised HGB");
    await expect(metricsTable).toContainText("Isolation Forest");
    await expect(metricsTable).toContainText("MLP autoencoder");
    await expect(metricsTable).toContainText("LSTM autoencoder");
    await expect(summaryModal).toContainText("Synthetic or replayed telemetry; not real-flight validation");
    await expect(summaryModal).toContainText("GROUND TRUTH (SEPARATE)");
    await expect(summaryModal).toContainText("Simulator ground truth (simulation only)");

    const [jsonDownload] = await Promise.all([
      page.waitForEvent("download"),
      page.getByTestId("export-json").click(),
    ]);
    const jsonPath = await jsonDownload.path();
    expect(jsonPath).toBeTruthy();
    const jsonReport = JSON.parse(readFileSync(jsonPath!, "utf8")) as {
      format: string;
      session: { session_id: string; source_mode: string; truth: { origin: string } };
      summary: {
        model_metrics: Record<
          string,
          {
            available: boolean;
            matched_events?: number | null;
            false_positive_spans?: number | null;
            missed_events?: number | null;
            mean_detection_latency_s?: number | null;
          }
        >;
      };
      predictions: Array<Record<string, unknown>>;
      trajectory: Array<Record<string, unknown>>;
    };
    expect(jsonReport.format).toBe("offcourse-mission-report-v1");
    expect(jsonReport.session.session_id).toBe(snapshot.session_id);
    expect(jsonReport.session.source_mode).toBe("precomputed_simulation_playback");
    expect(jsonReport.session.truth.origin).toBe("simulator_ground_truth");
    expect(Object.keys(jsonReport.summary.model_metrics).sort()).toEqual([
      "autoencoder",
      "isolation_forest",
      "supervised",
      "temporal",
    ]);
    const supervisedMetrics = jsonReport.summary.model_metrics.supervised;
    expect(supervisedMetrics.available).toBe(true);
    expect(supervisedMetrics.matched_events).toBeGreaterThanOrEqual(1);
    expect(supervisedMetrics.false_positive_spans).toBeGreaterThanOrEqual(1);
    expect(supervisedMetrics.missed_events).toBe(0);
    expect(Number.isFinite(supervisedMetrics.mean_detection_latency_s)).toBe(true);
    for (const prediction of jsonReport.predictions) {
      expect(prediction).not.toHaveProperty("truth");
    }
    expect(jsonReport.trajectory.some((sample) => sample.truth_x_m != null)).toBe(true);
    expect(jsonReport.trajectory.some((sample) => sample.plan_x_m != null)).toBe(true);

    const [htmlDownload] = await Promise.all([
      page.waitForEvent("download"),
      page.getByTestId("export-html").click(),
    ]);
    const htmlPath = await htmlDownload.path();
    expect(htmlPath).toBeTruthy();
    const htmlReport = readFileSync(htmlPath!, "utf8");
    expect(htmlReport).toContain(snapshot.session_id);
    expect(htmlReport).toContain("simulator_ground_truth");
    expect(htmlReport.toLowerCase()).toContain("uncalibrated");
    expect(htmlReport).not.toMatch(/<script/i);
    expect(htmlReport).not.toMatch(/<link/i);
    expect(htmlReport).not.toMatch(/https?:\/\//i);
    await page.getByTestId("summary-close").click();

    // Validation and model insight artifacts load from committed files.
    await page.getByTestId("insights-open").click();
    const insights = page.getByTestId("insights-modal");
    await expect(insights).toBeVisible();
    await expect(page.getByTestId("validation-detail")).toContainText("Multi-seed evaluation");
    await expect(page.getByTestId("validation-detail")).toContainText("Leave-one-mission-family-out");
    await expect(page.getByTestId("validation-detail")).toContainText("not real-flight validation");
    await expect(page.getByTestId("model-detail")).toContainText("offcourse-model-v2");
    await expect(page.getByTestId("model-detail")).toContainText("available (normal training only)");
    await expect(page.getByTestId("model-detail")).toContainText("Artifact SHA-256");
    await page.getByTestId("insights-close").click();

    const serverState = await apiSnapshot(page, snapshot.session_id);
    expect(serverState.status).toBe("completed");
    expect(serverState.truth_known).toBe(true);
    expect(externalRequests).toEqual([]);
    await deleteSession(page, snapshot.session_id);
  });
});
