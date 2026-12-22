import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { expect, test } from "@playwright/test";
import {
  deleteSession,
  gotoApp,
  setSpeed,
  startSession,
  waitForCompleted,
} from "./helpers";

const fixture = fileURLToPath(new URL("./fixtures/sample-flight.csv", import.meta.url));

test("recording upload/replay never fabricates physical truth or truth metrics", async ({
  page,
}) => {
  await gotoApp(page);
  await page.getByTestId("source-recording").click();
  await expect(page.getByTestId("source-recording")).toHaveClass(/active/);
  await expect(page.getByTestId("mission-panel")).toContainText(
    "Physical truth trajectory is unavailable",
  );

  await page.getByTestId("upload-recording-input").setInputFiles(fixture);
  await page.getByTestId("upload-recording-button").click();
  await expect(page.getByTestId("mission-panel")).toContainText(
    "Uploaded sample-flight.csv",
  );
  await expect(page.getByTestId("recording-select")).toHaveValue(/^upload\|/);
  await expect(page.getByTestId("mission-panel")).toContainText(
    "No ground truth unless a trusted sidecar label exists",
  );

  const snapshot = await startSession(page);
  expect(snapshot.source_mode).toBe("recording_replay");
  expect(snapshot.has_physical_truth).toBe(false);
  expect(snapshot.truth_known).toBe(false);
  expect(snapshot.truth).toBeNull();
  expect(snapshot.source_description).toContain("no simulator physical trajectory");
  const sid = snapshot.session_id;

  await expect(page.getByTestId("source-mode-badge")).toContainText(
    "RECORDING REPLAY · inference online",
  );
  await expect(page.getByTestId("pose-source")).toContainText(
    "physical truth unavailable for this source",
  );
  const legend = page.getByTestId("viewport-legend");
  await expect(legend).toContainText("physical truth unavailable");
  await expect(legend).not.toContainText("simulator physical truth");
  await expect(page.getByTestId("telemetry-panel")).toContainText(
    "GPS vs simulator physical truth error unavailable for this source.",
  );
  await expect(page.getByTestId("truth-marker-label")).toHaveCount(0);
  await expect(page.getByTestId("timeline-truth-band")).toHaveCount(0);

  await setSpeed(page, 8);
  await waitForCompleted(page);

  const span = page.locator("[data-testid^=timeline-span-]").first();
  await expect(span).toBeVisible();
  await span.click();
  const inspector = page.getByTestId("inspector");
  await expect(inspector.getByTestId("inspector-category")).toBeVisible();
  await expect(inspector.getByTestId("inspector-category")).not.toHaveText("—");
  await expect(inspector.getByTestId("inspector-latency")).toHaveText("unavailable");
  await expect(inspector.getByTestId("inspector-truth")).toContainText(
    "Ground truth unavailable for this telemetry source",
  );
  await expect(inspector.getByTestId("inspector-truth")).not.toContainText("Injected fault");

  // Summary metrics are explicitly unavailable rather than fabricated.
  await page.getByTestId("summary-open").click();
  const modal = page.getByTestId("summary-modal");
  await expect(modal).toBeVisible();
  const table = page.getByTestId("summary-model-metrics");
  await expect(table.locator("tbody tr")).toHaveCount(4);
  await expect(table.locator("tbody tr td:nth-child(2)")).toHaveText([
    "truth unavailable",
    "truth unavailable",
    "truth unavailable",
    "truth unavailable",
  ]);
  await expect(modal).toContainText("Ground truth is unavailable for this source");
  await expect(modal).toContainText("Ground truth unavailable for this telemetry source.");

  const [jsonDownload] = await Promise.all([
    page.waitForEvent("download"),
    page.getByTestId("export-json").click(),
  ]);
  const jsonPath = await jsonDownload.path();
  expect(jsonPath).toBeTruthy();
  const jsonReport = JSON.parse(readFileSync(jsonPath!, "utf8")) as {
    session: {
      session_id: string;
      source_mode: string;
      has_physical_truth: boolean;
      truth_known: boolean;
      truth: unknown;
    };
    summary: { model_metrics: Record<string, Record<string, unknown>> };
    event_metrics: { available: boolean; event_precision: unknown; event_recall: unknown };
    telemetry_history: Array<{ sim_truth_position: unknown; navigation: { simulator_truth: unknown } }>;
  };
  expect(jsonReport.session.session_id).toBe(sid);
  expect(jsonReport.session.source_mode).toBe("recording_replay");
  expect(jsonReport.session.has_physical_truth).toBe(false);
  expect(jsonReport.session.truth_known).toBe(false);
  expect(jsonReport.session.truth).toBeNull();
  expect(Object.keys(jsonReport.summary.model_metrics).sort()).toEqual([
    "autoencoder",
    "isolation_forest",
    "supervised",
    "temporal",
  ]);
  for (const metrics of Object.values(jsonReport.summary.model_metrics)) {
    expect(metrics.available).toBe(false);
    expect(metrics.event_precision).toBeNull();
    expect(metrics.event_recall).toBeNull();
    expect(metrics.false_positive_spans).toBeNull();
    expect(metrics.missed_events).toBeNull();
  }
  expect(jsonReport.event_metrics.available).toBe(false);
  expect(jsonReport.telemetry_history.length).toBeGreaterThan(100);
  for (const entry of jsonReport.telemetry_history) {
    expect(entry.sim_truth_position).toBeNull();
    expect(entry.navigation.simulator_truth).toBeNull();
  }

  const [htmlDownload] = await Promise.all([
    page.waitForEvent("download"),
    page.getByTestId("export-html").click(),
  ]);
  const htmlPath = await htmlDownload.path();
  expect(htmlPath).toBeTruthy();
  const htmlReport = readFileSync(htmlPath!, "utf8");
  expect(htmlReport).toContain("Ground truth unavailable for this telemetry source");
  expect(htmlReport).toContain(sid);
  expect(htmlReport).not.toMatch(/<script/i);
  expect(htmlReport).not.toMatch(/<link/i);
  expect(htmlReport).not.toMatch(/https?:\/\//i);

  await page.getByTestId("summary-close").click();
  await deleteSession(page, sid);
});
