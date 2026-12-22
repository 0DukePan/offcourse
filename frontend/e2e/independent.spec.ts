import { expect, test } from "@playwright/test";
import {
  apiSnapshot,
  deleteSession,
  gotoApp,
  setSpeed,
  startSession,
  waitForCompleted,
} from "./helpers";

test("independent cross-source simulator session is labeled separately and completes with truth metrics", async ({
  page,
}) => {
  await gotoApp(page);
  const snapshot = await startSession(page, async () => {
    await page.getByTestId("source-independent").click();
    await page.getByTestId("shape-select").selectOption("spiral");
    await page.getByTestId("anomaly-kind-select").selectOption("compass_fault");
    await page.getByTestId("seed-input").fill("20");
  });
  const sid = snapshot.session_id;
  expect(snapshot.source).toBe("independent");
  expect(snapshot.source_mode).toBe("precomputed_independent_playback");
  expect(snapshot.has_physical_truth).toBe(true);
  expect(snapshot.truth?.origin).toBe("alternate_simulator_ground_truth");
  expect(snapshot.truth?.engine).toBe("alt_pure_pursuit_v1");

  await expect(page.getByTestId("source-mode-badge")).toContainText(
    "INDEPENDENT SIMULATOR PLAYBACK · inference online",
  );
  await expect(page.getByTestId("source-mode-badge")).not.toContainText(/LIVE TELEMETRY/i);
  await expect(page.getByTestId("pose-source")).toContainText("simulator physical truth");
  await expect(page.getByTestId("mission-panel")).toContainText(
    "Independent cross-source simulator alt_pure_pursuit_v1",
  );
  await expect(page.getByTestId("mission-panel")).toContainText("not PX4/Gazebo");
  await expect(page.getByTestId("scene-ready")).toContainText("4 rotor nodes", {
    timeout: 20_000,
  });

  await setSpeed(page, 8);
  await waitForCompleted(page);

  const complete = await apiSnapshot(page, sid);
  expect(complete.status).toBe("completed");
  expect(complete.summary?.model_metrics.supervised.available).toBe(true);
  expect(complete.summary?.model_metrics.supervised.truth_events).toBe(1);
  expect(complete.telemetry_history.every((entry) => entry.sim_truth_position !== null)).toBe(true);
  expect(
    complete.telemetry_history.every(
      (entry) => entry.navigation.simulator_truth?.available === true,
    ),
  ).toBe(true);

  await page.getByTestId("summary-open").click();
  const modal = page.getByTestId("summary-modal");
  await expect(modal).toBeVisible();
  await expect(modal).toContainText("Alternate simulator ground truth (cross-source)");
  const table = page.getByTestId("summary-model-metrics");
  await expect(table.locator("tbody tr td:nth-child(2)")).toHaveText([
    "computed",
    "computed",
    "computed",
    "computed",
  ]);
  await expect(page.getByTestId("export-json")).toHaveAttribute(
    "href",
    `/api/sessions/${sid}/report?format=json`,
  );
  await page.getByTestId("summary-close").click();

  await deleteSession(page, sid);
});
