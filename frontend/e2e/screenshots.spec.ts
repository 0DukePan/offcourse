import { fileURLToPath } from "node:url";
import path from "node:path";
import { expect, test, type Page } from "@playwright/test";
import {
  deleteSession,
  gotoApp,
  setSpeed,
  startSimulation,
  waitForCompleted,
} from "./helpers";

const docsDir = fileURLToPath(new URL("../../docs/", import.meta.url));

async function renderCompletedMission(page: Page): Promise<string> {
  await gotoApp(page);
  const snapshot = await startSimulation(page, {
    missionKind: "orbit",
    anomalyKind: "gps_spoofing",
    seed: 20261220,
  });
  await expect(page.getByTestId("scene-ready")).toContainText("4 rotor nodes", {
    timeout: 20_000,
  });
  await setSpeed(page, 8);
  await waitForCompleted(page);
  const span = page
    .locator("[data-testid^=timeline-span-]")
    .filter({ hasText: "GPS SPOOFING" });
  await expect(span).toHaveCount(1);
  await span.click();
  await expect(
    page.getByTestId("anomaly-cue").filter({ hasText: "GPS↔physical offset" }).first(),
  ).toBeVisible();
  await expect(page.getByTestId("truth-marker-label")).toBeVisible();
  await page.waitForTimeout(1400);
  return snapshot.session_id;
}

test("captures the primary 1920x1080 platform screenshot", async ({ page }) => {
  await page.setViewportSize({ width: 1920, height: 1080 });
  const sid = await renderCompletedMission(page);
  await page.screenshot({ path: path.join(docsDir, "web-app.png") });
  await page.getByTestId("inspector").scrollIntoViewIfNeeded();
  await page.waitForTimeout(500);
  await page.screenshot({ path: path.join(docsDir, "web-app-anomaly.png") });
  await deleteSession(page, sid);
});

test("captures the 1440x900 screenshot", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  const sid = await renderCompletedMission(page);
  await page.screenshot({ path: path.join(docsDir, "web-app-1440x900.png") });
  await deleteSession(page, sid);
});

test("captures the 1024x768 screenshot", async ({ page }) => {
  await page.setViewportSize({ width: 1024, height: 768 });
  const sid = await renderCompletedMission(page);
  await page.screenshot({ path: path.join(docsDir, "web-app-1024x768.png") });
  await deleteSession(page, sid);
});
