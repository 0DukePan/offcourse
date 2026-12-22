import { expect, type Page } from "@playwright/test";
import type { SessionSnapshot } from "../src/types";

export async function gotoApp(page: Page): Promise<void> {
  await page.goto("/");
  await expect(page.getByTestId("model-select")).toHaveValue("default");
  await expect(page.getByTestId("source-mode-badge")).toBeVisible();
}

export async function startSession(
  page: Page,
  configure?: () => Promise<void>,
): Promise<SessionSnapshot> {
  if (configure) await configure();
  const [response] = await Promise.all([
    page.waitForResponse(
      (candidate) =>
        new URL(candidate.url()).pathname === "/api/sessions" &&
        candidate.request().method() === "POST",
    ),
    page.getByTestId("start-mission-button").click(),
  ]);
  expect(response.ok()).toBeTruthy();
  const snapshot = (await response.json()) as SessionSnapshot;
  await expect(page.getByTestId("ws-status")).toHaveText("WS OPEN");
  await expect(page.getByTestId("hud-readout")).toBeVisible();
  return snapshot;
}

export async function startSimulation(
  page: Page,
  options: { missionKind?: string; anomalyKind?: string; seed?: number } = {},
): Promise<SessionSnapshot> {
  return startSession(page, async () => {
    if (options.missionKind) {
      await page.getByTestId("mission-kind-select").selectOption(options.missionKind);
    }
    if (options.anomalyKind) {
      await page.getByTestId("anomaly-kind-select").selectOption(options.anomalyKind);
    }
    if (options.seed !== undefined) {
      await page.getByTestId("seed-input").fill(String(options.seed));
    }
  });
}

export async function setSpeed(page: Page, speed: number): Promise<void> {
  const select = page.getByTestId("speed-select");
  await select.selectOption(String(speed));
  await expect(select).toHaveValue(String(speed));
}

export async function waitForCompleted(page: Page, timeout = 45_000): Promise<void> {
  await expect(page.getByTestId("playback-status")).toHaveText("COMPLETED", { timeout });
  await expect(page.getByTestId("playback-toggle")).toContainText("COMPLETE");
}

export async function apiSnapshot(page: Page, sessionId: string): Promise<SessionSnapshot> {
  const origin = new URL(page.url()).origin;
  const response = await page.request.get(`${origin}/api/sessions/${sessionId}`);
  expect(response.ok()).toBeTruthy();
  return (await response.json()) as SessionSnapshot;
}

export async function deleteSession(page: Page, sessionId: string): Promise<void> {
  const origin = new URL(page.url()).origin;
  await page.request.delete(`${origin}/api/sessions/${sessionId}`);
}

export async function seekToTick(page: Page, tick: number): Promise<void> {
  const slider = page.getByTestId("seek-slider");
  await slider.fill(String(tick));
  await page.getByTestId("seek-apply").click();
  await expect(page.getByTestId("seek-readout")).toContainText(`tick ${tick + 1}/`);
}
