import { expect, test } from "@playwright/test";
import {
  apiSnapshot,
  deleteSession,
  gotoApp,
  seekToTick,
  setSpeed,
  startSimulation,
} from "./helpers";

test("pause/resume, slow motion, deterministic seek, restart, cameras, PiP, quality and fullscreen", async ({
  page,
}) => {
  await gotoApp(page);
  const snapshot = await startSimulation(page, {
    missionKind: "orbit",
    anomalyKind: "gps_spoofing",
    seed: 20261220,
  });
  const sid = snapshot.session_id;
  const slider = page.getByTestId("seek-slider");
  const status = page.getByTestId("playback-status");

  // Pause freezes tick progression on both the server and the UI.
  await page.getByTestId("playback-toggle").click();
  await expect(status).toHaveText("PAUSED");
  const pausedState = await apiSnapshot(page, sid);
  expect(pausedState.paused).toBe(true);
  await expect(slider).toHaveValue(String(Math.max(0, pausedState.tick)));
  const frozenTick = await slider.inputValue();
  await page.waitForTimeout(600);
  expect(await slider.inputValue()).toBe(frozenTick);
  expect((await apiSnapshot(page, sid)).tick).toBe(pausedState.tick);

  // Slow motion (0.25x) advances at most one tick in 500ms.
  await setSpeed(page, 0.25);
  await page.getByTestId("playback-toggle").click();
  await expect(status).toHaveText("RUNNING");
  const slowBefore = (await apiSnapshot(page, sid)).tick;
  await page.waitForTimeout(500);
  const slowAfter = (await apiSnapshot(page, sid)).tick;
  expect(slowAfter - slowBefore).toBeLessThanOrEqual(1);
  await page.getByTestId("playback-toggle").click();
  await expect(status).toHaveText("PAUSED");

  await setSpeed(page, 8);
  await expect.poll(async () => Number(await slider.inputValue())).toBeGreaterThanOrEqual(slowAfter);

  // Seek by exact tick; state is rebuilt from the causal prefix.
  await seekToTick(page, 80);
  expect((await apiSnapshot(page, sid)).tick).toBe(80);
  await expect(status).toHaveText("PAUSED");
  const valuesA = {
    altitude: await page.getByTestId("telemetry-altitude").innerText(),
    speed: await page.getByTestId("telemetry-speed").innerText(),
    heading: await page.getByTestId("telemetry-heading").innerText(),
    roll: await page.getByTestId("telemetry-roll").innerText(),
    pitch: await page.getByTestId("telemetry-pitch").innerText(),
  };
  const stateA = await apiSnapshot(page, sid);
  expect(stateA.tick).toBe(80);
  expect(stateA.telemetry_history).toHaveLength(81);
  expect(stateA.predictions.every((prediction) => prediction.tick <= 80)).toBe(true);

  await seekToTick(page, 120);
  const stateMid = await apiSnapshot(page, sid);
  expect(stateMid.tick).toBe(120);
  expect(stateMid.predictions.length).toBeGreaterThan(stateA.predictions.length);

  await seekToTick(page, 80);
  const stateB = await apiSnapshot(page, sid);
  expect(stateB.tick).toBe(80);
  expect(stateB.predictions).toEqual(stateA.predictions);
  expect(stateB.spans).toEqual(stateA.spans);
  expect(stateB.model_spans).toEqual(stateA.model_spans);
  expect(stateB.model_metrics).toEqual(stateA.model_metrics);
  expect(stateB.telemetry_history).toEqual(stateA.telemetry_history);
  expect({
    altitude: await page.getByTestId("telemetry-altitude").innerText(),
    speed: await page.getByTestId("telemetry-speed").innerText(),
    heading: await page.getByTestId("telemetry-heading").innerText(),
    roll: await page.getByTestId("telemetry-roll").innerText(),
    pitch: await page.getByTestId("telemetry-pitch").innerText(),
  }).toEqual(valuesA);

  // Timeline pointer scrubbing at 50% maps to a tick near mid-mission (time-based seek).
  const timelineSvg = page.locator("[data-testid=anomaly-timeline] svg");
  const box = await timelineSvg.boundingBox();
  expect(box).not.toBeNull();
  await timelineSvg.click({
    position: { x: box!.width * 0.5, y: box!.height * 0.45 },
  });
  const expectedHalf = Math.floor((snapshot.tick_count - 1) / 2);
  await expect
    .poll(async () => Number(await slider.inputValue()), { timeout: 10_000 })
    .toBeGreaterThanOrEqual(expectedHalf - 2);
  expect(Number(await slider.inputValue())).toBeLessThanOrEqual(expectedHalf + 2);
  await expect(status).toHaveText("PAUSED");

  // Restart rebuilds to tick 0 with a new generation.
  const beforeRestart = await apiSnapshot(page, sid);
  await setSpeed(page, 0.25);
  await page.getByTestId("playback-restart").click();
  await expect(status).toHaveText("RUNNING");
  await expect
    .poll(async () => (await apiSnapshot(page, sid)).generation, { timeout: 10_000 })
    .toBeGreaterThan(beforeRestart.generation);
  await expect.poll(async () => (await apiSnapshot(page, sid)).tick).toBeGreaterThanOrEqual(0);
  await page.getByTestId("playback-toggle").click();
  await expect(status).toHaveText("PAUSED");
  const afterRestart = await apiSnapshot(page, sid);
  expect(afterRestart.tick).toBeGreaterThanOrEqual(0);
  expect(afterRestart.tick).toBeLessThan(beforeRestart.tick);
  expect(afterRestart.tick).toBeLessThan(20);
  expect(afterRestart.predictions).toHaveLength(0);
  expect(afterRestart.spans).toHaveLength(0);

  // Camera mode buttons update the active state.
  for (const mode of ["top", "follow", "fpv", "orbit"] as const) {
    const button = page.getByTestId(`camera-mode-${mode}`);
    await button.click();
    await expect(button).toHaveClass(/active/);
  }

  // Secondary PiP camera renders the same telemetry; performance tier disables it.
  await page.getByTestId("quality-select").selectOption("high");
  await expect(page.getByTestId("quality-indicator")).toContainText("high");
  await page.getByTestId("pip-toggle").click();
  await expect(page.getByTestId("pip-viewport")).toBeVisible();
  await page.getByTestId("pip-mode-select").selectOption("follow");
  await expect(page.getByTestId("pip-viewport")).toContainText("PIP · FOLLOW");
  await expect(page.getByTestId("pip-viewport")).toContainText("actual telemetry");

  await page.getByTestId("quality-select").selectOption("performance");
  await expect(page.getByTestId("quality-indicator")).toContainText("performance");
  await expect(page.getByTestId("pip-unavailable")).toBeVisible();
  await expect(page.getByTestId("pip-viewport")).toBeHidden();

  await page.getByTestId("quality-select").selectOption("high");
  await expect(page.getByTestId("pip-viewport")).toBeVisible();
  await page.getByTestId("pip-toggle").click();
  await expect(page.getByTestId("pip-viewport")).toBeHidden();

  await page.getByTestId("quality-select").selectOption("auto");
  await expect(page.getByTestId("quality-indicator")).toContainText(
    /Auto · (high|balanced|performance)/,
  );

  // Fullscreen 3D hides chrome, exposes the viewport, and exits cleanly.
  await page.getByTestId("fullscreen-toggle").click();
  await expect(page.locator(".app")).toHaveClass(/fullscreen-3d/);
  await expect(page.locator(".app-header")).toBeHidden();
  await expect(page.getByTestId("viewport-shell")).toBeVisible();
  await page.getByTestId("fullscreen-toggle").click();
  await expect(page.locator(".app")).not.toHaveClass(/fullscreen-3d/);
  await expect(page.locator(".app-header")).toBeVisible();

  await deleteSession(page, sid);
});
