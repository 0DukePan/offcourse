import { defineConfig, devices } from "@playwright/test";
import { fileURLToPath } from "node:url";

const rootDir = fileURLToPath(new URL("..", import.meta.url));
const e2eDataDir = fileURLToPath(new URL("./e2e/.data", import.meta.url));
const port = Number(process.env.OFFCOURSE_E2E_PORT ?? 8123);
const externalBaseUrl = process.env.OFFCOURSE_E2E_BASE_URL;
const baseURL = externalBaseUrl ?? `http://127.0.0.1:${port}`;
const python = process.env.PYTHON ?? "python";

export default defineConfig({
  testDir: "./e2e",
  testMatch: /.*\.spec\.ts/,
  fullyParallel: false,
  workers: 1,
  retries: 0,
  timeout: 180_000,
  expect: { timeout: 20_000 },
  reporter: [["list"]],
  outputDir: "test-results",
  use: {
    baseURL,
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
    video: "off",
    viewport: { width: 1920, height: 1080 },
  },
  webServer: externalBaseUrl
    ? undefined
    : {
        command:
          `${python} -m offcourse serve --host 127.0.0.1 --port ${port} ` +
          "--static-dir frontend/dist --model-dir artifacts/models " +
          "--validation-file docs/validation.json",
        cwd: rootDir,
        url: `${baseURL}/api/health`,
        reuseExistingServer: !process.env.CI,
        timeout: 120_000,
        env: {
          ...(process.env as Record<string, string>),
          PYTHONPATH: "src",
          OFFCOURSE_DATA_DIR: e2eDataDir,
        },
      },
  projects: [
    {
      name: "chromium",
      use: {
        ...devices["Desktop Chrome"],
        viewport: { width: 1920, height: 1080 },
      },
    },
  ],
});
