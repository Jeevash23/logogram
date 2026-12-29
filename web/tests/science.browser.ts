import { test, expect } from "@playwright/test";

test("guided setup preserves edits and shows the Holm resolution limit", async ({ page }) => {
  await page.goto("/?token=browser-test-token");
  await page.getByRole("button", { name: "Experiment", exact: true }).click();
  await page.getByRole("button", { name: "Configure", exact: true }).click();
  await page.getByRole("radio", { name: "Guided", exact: true }).click();
  await page.getByRole("button", { name: "3. Measurement" }).click();
  await page.getByRole("checkbox", { name: "Stop the run unless the model shows the behavior" }).check();
  await page.getByLabel("Gap direction").selectOption("clean_higher");
  await page.getByLabel("Minimum mean gap").fill("1");
  await page.getByRole("button", { name: "4. Statistics" }).click();
  await page.getByLabel("Bootstrap resamples").fill("100");
  await expect(page.getByText("Holm limit", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Use 10,000 resamples" }).click();
  await expect(page.getByLabel("Bootstrap resamples")).toHaveValue("10000");
  await page.getByRole("radio", { name: "Advanced", exact: true }).click();
  await expect(page.getByLabel("Gap direction")).toHaveValue("clean_higher");
  await page.getByRole("button", { name: "Preview spec" }).click();
  const spec = JSON.parse(await page.getByLabel("Spec JSON").innerText());
  expect(spec).toMatchObject({ logogram_spec: 7, gate: { gap_direction: "clean_higher", min_gap: 1 }, statistics: { bootstrap: 10000 } });
});

test("small screens show uncertainty before scrolling and remember an explicit token choice", async ({ page }) => {
  await page.goto("/?token=browser-test-token");
  await page.getByRole("button", { name: "Evidence", exact: true }).click();
  await page.getByRole("button", { name: "Results", exact: true }).click();
  await page.setViewportSize({ width: 800, height: 700 });
  await expect(page.getByText(/preference flips/).first()).toBeInViewport();
  await expect(page.getByRole("button", { name: "Show raw change" })).toBeInViewport();
  await expect(page.getByRole("main").locator("canvas").first()).toBeInViewport();
  await page.getByRole("button", { name: "Show tokens" }).click();
  await page.setViewportSize({ width: 815, height: 695 });
  await expect(page.getByRole("button", { name: "Hide tokens" })).toBeVisible();
  await page.getByRole("button", { name: "Show raw change" }).click();
  await expect(page.getByText(/^(Largest|Selected) raw change$/)).toBeVisible();
  await page.getByRole("button", { name: "Test on fresh prompts" }).click();
  await page.getByRole("checkbox", { name: /Require disjoint template IDs/ }).check();
  await page.getByLabel("Have you seen results on the confirmation prompts?").selectOption("no");
  await expect(page.getByRole("dialog")).toContainText("Reused clean or corrupt text is rejected");
});
