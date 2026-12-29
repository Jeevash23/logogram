import { test, expect, type Page } from "@playwright/test";

import { expectAccessible } from "./axe";

// The views that read a run further: its strongest effects prompt by prompt, a direct attribution
// against a patching run, and what the strongest heads read.

test.use({ bypassCSP: true, reducedMotion: "reduce" });

/** The fixture project's finished run, on Results. */
async function openResults(page: Page) {
  await page.goto("/?token=browser-test-token");
  await page.getByRole("button", { name: "Evidence", exact: true }).click();
  await page.getByRole("button", { name: "Results", exact: true }).click();
  await expect(page.getByRole("main").getByRole("heading", { level: 1 })).toBeVisible();
}

test("the strongest effects are shown prompt by prompt, and a cell opens its site and prompt", async ({ page }) => {
  await openResults(page);
  const section = page.getByRole("region", { name: "Effects by prompt" });
  await expect(section.getByRole("table")).toBeVisible();
  await expect(section.getByRole("table")).toContainText("95% CI");
  await expectAccessible(page, "Effects by prompt");
  const field = section.getByLabel("Prompts by");
  await expect(field).toHaveValue(/^field:/);
  // From the keyboard: the first cell is the strongest site's first group mean, End its last prompt.
  const map = section.getByRole("group", { name: "Effects by prompt" });
  await map.focus();
  await page.keyboard.press("End");
  const said = section.locator('[aria-live="polite"]');
  await expect(said).toHaveText(/^L\d+ H\d+; .+ prompts?, prompt \d\. Value /);
  const prompt = (await said.innerText()).match(/prompt (\d)\./)?.[1];
  await expect(page.getByText(/^Prompt \d+ · 5 prompts$/)).toHaveText(`Prompt ${prompt} · 5 prompts`);
  const site = (await said.innerText()).split(";")[0];
  await expect(page.getByRole("complementary", { name: "Inspector" }).getByRole("heading", { level: 2 })).toHaveText(site);
  // The value read out is the one the inspector gives for that prompt.
  await field.selectOption("gap");
  await expect(section.getByRole("table")).toHaveCount(0);
  await map.focus();
  await expect(said).toContainText("From the smallest gap");
  await expect(said).toContainText(`prompt ${prompt}.`);
});

test("effects by prompt say what is missing", async ({ page }) => {
  await page.route(/\/api\/runs\/[^/]+\/prompts/, async (route) => {
    const response = await route.fetch();
    await route.fulfill({ response, json: { ...(await response.json()), fields: [], dataset_available: false } });
  });
  await openResults(page);
  const section = page.getByRole("region", { name: "Effects by prompt" });
  await expect(section.getByText("This run’s prompts are gone or have changed since it ran, so they can’t be put in groups.")).toBeVisible();
  await expect(section.getByLabel("Prompts by")).toHaveValue("gap");
  await page.unroute(/\/api\/runs\/[^/]+\/prompts/);
  await page.route(/\/api\/runs\/[^/]+\/prompts/, (route) => route.fulfill({ status: 400, json: { error: "This run has no results yet." } }));
  await page.reload();
  await expect(section.getByText("This run has no results yet.")).toBeVisible();
});
