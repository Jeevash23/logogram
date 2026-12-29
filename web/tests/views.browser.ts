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

/** What a request beside the page's own says: where it comes from, and the open project. */
async function asked(page: Page): Promise<Record<string, string>> {
  const state = await (await page.request.get("/api/state")).json();
  return { origin: new URL(page.url()).origin, "x-logogram-project": state.project.session_id };
}

/** Run a spec made from the fixture run's own, and wait until it has finished. */
async function runLike(page: Page, name: string, change: Record<string, unknown>): Promise<{ id: string; source: string }> {
  const headers = await asked(page);
  const list = async () => (await (await page.request.get("/api/runs", { headers })).json()) as { id: string; name: string; status: string }[];
  const source = (await list()).find((r) => r.name === "Without BOS")?.id as string;
  const { spec } = await (await page.request.get(`/api/runs/${source}`, { headers })).json();
  const started = await page.request.post("/api/runs", { data: { spec: { ...spec, name, ...change } }, headers });
  expect(started.ok(), await started.text()).toBe(true);
  const id = (await started.json()).run_id as string;
  await expect.poll(async () => (await list()).find((r) => r.id === id)?.status, { timeout: 60_000 }).toBe("finished");
  return { id, source };
}

test("a direct attribution is drawn against patching, one dot per head", async ({ page }) => {
  await page.goto("/?token=browser-test-token");
  const { id, source } = await runLike(page, "Direct effects", {
    experiment: { kind: "direct_logit_attribution", prompts: "clean" },
    scope: { kind: "heads", position: { kind: "last" } },
  });
  try {
    await page.getByRole("button", { name: "Evidence", exact: true }).click();
    await page.getByRole("button", { name: "Compare runs", exact: true }).click();
    await page.getByLabel("Run A").selectOption(source);
    await page.getByLabel("Run B").selectOption(id);
    const section = page.getByRole("region", { name: "Direct effect against total effect" });
    const chart = section.getByRole("group", { name: /^Direct effect against total effect of 8 heads/ });
    await expect(chart).toBeVisible();
    await expect(page.getByRole("heading", { level: 1 })).toHaveText("Direct effect against total effect");
    // Two measures: nothing is subtracted, and no verdict compares them.
    await expect(page.getByRole("radio", { name: "Difference (B − A)" }).or(page.getByRole("button", { name: "Difference (B − A)" }))).toBeDisabled();
    await expect(page.getByText("Spearman rank correlation", { exact: false })).toHaveCount(0);
    await expectAccessible(page, "Direct against total effect");
    // A head chosen from the keyboard is read out, and is the one chosen in both runs.
    await chart.focus();
    await page.keyboard.press("End");
    const said = section.locator('[aria-live="polite"]');
    await expect(said).toHaveText(/^L\d H\d total [+−]\d\.\d{3} \(95% CI .+\) · direct [+−]?\d\.\d{3} \(95% CI .+\)$/);
    const both = page.getByRole("region", { name: "The selected site in both runs" });
    await expect(both).toContainText("Run A: normalized effect");
    await expect(both).toContainText("Run B: share of logit diff");
    await expect(both).toContainText("B − A: not computed for these runs.");
    await section.getByText("View values as a table").click();
    await expect(section.getByRole("table").getByRole("row")).toHaveCount(9);
  } finally {
    await page.request.delete(`/api/runs/${id}`, { headers: await asked(page) });
  }
});
