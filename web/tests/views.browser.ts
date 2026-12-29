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
  await expect(said).toHaveText(/^L\d+ H\d+; .+ · n = \d, prompt \d\. Value /);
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
async function runLike(page: Page, name: string, change: Record<string, unknown>, status = "finished"): Promise<{ id: string; source: string }> {
  const headers = await asked(page);
  const list = async () => (await (await page.request.get("/api/runs", { headers })).json()) as { id: string; name: string; status: string }[];
  const source = (await list()).find((r) => r.name === "Without BOS")?.id as string;
  const { spec } = await (await page.request.get(`/api/runs/${source}`, { headers })).json();
  const started = await page.request.post("/api/runs", { data: { spec: { ...spec, name, ...change } }, headers });
  expect(started.ok(), await started.text()).toBe(true);
  const id = (await started.json()).run_id as string;
  await expect.poll(async () => (await list()).find((r) => r.id === id)?.status, { timeout: 60_000 }).toBe(status);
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

test("a pair of a direct and a total effect says when a run stopped early, and is not drawn on other prompts", async ({ page }) => {
  await page.goto("/?token=browser-test-token");
  const heads = { experiment: { kind: "direct_logit_attribution", prompts: "clean" }, scope: { kind: "heads", position: { kind: "last" } } };
  const direct = await runLike(page, "Direct effects", heads);
  const { id: bos } = await runLike(page, "Direct effects with BOS", { ...heads, tokenization: { prepend_bos: true, chat_template: null } });
  // The fixture server stops a run of this name after its first layer.
  const { id: partial } = await runLike(page, "Partial run", { scope: { kind: "heads", position: { kind: "last" } } }, "cancelled");
  try {
    await page.getByRole("button", { name: "Evidence", exact: true }).click();
    await page.getByRole("button", { name: "Compare runs", exact: true }).click();
    const [a, b] = [page.getByRole("combobox", { name: "Run A" }), page.getByRole("combobox", { name: "Run B" })];
    await a.selectOption(partial);
    await b.selectOption(direct.id);
    const section = page.getByRole("region", { name: "Direct effect against total effect" });
    await expect(section.getByText("Two different measures of the same 4 heads on the same 5 prompts.", { exact: false })).toContainText("A run here stopped early, so only the heads both of them measured are drawn.");
    // Read with another tokenization, the prompts aren't the same: a note, no chart, and still
    // nothing that subtracts or ranks one measure against the other.
    await b.selectOption(bos);
    await expect(page.getByText("different tokenization settings", { exact: false })).toBeVisible();
    await expect(section).toHaveCount(0);
    await expect(page.getByText("What differs", { exact: true })).toBeVisible();
    await expect(page.getByText("Spearman rank correlation", { exact: false })).toHaveCount(0);
    await expect(page.getByRole("radio", { name: "Difference (B − A)" }).or(page.getByRole("button", { name: "Difference (B − A)" }))).toBeDisabled();
  } finally {
    for (const id of [direct.id, bos, partial]) await page.request.delete(`/api/runs/${id}`, { headers: await asked(page) });
  }
});

test("the strongest heads' attention is read at the prompts' labels, from the last token or a labelled one", async ({ page }) => {
  await openResults(page);
  const section = page.getByRole("region", { name: "What the strongest heads read" });
  const table = section.getByRole("table");
  await expect(table).toBeVisible();
  await expect(table.getByRole("columnheader")).toHaveText([/^Head$/, /^Normalized effect$/, /^First token/, "IO", "S1", "S2", "end", "Elsewhere"]);
  await expect(section.getByText("5 prompts, mean and 95% CI")).toBeVisible();
  await expectAccessible(page, "What the strongest heads read");
  // A row's attention is all of the head's: the columns add up to one, to their rounding.
  const row = table.getByRole("row").nth(1);
  const cells = (await row.getByRole("cell").allInnerTexts()).slice(1).map((t) => Number(t.split("\n")[0]));
  const end = cells[4];
  expect(Math.abs(cells.reduce((a, b) => a + b, 0) - 1)).toBeLessThan(0.05);
  expect(end).toBeGreaterThanOrEqual(0);
  // From S2 the last token comes later, so no head can read it.
  // Until the answer comes, no cell shows what was read from the last token.
  let answer = () => {};
  const held = new Promise<void>((resolve) => { answer = resolve; });
  await page.route(/\/api\/heads\/reads$/, async (route) => {
    await held;
    await route.continue();
  });
  await section.getByLabel("From").selectOption("S2");
  await expect(row.getByRole("cell").nth(1)).toHaveText("…");
  answer();
  await expect(row.getByRole("cell").nth(5)).toHaveText("later");
  // A head is chosen from its row.
  const name = await row.getByRole("button").innerText();
  await row.getByRole("button").click();
  await expect(page.getByRole("complementary", { name: "Inspector" }).getByRole("heading", { level: 2 })).toHaveText(name);
});

test("reading the heads says what it needs: the model, and labelled positions", async ({ page }) => {
  await page.route(/\/api\/state$/, async (route) => {
    const response = await route.fetch();
    await route.fulfill({ response, json: { ...(await response.json()), model: { state: "none" } } });
  });
  await openResults(page);
  const section = page.getByRole("region", { name: "What the strongest heads read" });
  await expect(section.getByText("A run doesn’t keep attention. Load its model to read it from the prompts.")).toBeVisible();
  await expect(section.getByRole("button", { name: "Load a model" })).toBeVisible();
  await page.unroute(/\/api\/state$/);
  await page.route(/\/api\/heads\/reads$/, async (route) => {
    const response = await route.fetch();
    const data = await response.json();
    const kept = data.columns.map((c: { label: boolean }) => !c.label);
    await route.fulfill({ response, json: { ...data, columns: data.columns.filter((_: unknown, i: number) => kept[i]), cells: data.cells.map((r: unknown[]) => r.filter((_, i) => kept[i])) } });
  });
  await page.reload();
  await expect(section.getByText("These prompts have no labelled positions to read the heads at.", { exact: false })).toBeVisible();
});

test("layer predictions are drawn as a logit difference, or as probabilities", async ({ page }) => {
  await page.goto("/?token=browser-test-token");
  await page.getByRole("button", { name: "Layer predictions", exact: true }).click();
  await page.getByRole("button", { name: "Measure predictions", exact: true }).click();
  const difference = page.getByRole("img", { name: /^Logit difference between answer and distractor by layer/ });
  await expect(difference).toBeVisible();
  await expect(page.getByText(/, in logits\. Above zero the layer has .+ ahead of /)).toBeVisible();
  const chart = page.getByRole("radiogroup", { name: "What the chart shows" }).or(page.getByRole("group", { name: "What the chart shows" }));
  await chart.getByText("Probability", { exact: true }).click();
  await expect(page.getByRole("img", { name: /^Projected answer and distractor probability by layer/ })).toBeVisible();
  await expect(page.getByText(/^Distractor · /).first()).toBeVisible();
  await expectAccessible(page, "Layer predictions");
});
