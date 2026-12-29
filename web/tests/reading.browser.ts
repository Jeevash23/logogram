import { test, expect, type Page } from "@playwright/test";

// What a reader needs to read a number right: one number for one prompt, axis labels that are all
// there, and the whole map on the first screen.

/** The fixture project's finished run, on Results. */
async function openResults(page: Page) {
  await page.goto("/?token=browser-test-token");
  await page.getByRole("button", { name: "Evidence", exact: true }).click();
  await page.getByRole("button", { name: "Results", exact: true }).click();
  await expect(page.getByRole("main").getByRole("heading", { level: 1 })).toBeVisible();
}

/** Choose the strongest site in the forest plot, so the inspector shows its evidence. */
async function chooseStrongest(page: Page) {
  await page.getByRole("complementary", { name: "Inspector" }).getByRole("button", { name: /^L\d+ H\d+/ }).first().click();
  await expect(page.getByText("Choose a prompt to show it in the token strip.")).toBeVisible();
}

test("a prompt chosen in the inspector has the same number in the token strip and in Attention", async ({ page }) => {
  await openResults(page);
  await chooseStrongest(page);
  const inspector = page.getByRole("complementary", { name: "Inspector" });
  const prompts = inspector.locator("section").filter({ hasText: "Strongest" }).getByRole("button").filter({ hasText: /^\d+\s*[A-Z]/ });
  const text = (await prompts.first().innerText()).trim();
  const number = text.match(/^\d+/)?.[0];
  expect(number).toBeDefined();
  await prompts.first().click();
  await expect(page.getByText(/^Prompt \d+ · 5 prompts$/)).toHaveText(`Prompt ${number} · 5 prompts`);
  await page.getByRole("button", { name: "Explore", exact: true }).click();
  await page.getByRole("button", { name: "Attention", exact: true }).click();
  await expect(page.getByText(/^Prompt \d+ · 5 prompts$/)).toHaveText([`Prompt ${number} · 5 prompts`, `Prompt ${number} · 5 prompts`]);
});

test("no axis label of a dot chart leaves its chart", async ({ page }) => {
  for (const width of [1440, 1920, 1280]) {
    await page.setViewportSize({ width, height: 900 });
    await openResults(page);
    await chooseStrongest(page);
    const cut = await page.evaluate(() =>
      [...document.querySelectorAll('svg[aria-label*=": mean "]')].flatMap((svg) => {
        const box = svg.getBoundingClientRect();
        return [...svg.querySelectorAll("text")].filter((t) => {
          const r = t.getBoundingClientRect();
          return r.left < box.left - 0.5 || r.right > box.right + 0.5;
        }).map((t) => t.textContent);
      }),
    );
    expect(await page.locator('svg[aria-label*=": mean "] text').count()).toBeGreaterThan(3);
    expect(cut).toEqual([]);
  }
});

/** The fixture's head sweep answered as one of a model with 12 layers of 12 heads, GPT-2 small's size. */
async function asTwelveByTwelve(page: Page) {
  await page.route(/\/api\/runs\/[^/?]+$/, async (route) => {
    const response = await route.fetch();
    const detail = await response.json();
    const { summary } = detail;
    if (summary?.layout?.kind !== "heads") return route.fulfill({ response });
    const axis = Array.from({ length: 12 }, (_, i) => ({ key: String(i), label: String(i) }));
    const sites = axis.flatMap((_, layer) => axis.map((__, head) => ({
      ...summary.sites[(layer + head) % summary.sites.length], index: layer * 12 + head, row: layer, col: head, layer, head, label: `L${layer} H${head}`,
    })));
    await route.fulfill({ response, json: { ...detail, summary: { ...summary, sites, layout: { ...summary.layout, rows: axis, cols: axis }, model: { ...summary.model, n_layers: 12, n_heads: 12 } } } });
  });
}

test("the whole map of a 12-layer model is on the first screen, beside its strongest effect", async ({ page }) => {
  await asTwelveByTwelve(page);
  for (const size of [{ width: 1440, height: 900 }, { width: 1920, height: 1080 }, { width: 900, height: 900 }]) {
    await page.setViewportSize(size);
    await openResults(page);
    const map = page.getByRole("group", { name: "Layer × head results" });
    await expect(map).toBeInViewport({ ratio: 1 });
    await expect(page.getByRole("main").getByText("Strongest effect", { exact: true })).toBeInViewport();
    await expect(page.getByRole("main").getByText(/preference flips/).first()).toBeInViewport();
  }
  // The clean and corrupt scores and the gap are read in the method line, not in a row of tiles.
  await expect(page.getByLabel("The run at a glance")).toHaveCount(0);
  await expect(page.getByRole("main").getByText(/logit diff [+−]\d\.\d\d clean, [+−]?\d\.\d\d corrupt, gap \d\.\d\d/)).toBeVisible();
  // The sweep is at every position, so the tokens are closed until asked for.
  await expect(page.getByRole("button", { name: "Show tokens", exact: true })).toBeVisible();
});

test("what else a run offers is in one menu", async ({ page }) => {
  await openResults(page);
  await page.getByRole("main").getByRole("button", { name: "More", exact: true }).click();
  for (const name of ["Rerun", "Sweep…", "Show the spec", "Download the report (HTML)"]) {
    await expect(page.getByRole("menuitem", { name, exact: true })).toBeVisible();
  }
  await page.getByRole("menuitem", { name: "Show the spec" }).click();
  await expect(page.getByLabel("Spec JSON")).toContainText("Without BOS");
});

test("a finding is tested on fresh prompts from a project with one dataset", async ({ page }) => {
  test.setTimeout(120_000);
  await page.goto("/?token=browser-test-token");
  const headers = { origin: new URL(page.url()).origin };
  const state = await (await page.request.get("/api/state")).json();
  const created = await page.request.post("/api/projects", { data: { name: `Fresh prompts ${Date.now()}`, parent: state.projects_parent }, headers });
  expect(created.ok()).toBe(true);
  try {
    await expect(page.getByText("No prompts yet.", { exact: false })).toBeVisible();
    await page.getByRole("button", { name: "Generate 32 prompts", exact: true }).click();
    await expect(page.getByRole("table")).toContainText("When");
    await page.getByRole("button", { name: "Configure", exact: true }).click();
    await page.getByRole("region", { name: "Ready to run" }).getByRole("button", { name: "Run", exact: true }).click();
    await page.getByRole("button", { name: "Test on fresh prompts" }).click({ timeout: 60_000 });
    const dialog = page.getByRole("dialog", { name: "Test on fresh prompts" });
    await expect(dialog.getByRole("button", { name: "Patch frozen heads" })).toBeDisabled();
    await expect(dialog.getByRole("button", { name: "Cancel" })).toBeInViewport();
    await dialog.getByRole("button", { name: "Generate 32 fresh prompts" }).click();
    await expect(dialog.getByRole("status")).toHaveText(/^Made \d+ prompts with seed 1 and saved them as ioi-fresh\.jsonl\./);
    await expect(dialog.getByLabel("Confirmation dataset")).toHaveValue("datasets/ioi-fresh.jsonl");
    await expect(dialog.getByLabel("Have you seen results on the confirmation prompts?")).toHaveValue("unknown");
    await dialog.getByRole("button", { name: "Patch frozen heads" }).click();
    await expect(page.getByRole("contentinfo")).toContainText("fresh prompts” finished.", { timeout: 60_000 });
    // Run A patched its heads too, so nothing here is called an estimate.
    await expect(page.getByRole("heading", { level: 1 })).toHaveText("The strongest heads on other prompts");
    await expect(page.getByText(/^(No|\d+) effects? changes? sign on the other prompts\./)).toBeVisible();
    await expect(page.getByRole("main").getByText(/estimate/i)).toHaveCount(0);
  } finally {
    await page.request.post("/api/projects/open", { data: { path: state.project.path }, headers });
  }
});

test("the model dialog keeps its buttons in view, says a failure once, and is done when its model is loaded", async ({ page }) => {
  const loaded = await (async () => {
    await page.goto("/?token=browser-test-token");
    return (await (await page.request.get("/api/state")).json()).model;
  })();
  const problem = "This model isn't in the cache, and Hugging Face can't be reached.";
  let tell: (event: object) => void = () => undefined;
  await page.routeWebSocket(/\/(api\/)?(ws|events)/, (ws) => {
    const server = ws.connectToServer();
    server.onMessage((message) => ws.send(message));
    tell = (event) => ws.send(JSON.stringify(event));
  });
  await page.goto("/");
  const chip = page.getByRole("button", { name: /^tiny-gpt2 · / });
  await chip.click();
  const dialog = page.getByRole("dialog", { name: "Load a model" });
  for (const size of [{ width: 1440, height: 900 }, { width: 800, height: 600 }]) {
    await page.setViewportSize(size);
    await expect(dialog.getByRole("button", { name: "Load", exact: true })).toBeInViewport({ ratio: 1 });
    await expect(dialog.getByRole("heading", { name: "Load a model" })).toBeInViewport({ ratio: 1 });
  }
  await expect(dialog.getByRole("status").filter({ hasText: "tiny-gpt2 is loaded" })).toBeInViewport();

  // A failure is read once, beside the buttons, and not again in a notice over the dialog.
  tell({ type: "model", state: "error", error: problem });
  tell({ type: "job", id: "job-x", kind: "load_model", title: "Load", status: "failed", error: problem, progress: {} });
  await expect(dialog.getByRole("alert").filter({ hasText: problem })).toBeInViewport({ ratio: 1 });
  await expect(page.getByRole("alert").filter({ hasText: problem })).toHaveCount(1);

  // Once the model chosen is the one loaded, what is left is to go on.
  tell({ ...loaded, type: "model", state: "ready" });
  await dialog.getByRole("radio", { name: /^Another model/ }).click();
  await dialog.getByLabel("Hugging Face id").fill("tiny-gpt2");
  const done = dialog.getByRole("button", { name: "Done", exact: true });
  await expect(done).toBeInViewport({ ratio: 1 });
  await expect(dialog.getByRole("button", { name: "Load", exact: true })).toHaveCount(0);
  await done.click();
  await expect(dialog).toBeHidden();
});

test("the strongest effects are read on an axis with numbers and a name", async ({ page }) => {
  await openResults(page);
  const plot = page.getByRole("main").getByText("Largest effects", { exact: true }).locator("xpath=../..");
  await plot.scrollIntoViewIfNeeded();
  const ticks = await plot.locator('[aria-hidden="true"] > span > span').filter({ hasText: /^−?\d+(\.\d+)?$/ }).evaluateAll((all) =>
    all.map((e) => ({ text: e.textContent, left: e.getBoundingClientRect().left, right: e.getBoundingClientRect().right })));
  expect(ticks.length).toBeGreaterThanOrEqual(3);
  expect(ticks.map((t) => Number(t.text?.replace("−", "-")))).toContain(0);
  for (let i = 1; i < ticks.length; i++) expect(ticks[i].left).toBeGreaterThan(ticks[i - 1].right);
  await expect(plot.getByText("Normalized effect", { exact: true })).toBeVisible();
});
