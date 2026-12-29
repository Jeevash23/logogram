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
