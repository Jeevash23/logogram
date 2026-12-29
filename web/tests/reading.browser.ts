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
