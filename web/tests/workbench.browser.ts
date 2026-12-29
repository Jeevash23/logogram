import { test, expect } from "@playwright/test";

test.describe.configure({ mode: "serial" });

const ORIGIN = { origin: `http://127.0.0.1:${process.env.LOGOGRAM_BROWSER_PORT ?? "8877"}` };

test.beforeEach(async ({ page }) => {
  await page.goto("/?token=browser-test-token");
  await expect(page.getByRole("main").getByRole("heading", { name: "tiny-gpt2", exact: true })).toBeVisible();
});

test("saved analysis context, keyboard attention and exports", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.getByRole("button", { name: "Experiment", exact: true }).click();
  await page.getByRole("button", { name: "Baseline", exact: true }).click();
  await expect(page.getByText("Selected run · BOS off · first 5 prompts · batch 2")).toBeVisible();
  const request = page.waitForRequest((r) => r.url().endsWith("/api/baseline"));
  await page.getByRole("button", { name: "Check the baseline" }).click();
  expect((await request).postDataJSON()).toMatchObject({ prepend_bos: false, limit: 5, batch_size: 2 });
  await expect(page.getByText("Clean logit diff", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Explore", exact: true }).click();
  const map = page.locator('canvas[aria-label*="Model map"]');
  await map.focus();
  await page.keyboard.press("ArrowRight");
  await page.keyboard.press("a");
  const attention = page.getByRole("group", { name: /Attention pattern of/ });
  await expect(attention).toBeVisible();
  await attention.focus();
  await page.keyboard.press("ArrowDown");
  await expect(page.getByText(/Query 1:.*Key 0:.*Value/)).toBeVisible();
  await page.getByRole("button", { name: "Evidence", exact: true }).click();
  await page.getByRole("button", { name: "Results", exact: true }).click();
  for (const name of [
    "Download the report (HTML)",
    "Export per-site CSV",
    "Export per-prompt CSV",
    "Export per-prompt CSV with prompt text",
    "Export figure PNG",
    "Export figure SVG",
    "Download methods",
  ]) {
    await page.getByRole("button", { name: "More", exact: true }).click();
    const download = page.waitForEvent("download");
    await page.getByRole("menuitem", { name, exact: true }).click();
    const file = await download;
    expect(await file.failure()).toBeNull();
    if (name === "Download the report (HTML)") {
      const text = await (await import("node:fs/promises")).readFile((await file.path()) as string, "utf8");
      expect(text).toContain("<!doctype html>");
      expect(text).toContain("Without BOS");
    }
  }
  expect(errors).toEqual([]);
});

test("narrow workbench preserves the content and opens keyboard dismissible panels", async ({ page }) => {
  await page.setViewportSize({ width: 800, height: 700 });
  const center = await page.getByRole("main").boundingBox();
  expect(center?.width).toBeGreaterThanOrEqual(780);
  await page.getByRole("button", { name: /^History/ }).click();
  await expect(page.getByRole("dialog", { name: "Experiment history" })).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("dialog")).not.toBeVisible();
  await page.getByRole("button", { name: "Inspector", exact: true }).click();
  await expect(page.getByRole("dialog", { name: "Inspector" })).toBeVisible();
  await page.keyboard.press("Escape");
});

// Before any test runs another experiment: the fixture's BOS-off run must be the one shown.
test("a run's results read its prompts as it did, after the form was configured", async ({ page }) => {
  const firstToken = page.getByRole("button", { name: /^clean token 0: / });
  await page.getByRole("button", { name: "Evidence", exact: true }).click();
  await page.getByRole("button", { name: "Show tokens", exact: true }).click();
  await expect(firstToken).toHaveAccessibleName("clean token 0: When");
  await page.getByRole("button", { name: "Experiment", exact: true }).click();
  await page.getByRole("button", { name: "Configure", exact: true }).click();
  await expect(firstToken).toHaveAccessibleName("clean token 0: <|endoftext|>");
  await page.getByRole("button", { name: "Evidence", exact: true }).click();
  await expect(firstToken).toHaveAccessibleName("clean token 0: When");
  await expect(page.getByText("Prompt 0 · 5 prompts", { exact: true })).toBeVisible();
});

test("a replaced experiment form can be undone, keeps the notes, and survives a reload", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.getByRole("button", { name: "Experiment", exact: true }).click();
  await page.getByRole("button", { name: "Configure", exact: true }).click();
  const notes = page.getByRole("textbox", { name: "Notes" });
  await notes.fill("Expect the name movers here.");
  await page.getByRole("button", { name: "Explore", exact: true }).click();
  await page.getByRole("group", { name: "Model map" }).focus();
  await page.keyboard.press("ArrowRight");
  await page.keyboard.press("p");
  const notice = page.getByRole("status").filter({ hasText: "Experiment form replaced" });
  await expect(notice).toBeVisible();
  await expect(notes).toHaveValue("Expect the name movers here.");
  const sweep = page.getByRole("radiogroup", { name: "Sweep" });
  await expect(sweep.getByRole("radio", { name: "Single site" })).toHaveAttribute("aria-checked", "true");
  await notice.getByRole("button", { name: "Undo" }).click();
  await expect(sweep.getByRole("radio", { name: "Layer × head" })).toHaveAttribute("aria-checked", "true");
  // Outside a text field, Ctrl+Z steps back through the form's history: here, to the patch again.
  await page.getByRole("heading", { name: "New experiment" }).click();
  await page.keyboard.press("Control+z");
  await expect(sweep.getByRole("radio", { name: "Single site" })).toHaveAttribute("aria-checked", "true");
  await page.reload();
  await expect(page.getByRole("status").filter({ hasText: "Restored your unsaved experiment form" })).toBeVisible();
  expect(errors).toEqual([]);
});

test("cancelling a run asks first, with the focus on keeping it", async ({ page }) => {
  // Open the page as if a run were going.
  await page.route("**/api/state", async (route) => {
    const response = await route.fetch();
    const state = await response.json();
    state.job = { id: "pretend", kind: "run", title: "Heads sweep", status: "running", run_id: null, progress: {}, error: null, started: 0, version: 1, project_session: state.project.session_id };
    await route.fulfill({ response, json: state });
  });
  await page.reload();
  await page.locator("footer").getByRole("button", { name: "Cancel", exact: true }).click();
  const dialog = page.getByRole("alertdialog", { name: "Cancel this run?" });
  await expect(dialog).toContainText("What it has finished is kept and marked as partial");
  await expect(dialog.getByRole("button", { name: "Keep running" })).toBeFocused();
  await page.keyboard.press("Escape");
  await expect(dialog).not.toBeVisible();
});

test("layer selection stages exact sites and persists research notes", async ({ page }) => {
  await page.getByRole("radio", { name: "One layer", exact: true }).click();
  await page.getByRole("button", { name: /^L0 H0: effect/ }).click();
  await page.getByRole("button", { name: /^clean token 9:/ }).click();
  await page.getByRole("button", { name: "Save selection", exact: true }).click();
  await page.getByRole("textbox", { name: "Title", exact: true }).fill("Selected-token study");
  await page.getByRole("textbox", { name: "Observation or question" }).fill("Check a candidate at the repeated name.");
  await page.getByRole("button", { name: "Save note", exact: true }).click();
  await page.getByRole("button", { name: "Add to experiment", exact: true }).click();
  await expect(page.getByRole("region", { name: "Experiment selection" })).toContainText("L0 H0 @ 9");
  await page.getByRole("button", { name: "Configure experiment", exact: true }).click();
  await expect(page.getByRole("spinbutton", { name: "Batch size", exact: true })).toHaveValue("2");
  await expect(page.getByRole("checkbox", { name: "Prepend the beginning-of-sequence token" })).not.toBeChecked();
  await page.getByRole("button", { name: "Preview spec", exact: true }).click();
  const spec = JSON.parse(await page.getByLabel("Spec JSON").innerText());
  expect(spec.scope).toEqual({ kind: "sites", report_on: null, sites: [{ kind: "head", layer: 0, head: 0, position: { kind: "index", index: 9 } }] });
  await page.reload();
  await page.getByRole("button", { name: "Evidence", exact: true }).click();
  await page.getByRole("button", { name: "Research notes", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Selected-token study" })).toBeVisible();
  await page.getByRole("button", { name: "Open selection", exact: true }).click();
  await expect(page.getByRole("region", { name: "Experiment selection" })).toContainText("L0 H0 @ 9");
});

test("two heads share a query and prediction reports survive a completed run", async ({ page }) => {
  await page.getByRole("button", { name: "Head comparison", exact: true }).click();
  await page.getByRole("region", { name: "Head 1", exact: true }).getByRole("button", { name: "Pin head" }).click();
  await page.getByRole("region", { name: "Head 2", exact: true }).getByRole("button", { name: "Pin head" }).click();
  await expect(page.getByRole("group", { name: "Attention comparison L0 H0" })).toBeVisible();
  await expect(page.getByRole("group", { name: "Attention comparison L0 H1" })).toBeVisible();
  await page.getByRole("button", { name: /^clean token 9:/ }).click();
  await expect(page.getByRole("heading", { name: /^Query 9/ })).toHaveCount(2);
  await page.getByRole("button", { name: "Layer predictions", exact: true }).click();
  await page.getByRole("button", { name: "Measure predictions", exact: true }).click();
  const table = page.getByRole("table", { name: /Per-layer vocabulary projections/ });
  await expect(table).toBeVisible();
  const projection = await table.innerText();
  // Measuring leaves the experiment form alone, and the diagnostic joins a run only when asked to.
  await expect(page.getByRole("status").filter({ hasText: /Experiment form replaced|Prediction diagnostic added/ })).toHaveCount(0);
  await page.getByRole("button", { name: "Add this diagnostic to a copy of the run", exact: true }).click();
  await expect(page.getByRole("status").filter({ hasText: "Experiment form replaced" })).toBeVisible();
  await expect(page.getByRole("button", { name: "In the experiment", exact: true })).toBeDisabled();
  await page.getByRole("button", { name: "Experiment", exact: true }).click();
  await page.getByRole("button", { name: "Configure", exact: true }).click();
  await expect(page.getByRole("region", { name: "Included prediction diagnostic" })).toBeVisible();
  await page.getByRole("textbox", { name: "Name", exact: true }).fill("Prediction regression");
  // The same diagnostic in another experiment isn't in a copy of the open run, which is still offered.
  await page.getByRole("button", { name: "Evidence", exact: true }).click();
  await page.getByRole("button", { name: "Results", exact: true }).click();
  await page.getByRole("button", { name: "Explore", exact: true }).click();
  await page.getByRole("button", { name: "Layer predictions", exact: true }).click();
  await expect(page.getByRole("button", { name: "Add this diagnostic to a copy of the run", exact: true })).toBeEnabled();
  await page.getByRole("button", { name: "Experiment", exact: true }).click();
  await page.getByRole("button", { name: "Configure", exact: true }).click();
  await page.getByRole("button", { name: "Run", exact: true }).click();
  await expect(page.getByRole("button", { name: "Open saved predictions" })).toBeVisible();
  // Predictions are saved before the sweep ends; reload once the whole run has finished.
  await expect(page.locator("footer")).toContainText("Ready");
  await page.reload();
  // A reload keeps the place it was at (the finished run's results), so go back to Explore.
  await page.getByRole("button", { name: "Explore", exact: true }).click();
  await page.getByRole("button", { name: "Layer predictions", exact: true }).click();
  await expect(page.getByText(/Saved diagnostic from Prediction regression/)).toBeVisible();
  await expect(table).toHaveText(projection, { useInnerText: true });
});

test("project changes clear the other tab and reject its stale writes", async ({ page, context }) => {
  const state = await (await page.request.get("/api/state")).json();
  const second = await context.newPage();
  await second.goto("/");
  await expect(second.getByRole("main").getByRole("heading", { name: "tiny-gpt2", exact: true })).toBeVisible();
  const created = await second.request.post("/api/projects", { data: { name: "Second project", parent: state.projects_parent }, headers: ORIGIN });
  expect(created.ok()).toBe(true);
  await expect(page.getByText("No prompts yet.", { exact: false })).toBeVisible();
  await expect(page.getByRole("main").getByRole("heading", { name: "tiny-gpt2", exact: true })).not.toBeVisible();
  const response = await page.request.post("/api/drafts", { data: { spec: {} }, headers: { ...ORIGIN, "x-logogram-project": state.project.session_id } });
  expect(response.status()).toBe(409);
  await page.getByRole("spinbutton", { name: "Prompts", exact: true }).fill("4");
  await page.getByRole("button", { name: "Generate 4 prompts", exact: true }).click();
  // The next step is offered from other views, with a dot for each of the four and none on its own.
  const next = page.getByRole("button", { name: "Step 3 of 4 Check the baseline", exact: true });
  await expect(next).toBeVisible();
  const dots = await next.locator("[data-state]").evaluateAll((all) =>
    all.map((e) => ({ state: e.getAttribute("data-state"), fill: getComputedStyle(e).backgroundColor, behind: getComputedStyle(e.closest("button") as Element).backgroundColor })));
  expect(dots.map((d) => d.state)).toEqual(["done", "done", "now", "todo"]);
  expect(dots[2].fill).not.toBe(dots[2].behind);
  expect(dots[2].fill).toBe(dots[0].fill);
  await next.click();
  await expect(next).toHaveCount(0);
  await page.getByRole("button", { name: "Check the baseline", exact: true }).click();
  await expect(page.getByText("Clean logit diff", { exact: true })).toBeVisible();
  const last = page.getByRole("button", { name: "Step 4 of 4 Run the experiment", exact: true });
  await last.click();
  // No step is next while a run goes on, and the baseline stays checked after it.
  const name = page.getByRole("textbox", { name: "Name", exact: true });
  await name.fill("Held run");
  await expect(last).toHaveCount(0);
  await page.getByRole("button", { name: "Run", exact: true }).click();
  await expect(page.locator("footer")).toContainText("“Held run”");
  await expect(page.getByRole("button", { name: /^Step \d of 4/ })).toHaveCount(0);
  await page.request.post("/api/jobs/cancel", { headers: ORIGIN });
  await last.click();
  await name.fill("Heads");
  await page.getByRole("button", { name: "Run", exact: true }).click();
  await expect(page.getByRole("button", { name: "More", exact: true })).toBeVisible();
  await expect(page.getByRole("button", { name: /Saved prompts of this run/ })).toBeVisible();
  await page.getByRole("button", { name: "Experiment", exact: true }).click();
  await expect(page.getByRole("region", { name: "Ready to run" })).toContainText("Checked:");
  await second.close();
});

test("an SAE's features are read, estimated and verified by patching", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.getByRole("button", { name: "Explore", exact: true }).click();
  await page.getByRole("button", { name: "Features", exact: true }).click();
  const card = page.getByLabel("The loaded SAE");
  await card.getByRole("button", { name: "Measure the fit" }).click();
  await expect(card.getByText("Variance explained")).toBeVisible();
  await expect(card.getByText("100%")).toBeVisible();
  // A token's other features open in place, and the prompt is changed without leaving the page.
  const tokens = page.getByLabel("Features on each token");
  const row = tokens.getByRole("listitem").filter({ has: page.locator("button[aria-pressed]") }).first();
  await expect(row.locator("button[aria-pressed]")).toHaveCount(5);
  const more = row.getByRole("button", { name: /^Show \d+ more features of token \d+$/ });
  const others = Number((await more.innerText()).replace("+", ""));
  await more.click();
  await expect(row.locator("button[aria-pressed]")).toHaveCount(5 + others);
  await row.getByRole("button", { name: "show 5", exact: true }).click();
  await expect(row.locator("button[aria-pressed]")).toHaveCount(5);
  await tokens.getByRole("button", { name: "Next prompt", exact: true }).click();
  await expect(tokens.getByText(/^Prompt 1 · \d+ prompts$/)).toBeVisible();
  await tokens.getByRole("button", { name: "Previous prompt", exact: true }).click();
  await tokens.locator("button[aria-pressed]").first().click();
  await expect(page.getByText("Where it fires most")).toBeVisible();
  // What the feature writes: the tokens it promotes and suppresses, read where it fires most.
  const promotes = page.getByRole("list", { name: "Promotes, logit change per unit of the feature" });
  await expect(promotes.getByRole("listitem")).toHaveCount(8);
  await expect(page.getByRole("list", { name: "Suppresses, logit change per unit of the feature" }).getByRole("listitem")).toHaveCount(8);
  await expect(page.getByText(/the feature's strongest in this prompt/)).toBeVisible();
  await page.getByRole("button", { name: "Estimate every feature" }).click();
  await expect(page.getByRole("radio", { name: /Attribution patching/ })).toHaveAttribute("aria-checked", "true");
  await page.getByRole("button", { name: "Run", exact: true }).click();
  await expect(page.getByText("SAE variance explained")).toBeVisible({ timeout: 60_000 });
  // A feature site in the inspector: what it writes, at the site's position, with the run's SAE.
  const inspector = page.getByRole("complementary", { name: "Inspector" });
  await inspector.getByRole("button", { name: /F\d+/ }).first().click();
  await expect(inspector.getByRole("heading", { name: "Tokens it promotes and suppresses directly" })).toBeVisible();
  await expect(inspector.getByRole("list", { name: "Promotes, logit change per unit of the feature" }).getByRole("listitem")).toHaveCount(8);
  await page.getByRole("button", { name: "Verify top 10 by patching" }).click();
  await expect(page.getByText("No estimate has the wrong sign.")).toBeVisible({ timeout: 60_000 });
  expect(errors).toEqual([]);
});
