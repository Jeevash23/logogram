import { test, expect } from "@playwright/test";
import { expectAccessible } from "./axe";

test.use({ bypassCSP: true, reducedMotion: "reduce" });
test("native graph, checkpoint listing and two-stage replay", async ({ page }) => {
  test.setTimeout(120000);
  await page.goto("/?token=browser-test-token");
  // The workbench tests may have opened a different project in the shared server.
  const previous = (await (await page.request.get("/api/state")).json()).project;
  if (previous?.name !== "Browser fixture") {
    const recent = await (await page.request.get("/api/projects/recent")).json();
    const fixture = recent.find((p: {name: string}) => p.name === "Browser fixture");
    const opened = await page.request.post("/api/projects/open", {
      data: {path: fixture.path}, headers: {origin: new URL(page.url()).origin},
    });
    expect(opened.ok()).toBe(true);
    await page.reload();
  }
  await page.getByRole("button", { name: "Evidence", exact: true }).click();
  await page.getByRole("button", { name: "Graphs", exact: true }).click();
  const saved = page.getByRole("button", { name: /^Open the graph of prompt 0 from Without BOS/ });
  await expect(page.getByText("No graphs in this project yet")).toBeVisible();
  await expectAccessible(page, "Graphs, none yet");
  await page.getByRole("button", { name: "Build a graph…", exact: true }).click();
  const source = page.getByLabel("Source experiment");
  const id = await source.locator("option").filter({hasText:"Without BOS"}).first().getAttribute("value");
  await source.selectOption(id!);
  await expect(page.getByLabel("Graph device", {exact:true})).toHaveValue("cpu");
  await expect(page.getByLabel("Prompt", {exact:true})).toHaveValue("0");
  await expectAccessible(page, "Building a graph");
  await page.getByLabel("Training steps").fill("6");
  await page.getByRole("button", {name:"Fit and trace"}).click();
  await expect(page.getByRole("region", { name: "Cross-layer measurements" })).toContainText("active feature nodes", { timeout:45000 });
  // The finished graph is the page: the keyboard is on its title, and what it adds up from sums to it.
  const title = page.getByRole("heading", { level: 1 });
  await expect(title).toBeFocused();
  await expect(title).toBeInViewport();
  const parts = page.getByLabel(/^Contributions to the logit of/).locator("dd:not([aria-hidden])");
  const values = (await parts.allInnerTexts()).map((v) => Number(v.replace("−", "-")));
  expect(values).toHaveLength(5);
  expect(values.slice(0, 4).reduce((a, b) => a + b)).toBeCloseTo(values[4], 2);
  await page.getByRole("button",{name:/Inspect L\d/}).click();
  await page.getByRole("button",{name:"Back one node"}).click();
  await expectAccessible(page, "Cross-layer measurements");
  await page.getByRole("button",{name:"All graphs"}).click();
  await expectAccessible(page, "Graphs, one saved");
  await saved.click();
  await expect(page.getByRole("region",{name:"Cross-layer measurements"})).toBeVisible();
  await page.getByRole("button",{name:"All graphs"}).click();
  await page.getByRole("button", { name: "Build a graph…", exact: true }).click();
  await page.getByLabel("Training steps").fill("7");
  await page.getByLabel("Transcoder checkpoint").selectOption({index:1});
  await expect(page.getByLabel("Training steps")).toHaveValue("6");
  await expect(page.getByLabel("Training steps")).toBeDisabled();
  await page.getByRole("button",{name:"Trace with checkpoint"}).click();
  await expect(title).toBeFocused({timeout:45000});
  await page.getByRole("button",{name:"All graphs"}).click();
  await expect(saved).toHaveCount(2);
  // The replay is offered beside Rerun, on the run's results.
  await page.goto(`/#/results/${id}`);
  await page.getByRole("main").getByRole("button",{name:"More",exact:true}).click();
  await page.getByRole("menuitem",{name:"Distributed replay…"}).click();
  for (const label of ["First layers", "Last layers"]) {
    await expect(page.getByLabel(label, {exact:true})).toHaveValue("cpu");
  }
  await expectAccessible(page, "Distributed replay");
  await page.getByLabel("Local stages").selectOption("3");
  await expect(page.getByLabel("Stage 3")).toHaveValue("cpu");
  await page.getByLabel("Local stages").selectOption("2");
  await page.getByLabel("Rows per microbatch").fill("0");
  await expect(page.getByRole("button",{name:"Replay on two stages"})).toBeDisabled();
  await page.getByLabel("Rows per microbatch").fill("2");
  const sent = page.waitForRequest(req => req.url().endsWith("/pipeline"));
  await page.getByRole("button",{name:"Replay on two stages"}).click();
  expect((await sent).postDataJSON()).toEqual({devices:["cpu","cpu"],microbatch_size:2});
  await expect(page.getByRole("main")).toContainText("Without BOS · pipeline",{timeout:60000});
  await expect(page.getByRole("main").getByText(/preference flips/).first()).toBeVisible({timeout:60000});
  await expect(page.getByRole("main").getByRole("button",{name:"More",exact:true})).toBeVisible();
});
