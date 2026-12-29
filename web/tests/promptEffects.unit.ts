import { expect, test } from "@playwright/test";

import type { EffectsByPrompt, SiteResult } from "../src/api/types";
import { arrangePrompts, drawnValues, promptBound, promptOrders, promptValue, PROMPTS_DRAWN } from "../src/lib/promptEffects";

const mean = (m: number) => ({ mean: m, lo: null, hi: null });
/** Two sites on prompts 3, 5, 8 and 9, which two templates share. */
const data: EffectsByPrompt = {
  run_id: "r",
  value: "effect",
  sites: [{ index: 7, label: "L0 H7", effect: mean(0.5), delta: mean(1) }, { index: 2, label: "L0 H2", effect: mean(-0.1), delta: mean(-0.2) }] as unknown as SiteResult[],
  prompts: [3, 5, 8, 9],
  values: [[1, 0, 1, 0], [-0.1, -0.1, null, -0.1]],
  gaps: [2, 0.5, 4, 3],
  fields: [{ name: "template", values: ["went", "got", "went", "got"], groups: [
    { name: "went", n: 2, gap: 3, means: [mean(1), mean(-0.1)] },
    { name: "got", n: 2, gap: 1.75, means: [mean(0), mean(-0.1)] },
  ] }],
  dataset_available: true,
};

test("prompts stand in the groups of a field, after the groups' means", () => {
  const { cols, groups } = arrangePrompts(data, "field:template");
  expect(cols.map((c) => c.label)).toEqual(["went", "got", "3", "8", "5", "9"]);
  expect(groups.map((g) => [g.label, g.from, !!g.wide])).toEqual([["Group means", 0, true], ["went · n = 2", 2, false], ["got · n = 2", 4, false]]);
  expect(cols.map((c) => promptValue(data, "field:template", 0, c))).toEqual([1, 0, 1, 1, 0, 0]);
  // A prompt without a value has no cell.
  expect(cols.map((c) => promptValue(data, "field:template", 1, c))).toEqual([-0.1, -0.1, -0.1, undefined, -0.1, -0.1]);
});

test("prompts can stand by their gap or by their number, after the mean of all of them", () => {
  const byGap = arrangePrompts(data, "gap");
  expect(byGap.cols.map((c) => c.label)).toEqual(["all", "5", "3", "9", "8"]);
  expect(byGap.groups[1].label).toBe("From the smallest gap, 0.5, to the largest, 4.0");
  expect(byGap.cols.map((c) => promptValue(data, "gap", 0, c))).toEqual([0.5, 0, 1, 0, 1]);
  expect(arrangePrompts(data, "index").cols.map((c) => c.label)).toEqual(["all", "3", "5", "8", "9"]);
  expect(promptOrders(data).map((o) => o.value)).toEqual(["field:template", "gap", "index"]);
  // A direct attribution has no gap, and prompts that can't be read have no fields.
  expect(promptOrders({ ...data, gaps: [null, null, null, null], fields: [] }).map((o) => o.value)).toEqual(["index"]);
});

test("a run with too many prompts to draw keeps its means", () => {
  const n = PROMPTS_DRAWN + 1;
  const many = { ...data, prompts: Array.from({ length: n }, (_, i) => i), gaps: Array(n).fill(1), values: [Array(n).fill(1), Array(n).fill(0)], fields: [] };
  const { cols } = arrangePrompts(many, "index");
  expect(cols.map((c) => c.label)).toEqual(["all"]);
  // The scale is that of the means drawn, not of the values left out.
  expect(drawnValues(many, "index", cols)).toEqual([[0.5], [-0.1]]);
  expect(promptBound(drawnValues(many, "index", cols), 0.1)).toEqual({ bound: 0.5, beyond: 0 });
  expect(drawnValues(data, "index", arrangePrompts(data, "index").cols)).toBe(data.values);
});

test("one far value doesn't take the color from the others, and is counted", () => {
  expect(promptBound(data.values, 0.1)).toEqual({ bound: 1, beyond: 0 });
  const row = Array.from({ length: 40 }, (_, i) => (i === 0 ? 50 : 0.2));
  expect(promptBound([row], 0.1)).toEqual({ bound: 0.2, beyond: 1 });
  // Among a few values the largest sets the scale.
  expect(promptBound([[50, 0.2, 0.2]], 0.1)).toEqual({ bound: 50, beyond: 0 });
  expect(promptBound([[null]], 0.1)).toEqual({ bound: 0.1, beyond: 0 });
});
