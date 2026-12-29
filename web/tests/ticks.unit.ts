import { expect, test } from "@playwright/test";

import { num, pct } from "../src/lib/format";
import { fewTicks, labelledTicks, logitAxis, probabilityAxis } from "../src/lib/ticks";

test("a probability axis has round ticks that cover the data", () => {
  const labels = (largest: number) => {
    const { max, ticks, digits } = probabilityAxis(largest);
    expect(max).toBeGreaterThanOrEqual(Math.min(1, largest));
    return ticks.map((t) => pct(t, digits));
  };
  expect(labels(0.937)).toEqual(["0%", "20%", "40%", "60%", "80%", "100%"]);
  expect(labels(1)).toEqual(["0%", "20%", "40%", "60%", "80%", "100%"]);
  expect(labels(0.27)).toEqual(["0%", "10%", "20%", "30%"]);
  expect(labels(0.0132)).toEqual(["0.0%", "0.5%", "1.0%", "1.5%"]);
  expect(labels(0)).toEqual(["0.0%", "0.2%", "0.4%", "0.6%", "0.8%", "1.0%"]);
});

test("a narrow plot gets three or four round ticks, zero among them", () => {
  const labels = (lo: number, hi: number) => fewTicks(lo, hi).map((t) => t.text);
  expect(labels(-0.65, 0.5)).toEqual(["−0.4", "0.0", "0.4"]);
  expect(labels(0, 0.33)).toEqual(["0.0", "0.1", "0.2", "0.3"]);
  expect(labels(-5.4, 5.6)).toEqual(["−4", "0", "4"]);
  for (const [lo, hi] of [[-1, 0], [0, 1], [-0.03, 0.9], [-12, 3], [0, 0.007]]) {
    const n = labels(lo, hi).length;
    expect(n, `${lo} to ${hi}`).toBeGreaterThanOrEqual(3);
    expect(n).toBeLessThanOrEqual(4);
  }
});

test("a logit axis covers the data on round numbers, with zero on it", () => {
  const labels = (values: number[]) => {
    const { min, max, ticks, digits } = logitAxis(values);
    expect(min).toBeLessThanOrEqual(Math.min(0, ...values));
    expect(max).toBeGreaterThanOrEqual(Math.max(0, ...values));
    expect(ticks).toContain(0);
    return ticks.map((t) => num(t, digits));
  };
  // The reviewer's GPT-2 prompt, and one side of zero only.
  expect(labels([-1.39, -1.558, -0.877, 0.292, 0.868])).toEqual(["−2.0", "−1.5", "−1.0", "−0.5", "0.0", "0.5", "1.0"]);
  expect(labels([1.2, 5.9])).toEqual(["0", "1", "2", "3", "4", "5", "6"]);
  // No difference stays a flat line in the middle.
  expect(logitAxis([0, 0, 0])).toMatchObject({ min: -0.06, max: 0.06 });
});

test("every tick of an axis has its own number, whatever the count", () => {
  // Seven ticks labelled with the decimals of six read −2, −1, −1, 0, 1, 1, 2, 2, 3.
  expect(labelledTicks(-1.8, 2.7, 7).map((t) => t.text)).toEqual(["−1.5", "−1.0", "−0.5", "0.0", "0.5", "1.0", "1.5", "2.0", "2.5"]);
  for (const [lo, hi] of [[-1.8, 2.7], [-0.57, 0.43], [-27, 24], [-0.44, 0.46], [0, 0.007], [-1, 2]]) {
    for (let count = 3; count <= 16; count++) {
      const ticks = labelledTicks(lo, hi, count);
      for (const t of ticks) expect(Number(t.text.replace("−", "-")), `${lo} to ${hi}, ${count}`).toBeCloseTo(t.value, 9);
    }
  }
});
