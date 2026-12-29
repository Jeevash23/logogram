import { expect, test } from "@playwright/test";

import type { RunDetail } from "../src/api/types";
import { directPair } from "../src/lib/comparison";
import { nextPoint, placeLabels } from "../src/lib/scatter";

const box = (l: { x: number; y: number; anchor: string }, width: number) => {
  const x0 = l.anchor === "start" ? l.x : l.anchor === "end" ? l.x - width : l.x - width / 2;
  return { x0, x1: x0 + width, y0: l.y - 6, y1: l.y + 6 };
};

test("labels keep clear of each other, of the other dots and of the edge", () => {
  const spots = [{ x: 100, y: 100 }, { x: 108, y: 97 }, { x: 196, y: 50 }, { x: 60, y: 4 }];
  const placed = placeLabels(spots.map((_, at) => ({ at, width: 40 })), spots, { width: 200, height: 200 });
  const boxes = placed.map((l) => box(l, 40));
  for (let i = 0; i < boxes.length; i++) {
    const a = boxes[i];
    expect(a.x0 >= 0 && a.x1 <= 200 && a.y0 >= 0 && a.y1 <= 200, `label ${i} is inside`).toBe(true);
    for (let j = 0; j < i; j++) {
      const b = boxes[j];
      expect(a.x0 < b.x1 && b.x0 < a.x1 && a.y0 < b.y1 && b.y0 < a.y1, `labels ${j} and ${i} overlap`).toBe(false);
    }
    for (const [k, s] of spots.entries()) if (k !== i) expect(s.x > a.x0 && s.x < a.x1 && s.y > a.y0 && s.y < a.y1).toBe(false);
  }
});

test("keys move to the next point across or up, and stay at the ends", () => {
  const points = [{ x: 0, y: 5 }, { x: 2, y: 1 }, { x: 1, y: 3 }];
  expect([nextPoint(points, 0, "ArrowRight"), nextPoint(points, 2, "ArrowRight"), nextPoint(points, 1, "ArrowRight")]).toEqual([2, 1, 1]);
  expect([nextPoint(points, 1, "ArrowUp"), nextPoint(points, 0, "ArrowUp"), nextPoint(points, 0, "ArrowDown")]).toEqual([2, 0, 2]);
  expect([nextPoint(points, 2, "Home"), nextPoint(points, 2, "End"), nextPoint(points, 0, "Enter")]).toEqual([0, 1, null]);
});

test("a direct attribution pairs with patching or ablation of every head, in either order", () => {
  const run = (kind: string, layout = "heads") => ({ spec: { experiment: { kind } }, summary: { layout: { kind: layout } } }) as unknown as RunDetail;
  const [direct, patch] = [run("direct_logit_attribution"), run("activation_patching")];
  expect(directPair(patch, direct)).toEqual({ direct: direct.spec, total: patch.spec });
  expect(directPair(direct, run("ablation"))?.total.experiment.kind).toBe("ablation");
  // An estimate isn't a total effect, two of one kind aren't a pair, and other sites aren't heads.
  expect(directPair(direct, run("attribution_patching"))).toBeNull();
  expect(directPair(patch, patch)).toBeNull();
  expect(directPair(direct, run("activation_patching", "layer_position"))).toBeNull();
  expect(directPair(direct, { ...patch, summary: null })).toBeNull();
});
