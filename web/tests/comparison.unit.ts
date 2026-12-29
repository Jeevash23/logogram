import { expect, test } from "@playwright/test";
import type { Comparison } from "../src/api/types";
import { differenceCaption, sharedScaleLabel } from "../src/lib/comparison";

test("the difference of a site says why it is missing", () => {
  const none = { comparison: null, diff: undefined, refused: false, finished: false };
  expect(differenceCaption(none)).toBe("B − A: shown once both runs have finished.");
  expect(differenceCaption({ ...none, finished: true })).toBe("B − A: being computed.");
  expect(differenceCaption({ ...none, finished: true, refused: true })).toBe("B − A: not computed for these runs.");
  const comparison = {} as Comparison;
  expect(differenceCaption({ ...none, finished: true, comparison })).toBe("B − A: only one run measured this site.");
  expect(differenceCaption({ ...none, finished: true, comparison, diff: 0 })).toBe("B − A, the difference of the two means");
});

test("a shared scale names each run's own measure when they differ", () => {
  expect(sharedScaleLabel("Normalized effect", "Normalized effect")).toBe("Normalized effect (shared scale)");
  expect(sharedScaleLabel("Normalized effect", "Share of logit diff")).toBe("A: normalized effect · B: share of logit diff (shared scale)");
});
