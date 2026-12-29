import { expect, test } from "@playwright/test";
import type { Comparison, Spec } from "../src/api/types";
import { checkOf, checkWords, differenceCaption, sharedScaleLabel } from "../src/lib/comparison";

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

test("a verification says what it checks: estimates, or a finding on other prompts", () => {
  const spec = (kind: string, sha256: string, scope = "heads") => ({ experiment: { kind }, scope: { kind: scope }, dataset: { sha256 } }) as unknown as Spec;
  const patched = spec("activation_patching", "one");
  const estimated = spec("attribution_patching", "one");
  expect(checkOf(estimated, spec("activation_patching", "one", "sites"))).toBe("estimates");
  expect(checkOf(patched, spec("activation_patching", "two", "sites"))).toBe("fresh");
  expect(checkOf(estimated, spec("activation_patching", "two", "sites"))).toBe("fresh");
  expect(checkOf(spec("edge_attribution", "one", "graph"), spec("path_patching", "one", "edges"))).toBe("edges");
  // A frozen circuit is not an estimate checked by patching.
  expect(checkOf(patched, spec("activation_patching", "one", "site_sets"))).toBeNull();
  // A patched sweep is never called an estimate.
  expect(checkWords("fresh", patched).subtitle).toContain("A patches every head.");
  expect(checkWords("fresh", estimated).subtitle).toContain("A estimates every head.");
});
