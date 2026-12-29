// What Compare says about a site and its scale, in words.
import type { Comparison, Spec } from "../api/types";

/** What the B − A figure of the selected site is, or why there is none. `refused` says the runs
 * can't be compared, and `finished` that both have ended. */
export function differenceCaption(
  { comparison, diff, refused, finished }: { comparison: Comparison | null; diff: number | undefined; refused: boolean; finished: boolean },
): string {
  if (diff !== undefined) return "B − A, the difference of the two means";
  if (comparison) return "B − A: only one run measured this site.";
  if (refused) return "B − A: not computed for these runs.";
  return finished ? "B − A: being computed." : "B − A: shown once both runs have finished.";
}

/** The name of a scale both runs share: their measure, or each run's own when they differ. */
export function sharedScaleLabel(a: string, b: string): string {
  return a === b ? `${a} (shared scale)` : `A: ${a.toLowerCase()} · B: ${b.toLowerCase()} (shared scale)`;
}

/** What run B, a verification of run A, checks of it: A's estimates by patching the strongest on the
 * same prompts, an edge attribution's edges by path patching, or the strongest heads of A on other
 * prompts. Null for any other pair, such as a frozen circuit: those are two runs to compare. */
export type Check = "estimates" | "edges" | "fresh";

export function checkOf(a: Spec, b: Spec): Check | null {
  if (b.experiment.kind === "path_patching") return "edges";
  if (b.scope.kind !== "sites") return null;
  if (a.dataset.sha256 !== b.dataset.sha256) return "fresh";
  return a.experiment.kind === "attribution_patching" ? "estimates" : null;
}

/** The title and the sentence under it for a check. */
export function checkWords(check: Check, a: Spec): { title: string; subtitle: string } {
  if (check === "fresh") return {
    title: "The strongest heads on other prompts",
    subtitle: `A ${a.experiment.kind === "attribution_patching" ? "estimates" : "patches"} every head. B patches the strongest of them on other prompts. Heads whose conclusion changes are flagged.`,
  };
  return {
    title: "Estimates checked by patching",
    subtitle: check === "edges"
      ? "A estimates every edge to first order; B path-patches the strongest of them, one at a time. Where they disagree, the estimate is flagged."
      : "A estimates every site to first order; B patches the strongest of them for real. Where they disagree, the estimate is flagged.",
  };
}
