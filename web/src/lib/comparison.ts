// What Compare says about a site and its scale, in words.
import type { Comparison } from "../api/types";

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
