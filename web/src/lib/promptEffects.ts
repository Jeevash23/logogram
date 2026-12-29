// Effects by prompt: which order the prompts stand in, and the columns that gives.
import type { EffectsByPrompt } from "../api/types";
import { niceBound } from "./color";
import { count, num, plural } from "./format";

/** Prompts drawn one by one at most. Past it a cell is too narrow to point at, and only means are drawn. */
export const PROMPTS_DRAWN = 400;

/** How the prompts are ordered: by a field of their meta, by their clean minus corrupt score, or as
 * they stand in the dataset. */
export type PromptOrder = `field:${string}` | "gap" | "index";

export interface PromptColumn {
  key: string;
  label: string;
  /** Its place among the prompts, for a prompt's column. */
  prompt?: number;
  /** Its place among the field's groups, for a mean's column (-1 for the mean over every prompt). */
  mean?: number;
}

export interface PromptArrangement {
  cols: PromptColumn[];
  groups: { label: string; from: number; column?: string; wide?: boolean }[];
}

/** The orders a run offers, the first of them the one shown at first: its first field that sorts the
 * prompts into groups, else the gap, else the dataset's own order. */
export function promptOrders(data: EffectsByPrompt): { value: PromptOrder; label: string }[] {
  const gaps = data.gaps.every((g) => g !== null);
  return [
    ...data.fields.map((f) => ({ value: `field:${f.name}` as PromptOrder, label: f.name })),
    ...(gaps ? [{ value: "gap" as PromptOrder, label: "clean − corrupt gap" }] : []),
    { value: "index", label: "number in the dataset" },
  ];
}

/** The columns in an order: the means first, then the prompts, group by group for a field. */
export function arrangePrompts(data: EffectsByPrompt, order: PromptOrder): PromptArrangement {
  const drawn = data.prompts.length <= PROMPTS_DRAWN;
  const all = data.prompts.map((_, i) => i);
  const column = (i: number): PromptColumn => ({ key: `p${data.prompts[i]}`, label: String(data.prompts[i]), prompt: i });
  const field = data.fields.find((f) => order === `field:${f.name}`);
  if (field) {
    const cols: PromptColumn[] = field.groups.map((g, i) => ({ key: `m${i}`, label: g.name, mean: i }));
    const groups: PromptArrangement["groups"] = [{ label: "Group means", from: 0, wide: true }];
    if (drawn) {
      for (const group of field.groups) {
        groups.push({ label: `${group.name} · n = ${count(group.n)}`, from: cols.length, column: "prompt" });
        cols.push(...all.filter((i) => field.values[i] === group.name).map(column));
      }
    }
    return { cols, groups };
  }
  const cols: PromptColumn[] = [{ key: "mean", label: "all", mean: -1 }];
  const groups: PromptArrangement["groups"] = [{ label: "Mean", from: 0, wide: true }];
  if (drawn) {
    const byGap = order === "gap";
    const sorted = byGap ? [...all].sort((a, b) => (data.gaps[a] ?? 0) - (data.gaps[b] ?? 0)) : all;
    const ends = [data.gaps[sorted[0]], data.gaps[sorted[sorted.length - 1]]].map((g) => num(g, 1));
    groups.push({ label: byGap ? `From the smallest gap, ${ends[0]}, to the largest, ${ends[1]}` : plural(all.length, "prompt"), from: 1, column: "prompt" });
    cols.push(...sorted.map(column));
  }
  return { cols, groups };
}

/** The value of a column at a site: a prompt's, a group's mean, or the site's own mean. */
export function promptValue(data: EffectsByPrompt, order: PromptOrder, row: number, col: PromptColumn): number | undefined {
  if (col.prompt !== undefined) return data.values[row][col.prompt] ?? undefined;
  if (col.mean === -1) return data.sites[row][data.value].mean ?? undefined;
  const field = data.fields.find((f) => order === `field:${f.name}`);
  return field?.groups[col.mean ?? 0]?.means[row].mean ?? undefined;
}

/** The values the map draws: every prompt's, or only the means where the prompts are too many. The
 * scale is theirs, since values nobody sees would leave the means pale. */
export function drawnValues(data: EffectsByPrompt, order: PromptOrder, cols: PromptColumn[]): (number | null)[][] {
  if (data.prompts.length <= PROMPTS_DRAWN) return data.values;
  return data.sites.map((_, row) => cols.map((c) => promptValue(data, order, row, c) ?? null));
}

/** The end of the color scale: a round number at or above the largest value, unless a few values are
 * so far out that they would leave the rest without color. Those are counted, so it can be said. */
export function promptBound(values: (number | null)[][], floor: number): { bound: number; beyond: number } {
  const sizes = values.flat().flatMap((v) => (v === null ? [] : [Math.abs(v)])).sort((a, b) => a - b);
  if (sizes.length === 0) return { bound: niceBound([], floor), beyond: 0 };
  // Up to twenty values this is the largest: one in so few isn't a rare one.
  const usual = sizes[Math.ceil(0.95 * (sizes.length - 1))];
  const largest = sizes[sizes.length - 1];
  const bound = niceBound([largest > 4 * usual ? Math.max(usual, floor) : largest], floor);
  return { bound, beyond: beyondBound(values, bound) };
}

/** How many values lie past the ends of a scale. */
export function beyondBound(values: (number | null)[][], bound: number): number {
  return values.flat().filter((v) => v !== null && Math.abs(v) > bound + 1e-9).length;
}
