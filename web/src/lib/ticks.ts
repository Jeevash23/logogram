import { scaleLinear } from "d3-scale";

import { num } from "./format";

/** A probability axis from 0 to a round number at or above the largest value (100% at most), with
 * round ticks and as many decimals of a percentage as their step needs. */
export function probabilityAxis(largest: number): { max: number; ticks: number[]; digits: number } {
  const axis = scaleLinear().domain([0, Math.min(1, Math.max(0.01, largest))]).nice(4);
  const max = Math.min(1, axis.domain()[1]);
  const ticks = axis.ticks(4).filter((t) => t <= max);
  const step = (ticks[1] - ticks[0]) * 100;
  return { max, ticks, digits: Math.max(0, -Math.floor(Math.log10(step) + 1e-9)) };
}

/** An axis in logits around zero: from a round number at or below the smallest value to one at or
 * above the largest, zero always on it, with round ticks and the decimals their step needs. */
export function logitAxis(values: number[]): { min: number; max: number; ticks: number[]; digits: number } {
  const finite = values.filter(Number.isFinite);
  const [lo, hi] = [Math.min(0, ...finite), Math.max(0, ...finite)];
  // Differences of a hundredth of a logit are as good as none, and don't get to fill the plot.
  const least = 0.1;
  const axis = scaleLinear().domain(hi - lo < least ? [Math.min(lo, -least / 2), Math.max(hi, least / 2)] : [lo, hi]).nice(5);
  const [min, max] = axis.domain();
  const ticks = axis.ticks(5);
  return { min, max, ticks, digits: Math.max(0, -Math.floor(Math.log10(ticks[1] - ticks[0]) + 1e-9)) };
}

/** About `count` round ticks between two values, each with its label. The decimals come from the ticks
 * drawn: a label made for another number of ticks can round two of them to the same number. */
export function labelledTicks(lo: number, hi: number, count: number): { value: number; text: string }[] {
  const scale = scaleLinear().domain([lo, hi]);
  const text = scale.tickFormat(count);
  return scale.ticks(count).map((value) => ({ value, text: text(value) }));
}

/** Three or four round ticks between two values (zero, when it is between them, always one): few
 * enough to stay apart under a narrow plot. Each has its label, with the decimals the step needs. */
export function fewTicks(lo: number, hi: number, most = 4): { value: number; text: string }[] {
  const scale = scaleLinear().domain([lo, hi]);
  const all = scale.ticks(6);
  const zero = Math.max(0, all.findIndex((t) => t === 0));
  let kept = all;
  for (let every = 2; kept.length > most; every++) kept = all.filter((_, i) => (i - zero) % every === 0);
  const step = kept.length > 1 ? kept[1] - kept[0] : 1;
  let digits = 0;
  while (digits < 12 && Math.abs(step * 10 ** digits - Math.round(step * 10 ** digits)) > 1e-6) digits++;
  return kept.map((value) => ({ value, text: num(value, digits) }));
}
