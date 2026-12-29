import { baselineWarning } from "./thresholds";
import type { RunDetail } from "../api/types";
import { divergingScale, inkScale, niceBound, SCALE_FLOOR, textOn } from "./color";
import { chatTemplateText, experimentText, measureWords, scopeText } from "./spec";

export function downloadBlob(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/** Render an export with a fixed light background, full axis labels and a symmetric legend. */
export async function exportFigure(run: RunDetail, metric: "effect" | "delta", unit: boolean) {
  const summary = run.summary;
  if (!summary) throw new Error("Select a finished run to export a figure.");
  await document.fonts.ready;
  const { layout, sites } = summary;
  const { model, tokenization } = run.spec;
  // A run that stopped early says how far it got, on a line of its own below the rest.
  const partial = summary.partial ?? null;
  const cell = 44;
  const left = 210;
  const warning = baselineWarning(summary.warnings);
  const top = warning ? 216 : 190;
  const width = Math.max(960, left + layout.cols.length * cell + 32);
  const bottom = top + layout.rows.length * cell + 170;
  const height = bottom + (partial ? 25 : 0);
  // Browser canvas limits vary. Keep a large sweep readable in the CSV without silently
  // clipping a figure or exhausting memory while allocating its backing store.
  if (width * height > 16_000_000 || width > 12000 || height > 12000) throw new Error("This sweep is too large for one figure. Export its per-prompt CSV or run a smaller scope.");
  const canvas = document.createElement("canvas");
  const resolution = width * height < 4_000_000 ? 2 : 1;
  canvas.width = width * resolution;
  canvas.height = height * resolution;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("Your browser couldn't create the figure canvas.");
  ctx.scale(resolution, resolution);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, width, height);
  ctx.fillStyle = "#1c2226";
  const font = '"Instrument Sans Variable", "Instrument Sans", sans-serif';
  ctx.font = `600 23px ${font}`;
  ctx.fillText(run.listing?.title || run.spec.name, 28, 38, width - 56); // a title given to the run, or its spec's name
  ctx.font = `14px ${font}`;
  ctx.fillText(`${experimentText(run.spec.experiment)} · ${scopeText(run.spec.scope)}`, 28, 66, width - 56);
  // A local model has no revision: the hash of the files it loads pins it.
  const files = model.source === "local" ? `, local files ${(model.sha256 ?? "").slice(0, 12)}` : ` @ ${model.revision ?? "unpinned"}`;
  ctx.fillText(`${model.id}${files} · ${model.dtype} · n = ${summary.n_prompts}`, 28, 88, width - 56);
  const words = measureWords(run.spec.experiment, summary.metric);
  ctx.fillText(`${layout.row_title} × ${layout.col_title} · ${metric === "effect" ? words.effect : words.delta} · mean over prompts`, 28, 110, width - 56);
  if (warning) {
    ctx.font = `600 14px ${font}`;
    ctx.fillText(warning, 28, 134, width - 56);
  }
  // A probe's held-out accuracy isn't an effect: it is drawn in ink, from 0 to 1.
  const accuracy = summary.measure === "probe";
  const bound = accuracy || (unit && metric === "effect") ? 1 : niceBound(sites.map((s) => s[metric].mean), SCALE_FLOOR[metric]);
  const color = accuracy ? inkScale(1, "light") : divergingScale(bound, "light");
  ctx.font = `13px ${font}`;
  layout.rows.forEach((row, r) => { ctx.fillStyle = "#1c2226"; ctx.textAlign = "right"; ctx.fillText(row.label, left - 14, top + r * cell + 27, left - 28); });
  layout.cols.forEach((col, c) => {
    ctx.save(); ctx.translate(left + c * cell + 24, top - 10); ctx.rotate(-Math.PI / 4); ctx.textAlign = "left";
    ctx.fillText(col.label, 0, 0, 92); ctx.restore();
  });
  for (const site of sites) {
    const value = site[metric].mean;
    const fill = color(value);
    ctx.fillStyle = fill;
    const x = left + site.col * cell, y = top + site.row * cell;
    ctx.fillRect(x, y, cell - 2, cell - 2);
    ctx.fillStyle = textOn(fill);
    ctx.textAlign = "center";
    ctx.font = `12px ${font}`;
    ctx.fillText(value === null ? "∅" : value.toFixed(2), x + (cell - 2) / 2, y + 26, cell - 6);
  }
  const legendY = bottom - 122;
  for (let x = 0; x < 300; x++) { ctx.fillStyle = color(accuracy ? x / 299 : bound * (2 * x / 299 - 1)); ctx.fillRect(28 + x, legendY, 1, 14); }
  ctx.fillStyle = "#1c2226"; ctx.font = `13px ${font}`; ctx.textAlign = "left";
  ctx.fillText(accuracy ? "0" : String(-bound), 28, legendY + 34); ctx.fillText(accuracy ? "0.5" : "0", 174, legendY + 34);
  ctx.textAlign = "right"; ctx.fillText(String(bound), 328, legendY + 34); ctx.textAlign = "left";
  // In a chat template, the template writes the beginning of each prompt: whether BOS is added
  // doesn't apply.
  const template = tokenization.chat_template;
  const templateSha = summary.chat_template?.sha256 ?? run.manifest?.chat_template?.sha256;
  const reading = template
    ? `Prompts ${chatTemplateText(template)}${templateSha ? ` (template SHA-256 ${templateSha.slice(0, 12)})` : ""}`
    : `BOS ${tokenization.prepend_bos ? "on" : "off"}`;
  ctx.fillText(`${reading} · batch ${run.spec.execution.batch_size} · ${summary.statistics.ci * 100}% CI, ${summary.statistics.bootstrap} resamples, seed ${summary.statistics.seed}`, 28, bottom - 55, width - 56);
  ctx.fillText(`Run ${run.id} · ∅ undefined · ${accuracy ? "held-out accuracy from 0 to 1" : `colors clipped at ±${bound}`}; full values and intervals in the saved results`, 28, bottom - 30, width - 56);
  if (partial) {
    const ended = partial.status === "failed" ? "failed" : "was cancelled";
    const rest = partial.unit === "prompts" ? "" : "; nothing is drawn for the rest";
    ctx.fillText(`${partial.note} The run ${ended} before the end${rest}.`, 28, bottom - 5, width - 56);
  }
  const blob = await new Promise<Blob>((resolve, reject) => canvas.toBlob((result) => result ? resolve(result) : reject(new Error("The figure could not be encoded.")), "image/png"));
  downloadBlob(blob, `${run.id}-${metric}.png`);
}
