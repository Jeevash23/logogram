import { useCallback, useEffect, useMemo, useState } from "react";

import { api } from "../api/client";
import type { EffectsByPrompt, SiteResult } from "../api/types";
import { Heatmap, type Axis } from "../components/Heatmap/Heatmap";
import { ScaleBar } from "../components/Heatmap/ScaleBar";
import { Select, Spinner } from "../components/ui";
import { divergingScale, SCALE_FLOOR, type ResolvedTheme } from "../lib/color";
import { ci, count, num, plural, signed } from "../lib/format";
import { arrangePrompts, beyondBound, drawnValues, promptBound, promptOrders, promptValue, PROMPTS_DRAWN, type PromptOrder } from "../lib/promptEffects";
import { findSite, selectionOfSite } from "../lib/sites";
import { useStore } from "../store/app";
import s from "./views.module.css";
import p from "./PromptEffects.module.css";

/** The strongest sites of a run prompt by prompt, so that a mean carried by one kind of prompt shows.
 * The prompts stand in the groups their meta puts them in, with each group's mean beside them. */
export function PromptEffects({ runId, value, effectLabel, short, theme, ciLevel, unit }: {
  runId: string;
  /** Which value the map above shows. */
  value: "effect" | "delta";
  effectLabel: string;
  /** The run's metric, as a label. */
  short: string;
  theme: ResolvedTheme;
  ciLevel: number;
  /** The map above keeps its scale to ±1. */
  unit: boolean;
}) {
  const [data, setData] = useState<EffectsByPrompt | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [order, setOrder] = useState<PromptOrder | null>(null);
  const selection = useStore((st) => st.selection);
  const promptIndex = useStore((st) => st.promptIndex);
  useEffect(() => {
    let cancelled = false;
    setError(null);
    api.effectsByPrompt(runId, value).then(
      (d) => !cancelled && setData(d),
      (e: Error) => {
        if (!cancelled) {
          setData(null);
          setError(e.message);
        }
      },
    );
    return () => {
      cancelled = true;
    };
  }, [runId, value]);
  const shown = data?.run_id === runId && data.value === value ? data : null;

  const orders = useMemo(() => (shown ? promptOrders(shown) : []), [shown]);
  const by = order && orders.some((o) => o.value === order) ? order : orders[0]?.value ?? "index";
  const arranged = useMemo(() => (shown ? arrangePrompts(shown, by) : null), [shown, by]);
  const rows: Axis[] = useMemo(() => shown?.sites.map((x) => ({ key: String(x.index), label: x.label })) ?? [], [shown]);
  const scale = useMemo(() => {
    if (!shown || !arranged) return { bound: 1, beyond: 0, of: 0 };
    const drawn = drawnValues(shown, by, arranged.cols);
    const of = drawn.flat().filter((v) => v !== null).length;
    return unit && shown.value === "effect" ? { bound: 1, beyond: beyondBound(drawn, 1), of } : { ...promptBound(drawn, SCALE_FLOOR[shown.value]), of };
  }, [shown, arranged, by, unit]);
  const color = useMemo(() => divergingScale(scale.bound, theme), [scale.bound, theme]);
  const cell = useCallback((r: number, c: number) => (shown && arranged ? promptValue(shown, by, r, arranged.cols[c]) : undefined), [shown, arranged, by]);
  const choose = useCallback((r: number, c: number) => {
    if (!shown || !arranged) return;
    const st = useStore.getState();
    st.select(selectionOfSite(shown.sites[r]));
    const at = arranged.cols[c].prompt;
    if (at !== undefined) st.setPromptIndex(shown.prompts[at]);
  }, [shown, arranged]);
  const field = shown?.fields.find((f) => by === `field:${f.name}`) ?? null;
  const tooltip = useCallback((r: number, c: number) => {
    if (!shown || !arranged) return null;
    const col = arranged.cols[c];
    const v = signed(promptValue(shown, by, r, col), 3);
    const name = <div style={{ fontWeight: 650 }}>{shown.sites[r].label}</div>;
    if (col.prompt === undefined) {
      const stat = col.mean === -1 ? shown.sites[r][shown.value] : field?.groups[col.mean ?? 0].means[r];
      return <>{name}<div>{col.mean === -1 ? "Mean of every prompt" : `Mean of ${col.label}`} {v}</div><div style={{ opacity: 0.72 }}>{stat?.lo != null ? `${ciLevel}% CI ${ci(stat.lo, stat.hi)}` : "No interval"}</div></>;
    }
    const gap = shown.gaps[col.prompt];
    return <>{name}<div>Prompt {col.label} {v}</div>{gap !== null && <div style={{ opacity: 0.72 }}>clean − corrupt {short} {signed(gap)}</div>}</>;
  }, [shown, arranged, by, field, ciLevel, short]);

  const chosen = shown ? shown.sites.findIndex((x) => x.index === findSite(shown.sites, selection)?.index) : -1;
  const column = arranged?.cols.findIndex((c) => c.prompt !== undefined && shown?.prompts[c.prompt] === promptIndex) ?? -1;
  const selected = useMemo(() => (chosen >= 0 && column >= 0 ? { r: chosen, c: column } : null), [chosen, column]);

  if (error) return <Section><p className={s.small}>{error}</p></Section>;
  if (!shown || !arranged) return <Section><p className={s.small}><Spinner /> Reading the prompts…</p></Section>;
  // One prompt has nothing to be compared with.
  if (shown.prompts.length < 2) return null;
  const all = shown.prompts.length;
  return (
    <Section note={`The ${plural(shown.sites.length, "site")} with the largest mean.${field ? " Group means are descriptive." : ""}`}>
      <div className={p.controls}>
        <label className={p.order}>
          Prompts by
          <Select value={by} onChange={(e) => setOrder(e.target.value as PromptOrder)}>
            {orders.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
          </Select>
        </label>
        <span className={p.spacer} />
        <ScaleBar bound={scale.bound} theme={theme} label={effectLabel} />
      </div>
      <Heatmap
        key={by}
        rows={rows}
        cols={arranged.cols}
        groups={arranged.groups}
        value={cell}
        color={color}
        theme={theme}
        rowHeight={24}
        cellMin={4}
        cellMax={40}
        selected={selected}
        onSelect={choose}
        tooltip={tooltip}
        missing="No value"
        format={num}
        ariaLabel="Effects by prompt"
      />
      {scale.beyond > 0 && <p className={s.small}>{plural(scale.beyond, "value")} of {count(scale.of)} {scale.beyond === 1 ? "lies" : "lie"} beyond the ends of the scale and {scale.beyond === 1 ? "has" : "have"} the end color.</p>}
      {all > PROMPTS_DRAWN && <p className={s.small}>{count(all)} prompts are too many to draw one by one. The means are over all of them.</p>}
      {!shown.dataset_available && <p className={s.small}>This run&rsquo;s prompts are gone or have changed since it ran, so they can&rsquo;t be put in groups.</p>}
      {field && <GroupTable site={shown.sites[Math.max(0, chosen)]} row={Math.max(0, chosen)} field={field} effectLabel={effectLabel} short={short} ciLevel={ciLevel} />}
    </Section>
  );
}

function Section({ note, children }: { note?: string; children: React.ReactNode }) {
  return (
    <section className={p.section} aria-label="Effects by prompt">
      <div className={p.head}>
        <h2 className={s.panelTitle}>The strongest effects, prompt by prompt</h2>
        {note && <span className={s.small}>{note}</span>}
      </div>
      {children}
    </section>
  );
}

/** One site's mean in each group, with its interval, beside how far apart the group's clean and
 * corrupt prompts score: a small gap leaves little for a site to move. */
function GroupTable({ site, row, field, effectLabel, short, ciLevel }: {
  site: SiteResult;
  row: number;
  field: EffectsByPrompt["fields"][number];
  effectLabel: string;
  short: string;
  ciLevel: number;
}) {
  const gaps = field.groups.some((g) => g.gap !== null);
  return (
    <table className={`${s.table} ${p.groups}`}>
      <caption>{site.label} by {field.name}</caption>
      <thead>
        <tr>
          <th scope="col">{field.name}</th>
          <th scope="col" className={p.number}>Prompts</th>
          {gaps && <th scope="col" className={p.number}>Clean − corrupt {short}</th>}
          <th scope="col" className={p.number}>{effectLabel}</th>
          <th scope="col" className={p.number}>{ciLevel}% CI</th>
        </tr>
      </thead>
      <tbody>
        {field.groups.map((g) => (
          <tr key={g.name}>
            <th scope="row">{g.name}</th>
            <td className={p.number}>{count(g.n)}</td>
            {gaps && <td className={p.number}>{signed(g.gap)}</td>}
            <td className={p.number}>{signed(g.means[row].mean)}</td>
            <td className={p.number}>{g.means[row].lo === null ? "none" : ci(g.means[row].lo, g.means[row].hi)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}
