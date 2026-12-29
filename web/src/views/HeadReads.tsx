import { useEffect, useMemo, useState } from "react";

import { api } from "../api/client";
import type { HeadReads, SiteResult, Spec } from "../api/types";
import { ScaleBar } from "../components/Heatmap/ScaleBar";
import { Button, Segmented, Select, Spinner } from "../components/ui";
import { inkScale, textOn } from "../lib/color";
import { ci, count, num, plural, signed, visibleToken } from "../lib/format";
import { useAnalysisContext } from "../lib/hooks";
import { useStore } from "../store/app";
import s from "./views.module.css";
import h from "./HeadReads.module.css";

/** How many heads are read, the strongest first. */
const HEADS = 10;
/** Past this many prompts, reading them takes long enough to be asked for. */
const AT_ONCE = 200;

/** Where the strongest heads of a sweep attend: from one token, to the first token and every labelled
 * one. The model reads the prompts again for it, since a run doesn't keep attention. */
export function HeadReadsTable({ results, dataset, n, measured, statistics, effectLabel }: {
  results: SiteResult[];
  /** The run's own copy of its prompts, and how many it reads. */
  dataset: string;
  n: number;
  /** How many prompts its effects are from: fewer, for a run that stopped early. */
  measured: number;
  statistics: Spec["statistics"];
  effectLabel: string;
}) {
  const strongest = useMemo(
    () => results.filter((x) => x.kind === "head" && x.head !== null && x.effect.mean !== null)
      .sort((a, b) => Math.abs(b.effect.mean ?? 0) - Math.abs(a.effect.mean ?? 0))
      .slice(0, HEADS),
    [results],
  );
  const model = useStore((st) => st.model);
  const running = useStore((st) => st.job?.status === "running");
  const theme = useStore((st) => st.theme);
  const selection = useStore((st) => st.selection);
  const context = useAnalysisContext();
  const [which, setWhich] = useState<"clean" | "corrupt">("clean");
  const [query, setQuery] = useState("last");
  const [asked, setAsked] = useState(false);
  const [data, setData] = useState<HeadReads | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const ready = model.state === "ready" && !context.error && !running;
  const go = ready && (asked || n <= AT_ONCE);
  const wanted = JSON.stringify(strongest.map((x) => [x.layer, x.head]));

  useEffect(() => {
    if (!go) return;
    let cancelled = false;
    setLoading(true);
    setError(null);
    api.headReads({ dataset, heads: JSON.parse(wanted) as [number, number][], query, which, statistics, ...context.options }).then(
      (d) => {
        if (cancelled) return;
        setData(d);
        setLoading(false);
      },
      (e: Error) => {
        if (cancelled) return;
        setData(null);
        setError(e.message);
        setLoading(false);
      },
    );
    return () => {
      cancelled = true;
    };
    // The key holds everything the options do.
  }, [go, dataset, wanted, query, which, statistics, context.key]);

  const color = useMemo(() => inkScale(1, theme), [theme]);
  if (strongest.length === 0) return null;
  const labels = data?.columns.filter((c) => c.label).map((c) => c.key) ?? [];
  // One prompt has none, nor have too few clusters or a run that resamples two crossed fields.
  // While another token or prompt is read, the cells wait: the old numbers aren't what the choices say.
  const current = data?.query === query && data.which === which;
  const intervals = data?.cells.some((row) => row.some((x) => x !== null && x.lo !== null));
  const heading = (c: HeadReads["columns"][number]) =>
    c.label ? c.key : c.key === "elsewhere" ? "Elsewhere" : "First token";

  return (
    <section className={h.section} aria-label="What the strongest heads read">
      <div className={h.head}>
        <h2 className={s.panelTitle}>What the strongest heads read</h2>
        <span className={s.small}>Attention shows where a head reads, not what that changes.</span>
      </div>
      {!data && (model.state !== "ready" ? (
        <div className={h.missing}><p className={s.small}>A run doesn&rsquo;t keep attention. Load its model to read it from the prompts.</p><Button size="small" onClick={() => useStore.setState({ modelDialogOpen: true })}>Load a model</Button></div>
      ) : context.error ? <p className={s.small}>{context.error}</p>
        : running ? <p className={s.small}>The model is busy with a run. This is read when it ends.</p>
          : error ? <p className={s.small}>{error}</p>
            : !go ? <div className={h.missing}><p className={s.small}>Reading {plural(n, "prompt")} takes a while.</p><Button size="small" onClick={() => setAsked(true)}>Read their attention</Button></div>
              : <p className={s.small}><Spinner /> Reading the prompts…</p>)}
      {data && labels.length === 0 && <p className={s.small}>These prompts have no labelled positions to read the heads at. A dataset&rsquo;s <code>positions</code> name them.</p>}
      {data && labels.length > 0 && (
        <>
          <div className={h.controls}>
            <label className={h.from}>
              From
              <Select value={query} onChange={(e) => setQuery(e.target.value)}>
                <option value="last">the last token</option>
                {labels.map((l) => <option key={l} value={l}>{l}</option>)}
              </Select>
            </label>
            <Segmented label="Prompts read" value={which} onChange={setWhich} options={[{ value: "clean", label: "Clean" }, { value: "corrupt", label: "Corrupt" }]} />
            <span className={s.small}>{data.n === data.n_total ? plural(data.n, "prompt") : `${count(data.n)} of ${plural(data.n_total, "prompt")}`}{data.n > 1 && (intervals ? `, mean and ${Math.round(data.ci * 100)}% CI` : ", mean without an interval")}{measured < n && `. The effects are from the ${plural(measured, "prompt")} measured before the run stopped`}</span>
            {loading && <Spinner />}
            <span className={h.spacer} />
            <ScaleBar bound={1} theme={theme} kind="ink" label="Attention" />
          </div>
          <div className={h.scroll} aria-busy={loading}>
            <table className={h.table}>
              <thead>
                <tr>
                  <th scope="col">Head</th>
                  <th scope="col">{effectLabel}</th>
                  {data.columns.map((c, i) => (
                    <th scope="col" key={i}>
                      {heading(c)}
                      {c.key === "first" && !c.label && data.first_token !== null && <small>{visibleToken(data.first_token)}</small>}
                      {c.n > 0 && c.n < data.n && <small>{plural(c.n, "prompt")}</small>}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {strongest.map((site, r) => (
                  <tr key={site.index} aria-selected={selection?.part === "head" && selection.layer === site.layer && selection.head === site.head}>
                    <th scope="row">
                      <button type="button" onClick={() => useStore.getState().select({ layer: site.layer, part: "head", head: site.head ?? 0, positionKey: site.position_key === "all" ? undefined : site.position_key })}>L{site.layer} H{site.head}</button>
                    </th>
                    <td>{signed(site.effect.mean)}<small>{site.effect.lo === null ? "" : ci(site.effect.lo, site.effect.hi)}</small></td>
                    {data.cells[r]?.map((cell, i) => {
                      if (!current) return <td key={i} className={h.none}>…</td>;
                      if (!cell || cell.mean === null) return <td key={i} className={h.none}>later</td>;
                      const fill = color(cell.mean);
                      return <td key={i} style={{ background: fill, color: textOn(fill) }}>{num(cell.mean)}<small>{cell.lo === null ? "" : ci(cell.lo, cell.hi)}</small></td>;
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </section>
  );
}
