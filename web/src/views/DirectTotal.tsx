import { scaleLinear } from "d3-scale";
import { useMemo, useRef, useState } from "react";

import type { DirectAgainstTotal, DirectTotalPoint, ExperimentSpec } from "../api/types";
import { useElementSize } from "../lib/canvas";
import { ci, count, plural, signed } from "../lib/format";
import { logogram, RING_RADIUS } from "../lib/logogram";
import { nextPoint, placeLabels } from "../lib/scatter";
import type { Selection } from "../lib/sites";
import { experimentText } from "../lib/spec";
import { labelledTicks } from "../lib/ticks";
import { useStore } from "../store/app";
import s from "./views.module.css";
import d from "./DirectTotal.module.css";

/** How many heads carry their name and interval. The points come strongest first. */
const NAMED = 10;
const HEIGHT = 430;
const PAD = { left: 52, right: 14, top: 12, bottom: 46 };
/** A label's width per character at its 11 px size. */
const CHAR = 6.6;

/** Every head as one dot: what replacing it changes, across, against what it writes straight into the
 * answer, up. Two measures, so no line says where they would be equal. */
export function DirectTotal({ data, direct, total, where, selection, metric, stopped }: {
  data: DirectAgainstTotal;
  /** What each run did. */
  direct: ExperimentSpec;
  total: ExperimentSpec;
  /** Where the total effect was measured, in words. */
  where: string;
  selection: Selection | null;
  /** The metric the total effect was measured on. */
  metric: string;
  /** Whether one of the runs stopped early, and kept only some of its heads. */
  stopped: boolean;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const { width } = useElementSize(ref);
  const [hover, setHover] = useState<number | null>(null);
  const [focused, setFocused] = useState(false);
  const [open, setOpen] = useState(false);
  const { points } = data;
  const chosen = selection?.part === "head" ? points.findIndex((p) => p.layer === selection.layer && p.head === selection.head) : -1;
  const plot = useMemo(() => {
    if (width === 0) return null;
    const reach = (key: "direct" | "total") => {
      const values = points.flatMap((p) => [p[key].mean, p[key].lo, p[key].hi]).filter((v) => v !== null);
      const [lo, hi] = [Math.min(0, ...values), Math.max(0, ...values)];
      const room = (hi - lo || 1) * 0.04;
      return [lo - room, hi + room];
    };
    const [across, up] = [reach("total"), reach("direct")];
    const inner = { width: width - PAD.left - PAD.right, height: HEIGHT - PAD.top - PAD.bottom };
    const x = scaleLinear().domain(across).range([0, inner.width]);
    const y = scaleLinear().domain(up).range([inner.height, 0]);
    const spots = points.map((p) => ({ x: x(p.total.mean ?? 0), y: y(p.direct.mean ?? 0) }));
    const named = points.slice(0, NAMED);
    const lines = named.flatMap((p, i) => {
      const { x: cx, y: cy } = spots[i];
      return [
        { x0: x(p.total.lo ?? p.total.mean ?? 0), x1: x(p.total.hi ?? p.total.mean ?? 0), y0: cy - 0.5, y1: cy + 0.5 },
        { x0: cx - 0.5, x1: cx + 0.5, y0: y(p.direct.hi ?? p.direct.mean ?? 0), y1: y(p.direct.lo ?? p.direct.mean ?? 0) },
      ];
    });
    lines.push({ x0: 0, x1: inner.width, y0: y(0) - 0.5, y1: y(0) + 0.5 }, { x0: x(0) - 0.5, x1: x(0) + 0.5, y0: 0, y1: inner.height });
    const labels = placeLabels(named.map((p, at) => ({ at, width: p.label.length * CHAR })), spots, inner, lines);
    const ticks = { x: labelledTicks(across[0], across[1], Math.max(3, Math.floor(inner.width / 110))), y: labelledTicks(up[0], up[1], 6) };
    return { inner, x, y, spots, labels, ticks };
  }, [width, points]);

  const active = focused && chosen < 0 ? 0 : chosen;
  const read = hover ?? (active >= 0 ? active : null);
  const choose = (i: number) => useStore.getState().select({ layer: points[i].layer, part: "head", head: points[i].head });
  const said = read === null ? null : points[read];
  return (
    <section className={d.section} aria-label="Direct effect against total effect">
      <p className={s.small}>
        Two different measures of the same {count(points.length)} heads on the same {plural(data.n_prompts, "prompt")}. They have different denominators, so equal numbers don&rsquo;t mean equal effects. The {Math.min(NAMED, points.length)} strongest on either are named{data.n_prompts > 1 ? ", with their intervals" : ""}.{stopped && " A run here stopped early, so only the heads both of them measured are drawn."}
      </p>
      <div ref={ref} className={d.plot}>
        {plot && (
          <svg
            width={width}
            height={HEIGHT}
            role="group"
            aria-roledescription="interactive scatter plot"
            aria-label={`Direct effect against total effect of ${points.length} heads. Arrow keys move between heads.`}
            tabIndex={0}
            className={d.svg}
            onFocus={() => setFocused(true)}
            onBlur={() => setFocused(false)}
            onKeyDown={(e) => {
              const next = nextPoint(plot.spots.map((p) => ({ x: p.x, y: -p.y })), Math.max(0, active), e.key);
              if (next === null) return;
              e.preventDefault();
              choose(next);
            }}
          >
            <g transform={`translate(${PAD.left} ${PAD.top})`}>
              {plot.ticks.x.map((t) => (
                <g key={t.value} transform={`translate(${plot.x(t.value)} 0)`}>
                  <line y2={plot.inner.height} className={d.grid} />
                  <text y={plot.inner.height + 16} textAnchor="middle" className={d.tick}>{t.text}</text>
                </g>
              ))}
              {plot.ticks.y.map((t) => (
                <g key={t.value} transform={`translate(0 ${plot.y(t.value)})`}>
                  <line x2={plot.inner.width} className={d.grid} />
                  <text x={-8} dy="0.32em" textAnchor="end" className={d.tick}>{t.text}</text>
                </g>
              ))}
              <line x1={plot.x(0)} x2={plot.x(0)} y2={plot.inner.height} className={d.zero} />
              <line x2={plot.inner.width} y1={plot.y(0)} y2={plot.y(0)} className={d.zero} />
              <text x={plot.inner.width / 2} y={plot.inner.height + 36} textAnchor="middle" className={d.axis}>
                Total effect on {metric}, normalized · {experimentText(total)} {where}
              </text>
              <text transform={`translate(${-PAD.left + 12} ${plot.inner.height / 2}) rotate(-90)`} textAnchor="middle" className={d.axis}>
                Direct effect · share of the {direct.kind === "direct_logit_attribution" ? direct.prompts : "clean"} logit diff
              </text>
              {points.slice(0, NAMED).map((p) => <Interval key={p.label} point={p} plot={plot} className={d.interval} />)}
              {said && <Interval point={said} plot={plot} className={d.read} />}
              {points.map((p, i) => (
                <circle key={p.label} cx={plot.spots[i].x} cy={plot.spots[i].y} r={i < NAMED ? 3.5 : 2.5} className={i < NAMED ? d.dot : d.faintDot} />
              ))}
              {plot.labels.map((l, i) => (
                <text key={points[i].label} x={l.x} y={l.y} dy="0.32em" textAnchor={l.anchor} className={d.label}>{points[i].label}</text>
              ))}
              {active >= 0 && <Ring at={plot.spots[active]} />}
              {/* Wider than the dots, so that one can be pointed at. */}
              {points.map((p, i) => (
                <circle key={p.label} cx={plot.spots[i].x} cy={plot.spots[i].y} r={7} className={d.target} onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)} onClick={() => choose(i)} />
              )).reverse()}
            </g>
          </svg>
        )}
      </div>
      <p className={d.readout} aria-live="polite">
        {said && <><strong>{said.label}</strong> total {statText(said.total, data.total_ci)} · direct {statText(said.direct, data.direct_ci)}</>}
      </p>
      <details className={d.table} onToggle={(e) => setOpen(e.currentTarget.open)}>
        <summary>View values as a table</summary>
        {open && (
          <table className={s.table}>
            <thead><tr><th scope="col">Head</th><th scope="col">Total effect</th><th scope="col">Direct effect</th></tr></thead>
            <tbody>{points.map((p) => (
              <tr key={p.label}><th scope="row">{p.label}</th><td>{statText(p.total, data.total_ci)}</td><td>{statText(p.direct, data.direct_ci)}</td></tr>
            ))}</tbody>
          </table>
        )}
      </details>
    </section>
  );
}

function statText(v: DirectTotalPoint["total"], level: number): string {
  return `${signed(v.mean, 3)} ${v.lo === null || v.hi === null ? "(no interval)" : `(${Math.round(level * 100)}% CI ${ci(v.lo, v.hi, 3)})`}`;
}

interface Plot {
  x: (v: number) => number;
  y: (v: number) => number;
}

/** A head's two intervals, crossing at its dot. */
function Interval({ point, plot, className }: { point: DirectTotalPoint; plot: Plot; className: string }) {
  const { direct, total } = point;
  const [x, y] = [plot.x(total.mean ?? 0), plot.y(direct.mean ?? 0)];
  return (
    <g className={className}>
      {total.lo !== null && total.hi !== null && <line x1={plot.x(total.lo)} x2={plot.x(total.hi)} y1={y} y2={y} />}
      {direct.lo !== null && direct.hi !== null && <line x1={x} x2={x} y1={plot.y(direct.lo)} y2={plot.y(direct.hi)} />}
    </g>
  );
}

/** The ring round what is chosen, as on the maps. */
function Ring({ at }: { at: { x: number; y: number } }) {
  const path = useMemo(() => logogram({ seed: "selection", detail: 0, weight: 0.4 }).d, []);
  const scale = 9 / RING_RADIUS;
  return <path d={path} transform={`translate(${at.x} ${at.y}) scale(${scale}) translate(-50 -50)`} className={d.ring} />;
}
