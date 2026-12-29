import { memo, useEffect, useId, useMemo, useRef, useState, type KeyboardEvent, type MouseEvent, type ReactNode } from "react";

import { cornerFlag, fitText, font, inkRing, prepareCanvas, useChromeColors, useElementSize } from "../../lib/canvas";
import { textOn, type ResolvedTheme } from "../../lib/color";
import { visibleToken } from "../../lib/format";
import { moveCell, type Cell } from "../../lib/heatmapNavigation";
import { usePrefersReducedMotion } from "../../lib/motion";
import s from "./Heatmap.module.css";

export interface Axis {
  key: string;
  label: string;
  emphasis?: boolean; // e.g. tokens that differ between clean and corrupt
}

/** Columns that stand together, a little apart from the next ones, under a heading. */
export interface ColumnGroup {
  label: string;
  /** What one of its columns is, said before the column's own label: "prompt". */
  column?: string;
  /** Its first column. It ends where the next group starts. */
  from: number;
  /** Summary columns: wide enough for their values, which are always written. */
  wide?: boolean;
}

/** The space between two groups of columns. */
const GROUP_GAP = 16;

/**
 * Props that are functions should keep their identity between renders (useCallback in the
 * caller): the cells are drawn again whenever value, color, flagged or format change.
 */
interface Props {
  rows: Axis[];
  cols: Axis[];
  /** undefined: no cell here (masked); null: cell without a value yet. */
  value: (r: number, c: number) => number | null | undefined;
  color: (v: number) => string;
  theme: ResolvedTheme;
  selected?: { r: number; c: number } | null;
  flagged?: (r: number, c: number) => boolean;
  onSelect?: (r: number, c: number) => void;
  tooltip?: (r: number, c: number) => ReactNode;
  rowTitle?: string;
  colTitle?: string;
  cellMin?: number;
  cellMax?: number;
  tokens?: boolean; // labels are tokens: show whitespace, rotate column labels
  showValues?: boolean;
  format?: (v: number) => string;
  fade?: boolean;
  /** What the accessible table says for a cell without a site: masked, unless given (a run that
   * stopped early says its missing sites weren't measured). */
  missing?: string;
  ariaLabel: string;
  aspect?: number; // cell height / width
  /** The height the map should keep to, in pixels: its cells get lower, down to a readable height,
   * so that every row is in view. */
  fitHeight?: number | null;
  /** How much wider than high a cell may be drawn where there is width to spare. */
  stretch?: number;
  /** The columns in groups, in order. Labels then stay level, and one that has no room is left out. */
  groups?: ColumnGroup[];
  /** The height of a row, whatever the width of its cells. */
  rowHeight?: number;
}

/** The lowest a cell gets to fit a height: below this, a row is hard to point at. */
const FIT_MIN = 20;

const twoDecimals = (v: number) => v.toFixed(2);
/** How long a newly arrived value takes to fade in. */
const FADE_MS = 320;

export const Heatmap = memo(function Heatmap({
  rows,
  cols,
  value,
  color,
  theme,
  selected: externalSelected,
  flagged,
  onSelect,
  tooltip,
  rowTitle,
  colTitle,
  cellMin = 10,
  cellMax = 34,
  tokens = false,
  showValues = false,
  format = twoDecimals,
  fade = false,
  missing = "Masked",
  ariaLabel,
  aspect = 1,
  fitHeight = null,
  stretch = 1,
  groups,
  rowHeight,
}: Props) {
  const colors = useChromeColors();
  const reduceMotion = usePrefersReducedMotion();
  const wrapRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  // Hover and selection are drawn on a second canvas above the cells, so moving the pointer
  // never redraws the whole map.
  const overlayRef = useRef<HTMLCanvasElement>(null);
  const { width } = useElementSize(wrapRef);
  const [hover, setHover] = useState<{ r: number; c: number; x: number; y: number } | null>(null);
  const arrivals = useRef(new Map<string, number>());
  const [tick, setTick] = useState(0);
  const [cursor, setCursor] = useState<Cell | null>(null);
  const [focused, setFocused] = useState(false);
  const [tableOpen, setTableOpen] = useState(false);
  const helpId = useId();
  const valid = (cell: Cell | null | undefined): cell is Cell => !!cell && cell.r < rows.length && cell.c < cols.length && value(cell.r, cell.c) !== undefined;
  // Where keyboard movement starts when nothing is selected: the first cell that exists.
  const first = useMemo(() => {
    for (let r = 0; r < rows.length; r++) {
      for (let c = 0; c < cols.length; c++) if (value(r, c) !== undefined) return { r, c };
    }
    return null;
  }, [rows.length, cols.length, value]);
  const active = valid(cursor) ? cursor : valid(externalSelected) ? externalSelected : first;
  const selected = focused ? active : externalSelected;
  const selectedR = selected ? selected.r : -1;
  const selectedC = selected ? selected.c : -1;
  const hoverR = hover ? hover.r : -1;
  const hoverC = hover ? hover.c : -1;

  const layout = useMemo(() => {
    // On the canvas that is drawn: one outside the page doesn't have the page's word space, and
    // measures a label with a space in it too short.
    const measure = canvasRef.current?.getContext("2d");
    if (!measure || width === 0) return null;
    measure.font = font(colors, 10.5, 500);
    const labelOf = (a: Axis) => (tokens ? visibleToken(a.label) : a.label);
    const rowLabelW = Math.min(
      groups ? 190 : tokens ? 110 : 90,
      Math.max(16, ...rows.map((r) => measure.measureText(labelOf(r)).width)) + 10,
    );
    const titleW = rowTitle ? 16 : 0;
    // The ring around a selected edge cell reaches a quarter of a cell past the grid.
    const avail = width - rowLabelW - titleW - 7;
    const wide = cols.map((_, c) => !!groups?.findLast((g) => g.from <= c)?.wide);
    const wideW = Math.min(84, Math.max(44, ...cols.map((c, i) => (wide[i] ? measure.measureText(labelOf(c)).width + 10 : 0))));
    const wides = wide.filter(Boolean).length;
    const taken = wides * wideW + Math.max(0, (groups?.length ?? 0) - 1) * GROUP_GAP;
    const free = Math.floor((avail - taken) / (Math.max(1, cols.length - wides) + 0.25));
    const square = Math.max(cellMin, Math.min(cellMax, free));
    const maxColLabel = Math.max(0, ...cols.map((c) => measure.measureText(labelOf(c)).width));
    const rotate = !groups && (tokens || maxColLabel > square - 2);
    const headerH = rotate ? Math.min(84, maxColLabel * 0.72 + 14) : 18;
    const left = titleW + rowLabelW;
    const top = headerH + (colTitle ? 16 : 0) + (groups ? 18 : 0);
    // As high as the cells may be, less where the rows wouldn't fit the height given (the room for a
    // selected cell's ring included), then as wide as the free width allows.
    const full = Math.max(cellMin, Math.round(square * aspect));
    const fitted = fitHeight === null ? full : Math.floor((fitHeight - top - 6) / (rows.length + 0.25));
    const cellH = rowHeight ?? Math.min(full, Math.max(FIT_MIN, fitted));
    const cell = stretch > 1 ? Math.max(square, Math.min(free, Math.floor(cellH * stretch))) : square;
    const gap = cell >= 20 ? 2 : cell >= 14 ? 1 : 0;
    // Room around the grid for the ink ring of a selected edge cell.
    const margin = Math.ceil(cell * 0.25 + 6);
    // Where each column starts and how wide it is.
    const w = cols.map((_, c) => (wide[c] ? wideW : cell));
    const x: number[] = [];
    let at = left;
    cols.forEach((_, c) => {
      if (c > 0 && groups?.some((g) => g.from === c)) at += GROUP_GAP;
      x.push(at);
      at += w[c];
    });
    return {
      x,
      w,
      wide,
      cell,
      cellH,
      gap,
      left,
      top,
      rotate,
      rowLabelW,
      titleW,
      width: Math.max(width, at + margin),
      height: top + rows.length * cellH + Math.ceil(cellH * 0.25 + 6),
      labelOf,
    };
  }, [width, rows, cols, colors, tokens, cellMin, cellMax, rowTitle, colTitle, aspect, fitHeight, stretch, groups, rowHeight]);

  // Fade in values as they arrive, unless the person asked for less motion.
  useEffect(() => {
    if (!fade || reduceMotion) return;
    const now = performance.now();
    for (let r = 0; r < rows.length; r++) {
      for (let c = 0; c < cols.length; c++) {
        const v = value(r, c);
        const key = `${r}:${c}`;
        if (v !== null && v !== undefined && !arrivals.current.has(key)) arrivals.current.set(key, now);
      }
    }
  }, [fade, reduceMotion, value, rows.length, cols.length]);

  // The cells, labels and titles: drawn again only when the data, layout or theme change.
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !layout) return;
    const ctx = prepareCanvas(canvas, layout.width, layout.height);
    if (!ctx) return;
    const { cellH, gap, left, top, x: xs, w: ws } = layout;
    const now = performance.now();
    const animate = fade && !reduceMotion;
    let fading = false;

    // Titles.
    ctx.fillStyle = colors.faint;
    ctx.font = font(colors, 10.5, 560);
    if (colTitle) {
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      ctx.fillText(colTitle, left, 0);
    }
    if (rowTitle) {
      ctx.save();
      ctx.translate(9, top + (rows.length * cellH) / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(rowTitle, 0, 0);
      ctx.restore();
    }

    groups?.forEach((g, i) => {
      const end = (groups[i + 1]?.from ?? cols.length) - 1;
      if (end < g.from) return;
      const room = xs[end] + ws[end] - xs[g.from] + (i + 1 < groups.length ? GROUP_GAP - 6 : 0);
      ctx.fillStyle = colors.text;
      ctx.font = font(colors, 10.5, 600);
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillText(fitText(ctx, g.label, room), xs[g.from], top - 22);
    });

    // Column labels.
    ctx.font = font(colors, 10.5, 500);
    let labelled = -Infinity;
    cols.forEach((col, c) => {
      const x = xs[c] + (ws[c] - (groups ? gap : 0)) / 2;
      const label = groups ? fitText(ctx, layout.labelOf(col), Math.max(ws[c], 30)) : layout.labelOf(col);
      if (groups) {
        const half = ctx.measureText(label).width / 2;
        if (x - half < labelled + 4) return;
        labelled = x + half;
      }
      ctx.fillStyle = col.emphasis ? colors.text : colors.muted;
      ctx.font = font(colors, 10.5, col.emphasis ? 680 : 500);
      if (layout.rotate) {
        ctx.save();
        ctx.translate(x, top - 6);
        ctx.rotate(-Math.PI / 4);
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(fitText(ctx, label, 100), 0, 0);
        ctx.restore();
      } else {
        ctx.textAlign = "center";
        ctx.textBaseline = "alphabetic";
        ctx.fillText(label, x, top - 6);
      }
    });

    // Row labels and cells.
    rows.forEach((row, r) => {
      const y = top + r * cellH;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.font = font(colors, 10.5, row.emphasis ? 680 : 500);
      ctx.fillStyle = row.emphasis ? colors.text : colors.muted;
      ctx.fillText(fitText(ctx, layout.labelOf(row), layout.rowLabelW - 8), left - 6, y + cellH / 2 + 0.5);
      for (let c = 0; c < cols.length; c++) {
        const v = value(r, c);
        if (v === undefined) continue;
        const x = xs[c];
        const w = ws[c] - gap;
        const h = cellH - gap;
        ctx.fillStyle = colors.surface2;
        ctx.fillRect(x, y, w, h);
        if (v === null) {
          ctx.strokeStyle = colors.lineSoft;
          ctx.lineWidth = 1;
          ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);
          continue;
        }
        const arrived = animate ? arrivals.current.get(`${r}:${c}`) ?? 0 : 0;
        const alpha = arrived === 0 ? 1 : Math.min(1, (now - arrived) / FADE_MS);
        if (alpha < 1) fading = true;
        ctx.globalAlpha = alpha;
        const fill = color(v);
        ctx.fillStyle = fill;
        ctx.fillRect(x, y, w, h);
        ctx.globalAlpha = 1;
        if ((showValues || layout.wide[c]) && ws[c] >= 34 && cellH >= 18) {
          ctx.fillStyle = textOn(fill);
          ctx.font = font(colors, 9.5, 540);
          ctx.textAlign = "center";
          ctx.fillText(format(v), x + w / 2, y + h / 2 + 0.5);
        }
        if (flagged?.(r, c)) cornerFlag(ctx, x, y, w, colors.text, colors.surface);
      }
    });

    if (fading) {
      const frame = requestAnimationFrame(() => setTick((t) => t + 1));
      return () => cancelAnimationFrame(frame);
    }
  }, [layout, rows, cols, value, color, colors, flagged, showValues, format, theme, fade, reduceMotion, tick, colTitle, rowTitle, groups]);

  // Hover and selection, above the cells.
  useEffect(() => {
    const canvas = overlayRef.current;
    if (!canvas || !layout) return;
    const ctx = prepareCanvas(canvas, layout.width, layout.height);
    if (!ctx) return;
    const { cellH, gap, top, x, w } = layout;
    if (hoverR >= 0 && (hoverR !== selectedR || hoverC !== selectedC)) {
      ctx.strokeStyle = colors.muted;
      ctx.lineWidth = 1;
      ctx.strokeRect(x[hoverC] - 1.5, top + hoverR * cellH - 1.5, w[hoverC] - gap + 3, cellH - gap + 3);
    }
    if (selectedR >= 0 && selectedR < rows.length && selectedC >= 0 && selectedC < cols.length) {
      inkRing(ctx, x[selectedC], top + selectedR * cellH, w[selectedC] - gap, cellH - gap, colors.signal, colors.surface);
    }
  }, [layout, colors, hoverR, hoverC, selectedR, selectedC, rows.length, cols.length]);

  const hit = (e: MouseEvent) => {
    const canvas = canvasRef.current;
    if (!canvas || !layout) return null;
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top - layout.top;
    const c = layout.x.findIndex((start, i) => x >= start && x < start + layout.w[i]);
    const r = Math.floor(y / layout.cellH);
    if (r < 0 || c < 0 || r >= rows.length || c >= cols.length) return null;
    if (value(r, c) === undefined) return null;
    return { r, c };
  };

  const onKeyDown = (e: KeyboardEvent) => {
    if (!active || !["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Home", "End"].includes(e.key)) return;
    e.preventDefault();
    const next = moveCell(active, e.key, rows.length, cols.length, (r, c) => value(r, c) !== undefined);
    setCursor(next);
    onSelect?.(next.r, next.c);
    const scroll = canvasRef.current?.parentElement?.parentElement;
    if (scroll && layout) {
      const x = layout.x[next.c], y = layout.top + next.r * layout.cellH;
      const left = Math.max(x + layout.w[next.c] - scroll.clientWidth, Math.min(scroll.scrollLeft, x));
      const top = Math.max(y + layout.cellH - scroll.clientHeight, Math.min(scroll.scrollTop, y));
      scroll.scrollTo({ left: Math.max(0, left), top: Math.max(0, top) });
    }
  };

  const activeValue = active ? value(active.r, active.c) : undefined;
  // A grouped column is named by its group: its place among all the columns says nothing.
  const columnName = (c: number) => {
    const group = groups?.findLast((g) => g.from <= c);
    return group ? [group.label, [group.column, cols[c]?.label].filter(Boolean).join(" ")].join(", ") : `${c}: ${cols[c]?.label}`;
  };
  return (
    <div className={s.wrap} ref={wrapRef}>
      <div className={s.scroll}>
        <div className={s.stage}>
          <canvas
            ref={canvasRef}
            className={s.canvas}
            tabIndex={first ? 0 : -1}
            role="group"
            aria-roledescription="interactive heatmap"
            aria-label={ariaLabel}
            aria-describedby={helpId}
            onFocus={() => setFocused(true)}
            onBlur={() => setFocused(false)}
            onMouseMove={(e) => {
              const h = hit(e);
              setHover(h ? { ...h, x: e.clientX, y: e.clientY } : null);
            }}
            onMouseLeave={() => setHover(null)}
            onClick={(e) => {
              const h = hit(e);
              if (h) { setCursor(h); onSelect?.(h.r, h.c); }
            }}
            onKeyDown={onKeyDown}
            style={{ cursor: onSelect ? "pointer" : "default" }}
          />
          <canvas ref={overlayRef} className={s.overlay} aria-hidden="true" />
        </div>
      </div>
      <p id={helpId} className={s.help}>Arrow keys inspect cells. Home and End move to the first and last cell in a row.</p>
      <div className={s.keyboardReadout} aria-live="polite" aria-atomic="true">
        {focused && active && <>{!groups && <>{rowTitle ?? "Row"} {active.r}: </>}{rows[active.r]?.label}; {groups ? columnName(active.c) : <>{colTitle ?? "Column"} {columnName(active.c)}</>}. {activeValue === null ? "Waiting for a value" : `Value ${activeValue?.toPrecision(6)}`}</>}
      </div>
      <details onToggle={(e) => setTableOpen(e.currentTarget.open)} className={s.table}>
        <summary>View values as a table</summary>
        {tableOpen && <div className={s.scroll}><table>
          <caption>{ariaLabel}</caption>
          <thead><tr><th scope="col">{rowTitle ?? "Row"} / {colTitle ?? "Column"}</th>{cols.map((c, i) => <th scope="col" key={c.key}>{columnName(i)}</th>)}</tr></thead>
          <tbody>{rows.map((row, r) => <tr key={row.key}><th scope="row">{r}: {row.label}</th>{cols.map((col, c) => {
            const v = value(r, c);
            return <td key={col.key}>{v === undefined ? missing : v === null ? "Pending" : v.toPrecision(6)}</td>;
          })}</tr>)}</tbody>
        </table></div>}
      </details>
      {hover && tooltip && (
        <div className={s.readout} style={{ left: hover.x + 14, top: hover.y + 14 }}>
          {tooltip(hover.r, hover.c)}
        </div>
      )}
    </div>
  );
});
