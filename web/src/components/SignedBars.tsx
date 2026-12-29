import { Fragment } from "react";

import { divergingScale, markColor } from "../lib/color";
import { signed } from "../lib/format";
import { useStore } from "../store/app";
import s from "./SignedBars.module.css";

export interface SignedBar {
  label: string;
  value: number;
  /** The row the others add up to: ink, under a rule. */
  total?: boolean;
}

/** Signed values one under another, each with its name, its number and a bar from a shared zero, so
 * their sizes can be compared by eye. ``bound`` is the value at either end of the track. */
export function SignedBars({ rows, bound, label }: { rows: SignedBar[]; bound: number; label: string }) {
  const theme = useStore((st) => st.theme);
  const color = divergingScale(bound, theme);
  return (
    <dl className={s.bars} aria-label={label}>
      {rows.map((row) => (
        <Fragment key={row.label}>
          <dt className={row.total ? s.total : undefined}>{row.label}</dt>
          <dd className={`${s.value} ${row.total ? s.total : ""}`}>{signed(row.value, 3)}</dd>
          <dd className={`${s.track} ${row.total ? s.total : ""}`} aria-hidden="true">
            <Bar value={row.value} bound={bound} color={row.total ? "var(--text)" : markColor(color, row.value)} />
          </dd>
        </Fragment>
      ))}
    </dl>
  );
}

/** One signed bar, from the zero line in the middle of its track. */
export function Bar({ value, bound, color }: { value: number; bound: number; color: string }) {
  const width = Math.max(0.5, (Math.min(Math.abs(value), bound) / bound) * 50);
  return (
    <span className={s.scale}>
      <span className={s.zero} />
      <span className={s.bar} style={{ left: `${value < 0 ? 50 - width : 50}%`, width: `${width}%`, background: color }} />
    </span>
  );
}
