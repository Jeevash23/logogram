// Number, size and time formatting. Numbers use a true minus sign and tabular figures (CSS).

const MINUS = "−";

export function num(x: number | null | undefined, digits = 2): string {
  if (x === null || x === undefined || !Number.isFinite(x)) return "—";
  const s = Math.abs(x).toFixed(digits);
  if (Number(s) === 0) return (0).toFixed(digits);
  return x < 0 ? MINUS + s : s;
}

export function signed(x: number | null | undefined, digits = 2): string {
  if (x === null || x === undefined || !Number.isFinite(x)) return "—";
  const s = Math.abs(x).toFixed(digits);
  if (Number(s) === 0) return (0).toFixed(digits);
  return (x < 0 ? MINUS : "+") + s;
}

export function ci(lo: number | null | undefined, hi: number | null | undefined, digits = 2): string {
  return `${num(lo, digits)} to ${num(hi, digits)}`;
}

export function pct(x: number | null | undefined, digits = 0): string {
  if (x === null || x === undefined || !Number.isFinite(x)) return "—";
  return `${(x * 100).toFixed(digits)}%`;
}

/** A q-value or p-value as read: small ones in scientific notation. */
export function qText(q: number | null | undefined): string {
  if (q === null || q === undefined || !Number.isFinite(q)) return "—";
  return q > 0 && q < 0.001 ? q.toExponential(1).replace("-", "−") : num(q, 3);
}

export function prob(x: number | null | undefined): string {
  if (x === null || x === undefined || !Number.isFinite(x)) return "—";
  if (x < 0.001) return "<0.001";
  return x.toFixed(3);
}

export function bytes(n: number | null | undefined): string {
  if (n === null || n === undefined || !Number.isFinite(n)) return "—";
  const gb = 1024 ** 3;
  if (n >= gb) return `${(n / gb).toFixed(1)} GB`;
  return `${Math.max(1, Math.round(n / 1024 ** 2))} MB`;
}

export function count(n: number | null | undefined): string {
  if (n === null || n === undefined || !Number.isFinite(n)) return "—";
  return n.toLocaleString("en-US");
}

export function params(n: number | null | undefined): string {
  if (!n) return "—";
  if (n >= 1e9) return `${(n / 1e9).toFixed(1)}B`;
  return `${Math.round(n / 1e6)}M`;
}

export function duration(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds)) return "—";
  if (seconds < 1) return `${Math.round(seconds * 1000)} ms`;
  if (seconds < 60) return `${seconds.toFixed(seconds < 10 ? 1 : 0)} s`;
  const total = Math.round(seconds);
  const m = Math.floor(total / 60);
  const s = total % 60;
  return `${m} min ${s.toString().padStart(2, "0")} s`;
}

/** An estimated duration, roughly, in words: "about 40 seconds", "about 3 minutes", "about 2.5
 * hours" (as src/logogram/acdc.py duration_text says it). */
export function roughDuration(seconds: number): string {
  if (seconds < 90) return `about ${plural(Math.max(1, Math.round(seconds)), "second")}`;
  if (seconds < 90 * 60) return `about ${Math.round(seconds / 60)} minutes`;
  const hours = seconds / 3600;
  return `about ${hours < 10 ? hours.toFixed(1) : Math.round(hours)} hours`;
}

export function ago(iso: string | null | undefined, now = Date.now()): string {
  if (!iso) return "";
  const t = Date.parse(iso);
  if (Number.isNaN(t)) return "";
  const s = Math.max(0, (now - t) / 1000);
  if (s < 45) return "just now";
  if (s < 3600) return `${Math.round(s / 60)} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  const d = new Date(t);
  return d.toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" });
}

/** Show token whitespace explicitly: a leading space as a middle dot, newlines as ⏎. A missing
 * token shows as nothing. */
export function visibleToken(token: string | null | undefined): string {
  if (!token) return "";
  return token.replace(/\n/g, "⏎").replace(/\t/g, "⇥").replace(/^ /, "·").replace(/ /g, "·");
}

/** An answer or distractor for display: a token or a continuation as written, or the members of a
 * set (any of which counts), the first few of them. */
export function answerText(answer: string | string[] | null | undefined, max = 4): string {
  if (answer === null || answer === undefined) return "";
  if (typeof answer === "string") return visibleToken(answer);
  const shown = answer.slice(0, max).map(visibleToken).join(" ");
  return answer.length > max ? `${shown} …` : shown;
}

/** Text with its first letter capitalized, for messages that start a sentence. Empty stays empty. */
export function capitalize(text: string | null | undefined): string {
  if (!text) return "";
  return text.charAt(0).toUpperCase() + text.slice(1);
}

export function shortRevision(rev: string | null | undefined): string {
  return rev ? rev.slice(0, 7) : "latest";
}

/** A prompt by its index in its dataset, counted from 0 as in specs and exports, with the number of
 * prompts beside it: "Prompt 20 · 32 prompts". Every counter uses this, so one prompt never has two
 * numbers on a screen. */
export function promptLabel(index: number, n: number): string {
  return `Prompt ${index} · ${plural(n, "prompt")}`;
}

export function plural(n: number, one: string, many = `${one}s`): string {
  return `${count(n)} ${n === 1 ? one : many}`;
}
