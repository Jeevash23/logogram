import type { PromptRecord, TaskInfo } from "../api/types";

/** The task that generated these prompts and the options it was given, as the prompts themselves say
 * (their ids and meta), or null for prompts that weren't generated here, or not all by one task. */
export function generatorOf(records: PromptRecord[], tasks: TaskInfo[]): { task: TaskInfo; options: Record<string, unknown> } | null {
  const task = tasks.find((t) => {
    const id = new RegExp(`^${t.id.replace(/_/g, "-")}-\\d+$`);
    return records.length > 0 && records.every((r) => typeof r.id === "string" && id.test(r.id));
  });
  if (!task) return null;
  const metas = records.map((r) => (r.meta ?? {}) as Record<string, unknown>);
  /** The values of a meta field, in the order the task lists them; null when a prompt has another. */
  const used = (field: string, allowed: string[]) => {
    const seen = new Set(metas.map((m) => m[field]));
    return [...seen].every((v) => typeof v === "string" && allowed.includes(v)) ? allowed.filter((v) => seen.has(v)) : null;
  };
  const options: Record<string, unknown> = {};
  for (const option of task.options) {
    options[option.name] = option.default;
    if (option.name === "full_vocabulary") options[option.name] = metas.some((m) => m.vocabulary === "full");
    // IOI's name orders are its "pattern", its templates their "template".
    const field = { templates: "template", patterns: "pattern", corruption: "corruption" }[option.name];
    if (!field) continue;
    const values = used(field, option.allowed);
    if (!values || (option.type === "choice" && values.length !== 1)) return null;
    options[option.name] = option.type === "choice" ? values[0] : values;
  }
  return { task, options };
}

/** A dataset name not yet taken: "ioi-fresh", then "ioi-fresh-2". */
export function freshName(task: TaskInfo, taken: string[]): string {
  const base = `${task.id.replace(/_/g, "-")}-fresh`;
  const names = new Set(taken);
  let name = base;
  for (let k = 2; names.has(name) || names.has(`${name}.jsonl`); k++) name = `${base}-${k}`;
  return name;
}
