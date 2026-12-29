import { useEffect, useId, useState } from "react";

import { api } from "../api/client";
import type { ExperimentKind, RunMemory, ScopeSpec, Spec } from "../api/types";
import { MOD } from "../components/Header";
import { RunButton } from "../components/RunButton";
import { Button, Callout, Kbd } from "../components/ui";
import { chatAdvice, chatReason } from "../lib/chat";
import { bytes, count, duration, plural, roughDuration } from "../lib/format";
import type { EdgePlanState } from "../lib/edgePlan";
import { modelName, useAnalysisContext } from "../lib/hooks";
import { metricWords } from "../lib/metrics";
import { setRowCount, experimentText, gateText, scopeText, workloadText } from "../lib/spec";
import { behaviorPresent, PRESENT_GAP } from "../lib/thresholds";
import { runnerName, runWouldQueue, useStore } from "../store/app";
import e from "./ExperimentView.module.css";

/**
 * Beside the experiment form: what will run and what it takes, what is still missing, and the
 * button that runs it. It stays in view while the form scrolls, so the reason Run can't be
 * pressed is always next to it.
 */
export function RunSummary({
  spec,
  error,
  method,
  scope,
  bootstrap,
  batchSize,
  n,
  rows,
  differences,
  onRun,
  onQueue,
  edgePlan = null,
}: {
  spec: Spec | null;
  /** Why the form can't run yet. */
  error: string | null;
  method: ExperimentKind;
  /** What the run sweeps, and its bootstrap resamples: thousands of neurons hold more than a
   * batch, which the estimate counts. */
  scope: ScopeSpec;
  bootstrap: number;
  batchSize: number;
  /** Prompts the run uses. */
  n: number;
  /** Rows the sweep runs, when known. */
  rows: number | null;
  /** How the run would differ from the saved spec it was opened from. */
  differences: string[];
  onRun: (spec: Spec) => void;
  onQueue: (spec: Spec) => void;
  /** Edge attribution and ACDC: the graph and what a run on the loaded model costs. */
  edgePlan?: EdgePlanState | null;
}) {
  const titleId = useId();
  const setForm = useStore(st => st.setForm);
  const waiting = useStore(runWouldQueue);
  const runner = useStore((st) => st.queueRunner);
  const loaded = useStore((st) => (st.model.state === "ready" ? st.model.info : undefined));
  // Wrapped in the model's chat template, its prompts read as a chat: nothing to point out.
  const wrapped = useStore((st) => st.form.chatTemplate !== null);
  // The loaded model runs the spec, so what is known about it applies when the spec names it.
  const chat = loaded && !wrapped && (!spec || spec.model.id === loaded.id) ? chatReason(loaded) : null;
  const sites = scope.kind === "sites" ? scope.sites.length
    : scope.kind === "site_sets" ? setRowCount(scope)
    : scope.kind === "edges" ? scope.edges.length
    : !loaded || !spec || spec.model.id !== loaded.id ? null
    : scope.kind === "heads" ? loaded.n_layers * loaded.n_heads
    : scope.kind === "head_inputs" ? loaded.n_layers * (scope.input === "q" ? loaded.n_heads : loaded.extra?.n_key_value_heads ?? loaded.n_heads)
    : scope.kind === "layer_components" ? loaded.n_layers * scope.components.length
    : scope.kind === "neurons" && loaded.d_mlp ? scope.layers.length * loaded.d_mlp : null;
  const minimum = sites ? 40 * sites : 0;
  const recommended = Math.max(10000, Math.ceil(minimum / 1000) * 1000);
  const showFloor = spec && sites && n > 1 && bootstrap < minimum &&
    !["probe", "das", "steering", "acdc", "edge_attribution"].includes(method);
  return (
    <section id="run-summary" tabIndex={-1} className={e.panel} aria-labelledby={titleId}>
      <h2 id={titleId} className={e.panelTitle}>
        {spec ? "Ready to run" : "Not ready to run"}
      </h2>
      {spec ? (
        <p className={e.summaryText}>
          <strong>{experimentText(spec.experiment)}</strong> at {scopeText(spec.scope)}, over {plural(n, "prompt")}, measured
          by the {metricWords(spec.metric).label}.{rows !== null && <> {workloadText(spec, rows)}</>}
        </p>
      ) : (
        <p className={e.missing}>{error}</p>
      )}
      <dl className={e.facts}>
        {method === "edge_attribution" ? (
          <EdgeFacts plan={edgePlan} />
        ) : method === "acdc" ? (
          <AcdcFacts plan={edgePlan} />
        ) : (
          <>
            <dt>Memory</dt>
            <dd>
              <MemoryFit method={method} batchSize={batchSize} scope={scope} prompts={n} bootstrap={bootstrap} />
            </dd>
          </>
        )}
        {showFloor && sites && <>
          <dt>Holm limit</dt>
          <dd>
            <span>For {count(sites)} finite tests the smallest adjusted p is {Math.min(1, 2 * sites / (bootstrap + 1)).toPrecision(3)}.
              A value below 0.05 needs at least {count(minimum)} resamples.</span>
            {recommended <= 100000 ?
              <Button variant="ghost" size="small" className={e.factAction} onClick={() => setForm({ bootstrap: recommended })}>Use {count(recommended)} resamples</Button> :
              <span className={e.factNote}>Above the 100,000 limit. Plan a smaller family before testing.</span>}
          </dd>
        </>}
        <dt>Baseline</dt>
        <dd>
          <BaselineState />
        </dd>
        {spec?.gate && (
          <>
            <dt>Gate</dt>
            <dd>
              <span>The run stops before any intervention unless it finds {gateText(spec.gate)}.</span>
            </dd>
          </>
        )}
        {chat && (
          <>
            <dt>Prompt format</dt>
            <dd>
              <span>
                Plain text, without the chat template {modelName(loaded?.id)} is made for: results describe how it behaves on
                plain text, which can differ from how it behaves in a chat.
              </span>
              <span className={e.factNote}>
                {chat} {chatAdvice(loaded)}
              </span>
            </dd>
          </>
        )}
      </dl>
      {differences.length > 0 && (
        <Callout title="This runs with something other than the saved spec">
          {differences.join(" ")} Running uses what is loaded and chosen now, and records it in the new spec.
        </Callout>
      )}
      <div className={e.runRow}>
        <RunButton spec={spec} reason={error} onRun={onRun} onQueue={onQueue} />
        <span className={e.runHint}>
          {waiting ? (
            runner ? (
              `The queue is being run by ${runnerName(runner)}: this one joins its end.`
            ) : (
              "Another job is running: this one waits in the queue for its turn."
            )
          ) : (
            <>
              or <Kbd>{MOD}</Kbd> <Kbd>Enter</Kbd>
            </>
          )}
        </span>
      </div>
    </section>
  );
}

/** Whether a batch of this size fits in the memory free with the loaded model, by the server's
 * estimate for the method (some hold every layer's activations at once) and for what the scope's
 * sites hold. */
function MemoryFit({
  method,
  batchSize,
  scope,
  prompts,
  bootstrap,
}: {
  method: ExperimentKind;
  batchSize: number;
  scope: ScopeSpec;
  prompts: number;
  bootstrap: number;
}) {
  const ready = useStore((st) => st.model.state === "ready");
  const lengths = useStore((st) => st.dataset?.lengths);
  const seqLen = lengths && lengths.length > 0 ? Math.max(...lengths) : null;
  const usable = Number.isFinite(batchSize) && batchSize >= 1 && batchSize <= 4096;
  const [memory, setMemory] = useState<RunMemory | null>(null);
  const [error, setError] = useState<string | null>(null);
  // The scope as the server reads it; a scope the form can't run yet (no layers chosen) is left out.
  const scopeKey = JSON.stringify(scope);
  const counted = scope.kind !== "neurons" || scope.layers.length > 0;
  const resamples = Number.isInteger(bootstrap) && bootstrap >= 1 && bootstrap <= 100_000 ? bootstrap : null;

  useEffect(() => {
    setMemory(null);
    setError(null);
    if (!ready || seqLen === null || !usable) return;
    let cancelled = false;
    // While a number is typed, ask once it settles.
    const timer = window.setTimeout(() => {
      api.runMemory({
        batch_size: Math.round(batchSize),
        seq_len: seqLen,
        method,
        ...(counted ? { scope: JSON.parse(scopeKey) as ScopeSpec } : {}),
        ...(prompts > 0 ? { prompts } : {}),
        ...(resamples ? { bootstrap: resamples } : {}),
      }).then(
        (m) => !cancelled && setMemory(m),
        (err: Error) => !cancelled && setError(err.message),
      );
    }, 250);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [ready, seqLen, batchSize, usable, method, scopeKey, counted, prompts, resamples]);

  if (!ready) return <span className="faint">Known once a model is loaded.</span>;
  if (seqLen === null) return <span className="faint">Known once the prompts are read by the model.</span>;
  if (!usable) return <span className="faint">Choose a batch size from 1 to 4,096.</span>;
  if (error) return <span className="faint">{error}</span>;
  if (!memory) return <span className="faint">Estimating…</span>;
  const verdict =
    memory.verdict === "fits"
      ? "it fits."
      : memory.verdict === "tight"
        ? "it's tight: a smaller batch size leaves room."
        : "it won't fit: use a smaller batch size.";
  return (
    <>
      <span className={memory.verdict === "wont_fit" ? e.alert : undefined}>
        About {bytes(memory.total)} of the {bytes(memory.available)} free: {verdict}
      </span>
      <span className={e.factNote}>{memory.explanation}</span>
    </>
  );
}

/** An edge attribution run on the loaded model: its graph's size, the passes it takes and the
 * memory a batch needs against what is free, from the checks the run makes. */
function EdgeFacts({ plan }: { plan: EdgePlanState | null }) {
  const ready = useStore((st) => st.model.state === "ready");
  const p = plan?.plan;
  const pending = <span className="faint">{plan?.pending ? "Counting…" : !ready ? "Known once a model is loaded." : plan?.error ?? "Known once the experiment is ready."}</span>;
  return (
    <>
      <dt>Graph</dt>
      <dd>{p?.n_edges != null ? <span>{count(p.n_edges)} edges, from {count(p.n_senders)} senders into {count(p.n_receivers)} inputs</span> : pending}</dd>
      <dt>Cost</dt>
      <dd>
        {p?.cost ? (
          <>
            <span className={p.refusal ? e.alert : undefined}>
              {plural(p.cost.batches, "batch", "batches")} of {count(p.cost.forward_per_batch)} forward and{" "}
              {plural(p.cost.backward_per_batch, "backward pass", "backward passes")} each
              {p.cost.patched_per_batch ? `, then ${count(p.cost.patched_per_batch)} edge-patched forward passes each for the curve` : ""}.
            </span>
            <span className={e.factNote}>
              About {bytes(p.cost.memory_per_batch)} a batch{p.free != null ? ` of the ${bytes(p.free)} free` : ""}, and{" "}
              {count(p.cost.values)} per-prompt values kept.{p.refusal ? ` ${p.refusal}` : ""}
            </span>
          </>
        ) : p?.refusal ? (
          <span className={e.alert}>{p.refusal}</span>
        ) : (
          pending
        )}
      </dd>
    </>
  );
}

/** An ACDC run on the loaded model: its graph's size, the passes it takes (one per edge and batch
 * of prompts) and how long they may take here, from one pass timed by the server. */
function AcdcFacts({ plan }: { plan: EdgePlanState | null }) {
  const ready = useStore((st) => st.model.state === "ready");
  const p = plan?.plan;
  const pending = <span className="faint">{plan?.pending ? "Counting…" : !ready ? "Known once a model is loaded." : plan?.error ?? "Known once the experiment is ready."}</span>;
  return (
    <>
      <dt>Graph</dt>
      <dd>{p?.n_edges != null ? <span>{count(p.n_edges)} edges to test, from {count(p.n_senders)} senders into {count(p.n_receivers)} inputs</span> : pending}</dd>
      <dt>Cost</dt>
      <dd>
        {p?.cost ? (
          <>
            <span className={p.refusal ? e.alert : undefined}>
              {count(p.cost.forward)} forward passes: {plural(p.cost.batches, "batch", "batches")} of{" "}
              {count(p.cost.patched_per_batch)} edge-patched passes each, one per edge and one with every edge
              {p.cost.seconds != null ? `, ${roughDuration(p.cost.seconds)} here` : ""}.
            </span>
            <span className={e.factNote}>
              {p.cost.seconds_per_pass != null ? `A pass of the largest batch took ${duration(p.cost.seconds_per_pass)} just now. ` : ""}
              The source prompts&rsquo; outputs kept for every pass take about {bytes(p.cost.cache ?? 0)}, and{" "}
              {count(p.cost.values)} per-prompt values are kept.{p.refusal ? ` ${p.refusal}` : ""}
            </span>
          </>
        ) : p?.refusal ? (
          <span className={e.alert}>{p.refusal}</span>
        ) : (
          pending
        )}
      </dd>
    </>
  );
}

/** Whether the baseline was checked for these prompts, and what it found. */
function BaselineState() {
  const context = useAnalysisContext();
  const report = useStore((st) => st.baselines[context.baselineKey]);
  const open = () => useStore.getState().setView("baseline");
  if (!report?.summary) {
    return (
      <>
        <span>Not checked for these prompts yet.</span>
        <Button size="small" variant="ghost" className={e.factAction} onClick={open}>
          Check the baseline
        </Button>
      </>
    );
  }
  return behaviorPresent(report.summary) ? (
    <span>Checked: the behavior is present.</span>
  ) : (
    <>
      <span>Checked: the behavior is weak or missing (a gap of {PRESENT_GAP} or less, or the clean prompts don't prefer the answer).</span>
      <Button size="small" variant="ghost" className={e.factAction} onClick={open}>
        Open the baseline
      </Button>
    </>
  );
}
