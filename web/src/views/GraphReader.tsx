import { useEffect, useMemo, useRef, useState } from "react";
import { Button, Callout, Field, Input, Select } from "../components/ui";
import { ScaleBar } from "../components/Heatmap/ScaleBar";
import { SignedBars } from "../components/SignedBars";
import { answerParts, GRAPH_BYTES, graphCautions, parseGraph, type GraphData } from "../lib/attributionGraph";
import { divergingScale, niceBound } from "../lib/color";
import { signed, visibleToken } from "../lib/format";
import { indexedGpus } from "../lib/devices";
import { api } from "../api/client";
import { downloadBlob } from "../lib/export";
import { runWouldQueue, useStore } from "../store/app";
import s from "./views.module.css";
import g from "./GraphReader.module.css";

export function GraphReader() {
  const [graph, set] = useState<GraphData | null>(null);
  const [error, fail] = useState("");
  const [file, name] = useState("");
  const revision = useRef(0);
  const job = useStore(st => st.job);
  const busy = useStore(runWouldQueue);
  const runs = useStore(st => st.runs);
  const eligible = runs.filter(r => r.status === "finished");
  const active = useStore(st => st.activeRunId);
  const [source, choose] = useState("");
  const [reuse, checkpoint] = useState("");
  const [device, setDevice] = useState("cpu");
  const [stages, setStages] = useState(["cpu","cpu"]);
  const [slice, setSlice] = useState("");
  const rows = slice === "" ? null : Number(slice);
  const validRows = rows === null || (Number.isInteger(rows) && rows >= 1 && rows <= 4096);
  const [available, setAvailable] = useState(["cpu"]);
  useEffect(() => {
    let active = true;
    api.system().then(system => {
      if (active) setAvailable(["cpu", ...indexedGpus(system).map(g => `cuda:${g.index}`), ...(system.mps_available ? ["mps"] : [])]);
    }).catch(() => {});
    return () => { active = false; };
  }, []);
  const run = eligible.find(r => r.id === (source || active)) ?? eligible[0];
  const stable = run?.model_id === "EleutherAI/pythia-70m";
  const stageDevices = available.filter(d => !stable || d !== "mps");
  const selectedDevices = stages.map(d => stageDevices.includes(d) ? d : "cpu");
  const [settings, change] = useState({ prompt: 0, features: 8, active: 1, steps: 100, seed: 42, fit_pairs: 31 });
  const [saved, list] = useState<Awaited<ReturnType<typeof api.savedGraphs>>>([]);
  const [pending, submit] = useState(false);
  const finished = job?.kind === "cross_layer" && job.status === "finished" ? job.id : "";
  const latest = useRef("");
  const running = job?.kind === "cross_layer" && job.status === "running";
  const fields = [
    ["prompt", "Prompt", 0, (run?.n_prompts ?? 1) - 1], ["fit_pairs", "Other prompts to fit", 2, 256],
    ["features", "Features per layer", 2, 256], ["active", "Active per token", 1, Math.min(settings.features,8)],
    ["steps", "Training steps", 1, 2000], ["seed", "Seed", 0, 4294967295],
  ] as const;
  const valid = fields.every(([k,,min,max]) => Number.isInteger(settings[k]) && settings[k] >= min && settings[k] <= max);
  async function openSaved(id: string) {
    if (!id) return;
    const seq = ++revision.current;
    fail(""); set(null);
    try {
      const value = parseGraph(JSON.stringify(await api.savedGraph(id)));
      if (seq === revision.current) { name(id + ".json"); set(value); }
    } catch (e) { if (seq === revision.current) fail((e as Error).message); }
  }
  useEffect(() => {
    let stale = false;
    api.savedGraphs().then(items => {
      if (stale) return;
      list(items);
      if (finished && latest.current !== finished && items.some(it => it.id === finished)) {
        latest.current = finished; void openSaved(finished);
      }
    }).catch(e => { if (!stale) fail(e.message); });
    return () => { stale = true; };
  }, [finished]);
  async function build() {
    const state = useStore.getState();
    submit(true); fail("");
    try {
      const started = await api.crossLayer(run.id, { ...settings, device, ...(reuse ? {checkpoint:reuse} : {}) });
      if (state.project?.session_id === useStore.getState().project?.session_id) state.applyJob(started);
    } catch (e) { fail((e as Error).message); }
    finally { submit(false); }
  }
  async function read(f: File) {
    const seq = ++revision.current;
    set(null); fail(""); name(f.name);
    try {
      if (f.size > GRAPH_BYTES) throw Error("Use a JSON graph up to 16 MiB.");
      const data = parseGraph(await f.text());
      if (seq === revision.current) set(data);
    } catch (e) { if (seq === revision.current) fail((e as Error).message); }
  }
  return <details className={g.reader}>
    <summary>Open an attribution graph</summary>
    <div className={g.body}>
      <details className={g.native}>
        <summary>Build a cross-layer graph</summary>
        <p className={s.small}>Fit a sparse transcoder on other clean prompts and trace one held-out answer against its distractor. Use cached GPT-2, GPT-NeoX, Llama, Qwen2 or Qwen3 weights with full attention, plain text and single-token choices. Rotary embeddings must use the default scaling.</p>
        {run ? <>
          <Field label="Source experiment"><Select value={run.id} onChange={e => { choose(e.target.value); change({...settings,prompt:0}); }}>
            {eligible.map(r => <option key={r.id} value={r.id}>{r.title || r.name} · {r.model_id} · {r.id}</option>)}
          </Select></Field>
          {stable && <Callout tone="info">Pythia-70M uses float64 on CPU or CUDA with float32 logits. Earlier float32 runs can differ by more than 0.001 logits. Choose CPU on Apple silicon.</Callout>}
          <Field label="Graph device"><Select value={device} onChange={e => setDevice(e.target.value)}>
            {available.filter(d => d !== "mps").map(d => <option key={d} value={d}>{d === "cpu" ? "CPU" : d}</option>)}
          </Select></Field>
          {saved.length > 0 && <Field label="Transcoder checkpoint"><Select value={reuse} onChange={e => {
            const id = e.target.value;
            checkpoint(id);
            const original = saved.find(item => item.id === id)?.settings;
            if (original) change({ ...original, prompt: settings.prompt });
          }}>
            <option value="">Fit a new dictionary</option>
            {saved.map(it => <option key={it.id} value={it.id}>{it.run} · {it.settings.features} features · {it.settings.steps} steps · {it.id}</option>)}
          </Select></Field>}
          {reuse && <p className={s.small}>Fitting settings come from the checkpoint. The selected clean text must be absent from the fitting sample.</p>}
          <div className={g.options}>{fields.map(([key,label,min,max]) =>
            <Field key={key} label={label}><Input type="number" disabled={!!reuse && key !== "prompt"} min={min} max={max} value={settings[key]} onChange={e => change({...settings,[key]:Number(e.target.value)})}/></Field>)}</div>
          <p className={s.small}>Prompts count from 0, in the order of the dataset. The graph always measures the final answer minus distractor logit. Up to 32 tokens and 360 active slots across all layers. Saves the graph with prompt tokens and a safetensors checkpoint in the project’s graphs folder.</p>
          <div className={g.tools}>
            <Button variant="primary" disabled={busy || !valid || pending} onClick={() => void build()}>{reuse ? "Trace with checkpoint" : "Fit and trace"}</Button>
            {running && <span role="status">{String(job.progress.label ?? "Starting")} {job.progress.total != null && `${job.progress.done} / ${job.progress.total}`}</span>}
          </div>
          {["activation_patching","ablation"].includes(run.experiment.kind) && <div className={g.native}>
            <strong>Distributed replay</strong>
            <p className={s.small}>Each stage runs a consecutive group of layers. Choose a separate GPU for each stage to distribute the work. The new run appears in History. It uses raw weights in float32, whatever the source run used, so its numbers can differ.</p>
            <div className={g.options}>
              <Field label="Local stages"><Select value={stages.length} onChange={e => setStages(Array.from({length:Number(e.target.value)},(_,i) => selectedDevices[i] ?? stageDevices[i+1] ?? "cpu"))}>
                {Array.from({length:15},(_,i) => <option key={i} value={i+2}>{i+2}</option>)}
              </Select></Field>
              <Field label="Rows per microbatch"><Input type="number" placeholder="Whole batch" min={1} max={4096} value={slice} onChange={e => setSlice(e.target.value)}/></Field>
            </div>
            <p className={s.small}>{validRows ? "Use fewer rows than the batch size to overlap stages. Changing the batch shape can affect the last digits." : "Enter a whole number from 1 to 4096 or leave the field empty."}</p>
            <div className={g.options}>{selectedDevices.map((selected,i) =>
              <Field key={i} label={stages.length === 2 ? (i ? "Last layers" : "First layers") : `Stage ${i+1}`}>
                <Select value={selected} onChange={e => setStages(stages.map((d,j) => i === j ? e.target.value : d))}>
                  {stageDevices.map(d => <option key={d} value={d}>{d === "cpu" ? "CPU" : d}</option>)}
                </Select>
              </Field>)}</div>
            <Button disabled={busy || pending || !validRows} onClick={() => void useStore.getState().rerunRun(run.id,selectedDevices,rows)}>Replay on {stages.length === 2 ? "two" : stages.length} stages</Button>
          </div>}
        </> : <p>Finish a supported experiment to choose its prompts.</p>}
      </details>
      {saved.length > 0 && <Field label="Saved graphs"><Select value="" onChange={e => void openSaved(e.target.value)}>
        <option value="">Choose a saved graph</option>
        {saved.map(it => <option key={it.id} value={it.id}>{it.run} · prompt {it.settings.prompt} · {it.id}</option>)}
      </Select></Field>}
      <p className={s.small}>Inspect Circuit Tracer or Logogram JSON locally. File imports are read-only and run no model. Treat imported attributions as hypotheses.</p>
      <div className={g.tools}>
        <input aria-label="Attribution graph JSON" type="file" accept=".json,application/json" onChange={ev => {
          const f = ev.target.files?.[0]; if (f) void read(f); ev.target.value = "";
        }} />
        {graph && <Button onClick={() => downloadBlob(new Blob([JSON.stringify(graph)],{type:"application/json"}),"attribution-graph.json")}>Download graph JSON</Button>}
        {file && <Button onClick={() => { revision.current++; set(null); fail(""); name(""); }}>Close graph</Button>}
      </div>
      {error && <Callout tone="error">{error}</Callout>}
      {graph && <Explorer key={revision.current} graph={graph} file={file} />}
    </div>
  </details>;
}

/** What the graph's answer is made of, and what the live model did, with anything that stops the
 * graph from being read as an explanation said first. */
function Measurements({ graph, onVisit }: { graph: GraphData; onVisit: (id: string) => void }) {
  const m = graph.metadata;
  const parts = useMemo(() => answerParts(graph), [graph]);
  const check = m.intervention;
  const bound = niceBound([...Object.values(parts), m.logit_gap!, check?.direct_prediction, check?.observed_delta], 0.001);
  return <>
    {graphCautions(m).map(c => <Callout key={c.title} title={c.title}>{c.detail}</Callout>)}
    <div className={g.measured}>
      <div className={g.chart}>
        <h2>What adds up to the answer</h2>
        <SignedBars label={`Contributions to the logit of ${m.answer} minus ${m.distractor}`} bound={bound} rows={[
          { label: "Features", value: parts.features },
          { label: "Embeddings", value: parts.embeddings },
          { label: "Biases", value: parts.biases },
          { label: "Reconstruction error", value: parts.error },
          { label: "Answer", value: m.logit_gap!, total: true },
        ]} />
        <p className={s.small}>Logits. To the right favors {visibleToken(m.answer)}, to the left {visibleToken(m.distractor)}.</p>
      </div>
      {check && <div className={g.chart}>
        <h2>With {check.node} subtracted</h2>
        <SignedBars label={`Change in the answer without ${check.node}`} bound={bound} rows={[
          { label: "The graph predicts", value: check.direct_prediction },
          { label: "The live model", value: check.observed_delta },
        ]} />
        <p className={s.small}>Change in logits, on the same scale. It is the feature with the strongest direct link to the answer.</p>
        <Button size="small" onClick={() => onVisit(check.node)}>Inspect {check.node}</Button>
      </div>}
    </div>
    <p className={s.small}>{m.active_nodes} active feature nodes · fitted on {m.training_tokens} tokens · MLP reconstruction score {m.reconstruction_score == null ? "undefined" : signed(m.reconstruction_score, 3)}, where 1 is exact and 0 is the training mean · links into a node add up to within {m.max_reconstruction_error!.toExponential(1)}</p>
  </>;
}

function Explorer({ graph, file }: { graph: GraphData; file: string }) {
  const theme = useStore(st => st.theme);
  const { nodes, links, metadata: m } = graph;
  const [at, go] = useState(nodes.find(n => n.is_target_logit)?.node_id ?? nodes[0].node_id);
  const [history, remember] = useState<string[]>([]);
  const [query, filter] = useState("");
  const [position, token] = useState("");
  const [limit, more] = useState(6);
  const byId = new Map(nodes.map(n => [n.node_id, n]));
  const focus = byId.get(at)!;
  const candidates = nodes.filter(n => (!position || String(n.ctx_idx) === position) &&
    [n.node_id, n.feature_type, n.clerp ?? ""].some(t => t.toLowerCase().includes(query.toLowerCase())));
  const adjacent = links.filter(e => e.source === at || e.target === at).sort((a,b) => Math.abs(b.weight) - Math.abs(a.weight));
  const bound = niceBound(adjacent.map(e => e.weight), 0.001);
  const color = divergingScale(bound, theme);
  const visit = (id: string) => { if (id !== at) { remember([...history.slice(-49), at]); go(id); more(6); } };
  function column(incoming: boolean) {
    const list = adjacent.filter(e => incoming ? e.target === at : e.source === at);
    return <div className={g.column}>
      <strong>{incoming ? "Incoming" : "Outgoing"} · {list.length}</strong>
      {list.slice(0,limit).map((e,i) => {
        const n = byId.get(incoming ? e.source : e.target)!;
        return <button key={i} type="button" className={g.connection} onClick={() => visit(n.node_id)}>
          <span>{n.node_id} · {n.feature_type}{e.input ? " · " + e.input : ""}</span><b>{signed(e.weight, 3)}</b>
          <i aria-hidden="true" style={{backgroundColor:color(e.weight),width:Math.max(1, Math.abs(e.weight)/bound*100)+"%"}} />
        </button>;
      })}
      {list.length > limit && <Button onClick={() => more(limit+12)}>More {incoming ? "inputs" : "outputs"}</Button>}
    </div>;
  }
  return <>
    <p><strong>{m.slug}</strong> · {m.model ?? "Model unspecified"} · {m.scan} · {nodes.length} nodes · {links.length} links</p>
    {m.scan === "logogram-clt" && <section aria-label="Cross-layer measurements" className={g.native}>
      <Measurements graph={graph} onVisit={visit} />
    </section>}
    <details><summary>Graph provenance</summary>{file} · {m.transcoder_list?.join(", ") || "No transcoder list supplied"}{m.revision && <p>Model revision · {m.revision}</p>}
      {m.architecture && m.block_structure && m.accumulation && <p>{m.architecture} · {m.block_structure} blocks · fit on {m.fit_device} · trace on {m.device} · {m.accumulation} accumulation</p>}
      {m.transcoder_sha256 && <p>Transcoder SHA-256 · {m.transcoder_sha256}</p>}
      {m.dataset_sha256 && <p>Dataset SHA-256 · {m.dataset_sha256}</p>}
      {m.fit_dataset_sha256 && <p>Fitting dataset SHA-256 · {m.fit_dataset_sha256}</p>}
      {m.method && <p>Method · {m.method} {m.direction}</p>}
      <p>{m.prompt_tokens.join("")}</p></details>
    <div className={g.tools}>
      <Field label="Find a node"><Input value={query} onChange={ev => filter(ev.target.value)} /></Field>
      {m.prompt_tokens.length > 0 && <Field label="Token position"><Select value={position} onChange={ev => token(ev.target.value)}>
        <option value="">Every token</option>{m.prompt_tokens.map((t,i) => <option key={i} value={i}>{i} · {t}</option>)}
      </Select></Field>}
      <Field label="Jump to node"><Select value="" onChange={ev => { if (ev.target.value) visit(ev.target.value); }}>
        <option value="">{candidates.length} matches · first 200</option>
        {candidates.slice(0,200).map(n => <option key={n.node_id} value={n.node_id}>{n.node_id} · {n.feature_type}</option>)}
      </Select></Field>
      <Button disabled={!history.length} onClick={() => { go(history[history.length-1]); remember(history.slice(0,-1)); more(6); }}>Back one node</Button>
    </div>
    <ScaleBar theme={theme} label="Signed link weight" bound={bound}/>
    <div className={g.plot}>{column(true)}
      <div className={g.node} aria-live="polite">
        <strong>{focus.node_id}</strong><span>{focus.feature_type}</span>
        <span>Layer {focus.layer} · {focus.ctx_idx === -1 ? "All positions" : `Token ${focus.ctx_idx} “${m.prompt_tokens[focus.ctx_idx]}”`}</span>
        {focus.activation != null && <span>Activation {signed(focus.activation, 3)}</span>}
        {focus.preactivation != null && <span>Preactivation {signed(focus.preactivation, 3)}</span>}
        {focus.influence != null && <span>Influence {signed(focus.influence, 3)}</span>}
        {focus.clerp && <p>{focus.clerp}</p>}
      </div>{column(false)}</div>
  </>;
}
