import { useEffect, useMemo, useRef, useState } from "react";

import { api } from "../api/client";
import type { RunListing } from "../api/types";
import { ScaleBar } from "../components/Heatmap/ScaleBar";
import { Bar, SignedBars } from "../components/SignedBars";
import { Button, Callout, Dialog, Empty, Field, Input, Progress, Select, Spinner } from "../components/ui";
import { answerParts, GRAPH_BYTES, graphCautions, parseGraph, type GraphData } from "../lib/attributionGraph";
import { divergingScale, markColor, niceBound } from "../lib/color";
import { downloadBlob } from "../lib/export";
import { count, plural, signed, visibleToken } from "../lib/format";
import { modelName, useStageDevices } from "../lib/hooks";
import { runTitle } from "../lib/runs";
import { runWouldQueue, useStore } from "../store/app";
import s from "./views.module.css";
import g from "./GraphsView.module.css";

type SavedGraph = Awaited<ReturnType<typeof api.savedGraphs>>[number];

/** The last graph built that was opened by itself, so that coming back to the list later shows the
 * list. */
let arrived = "";

/** Attribution graphs: the ones saved in the project, building one from a finished run, and the
 * open one as the page. */
export function GraphsView() {
  const [saved, setSaved] = useState<SavedGraph[] | null>(null);
  const [opened, setOpened] = useState<{ graph: GraphData; file: string } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [building, setBuilding] = useState(false);
  const runs = useStore((st) => st.runs);
  const job = useStore((st) => st.job);
  const request = useRef(0);
  const input = useRef<HTMLInputElement>(null);
  const finished = job?.kind === "cross_layer" && job.status === "finished" ? job.id : "";
  const running = job?.kind === "cross_layer" && job.status === "running" ? job : null;

  const show = (file: string, read: () => Promise<string>) => {
    const mine = ++request.current;
    setError(null);
    read().then((text) => {
      const graph = parseGraph(text);
      if (mine === request.current) setOpened({ graph, file });
    }).catch((e: Error) => mine === request.current && setError(e.message));
  };
  const openSaved = (id: string) => show(`${id}.json`, async () => JSON.stringify(await api.savedGraph(id)));
  const openFile = (file: File) => show(file.name, async () => {
    if (file.size > GRAPH_BYTES) throw new Error("Use a JSON graph up to 16 MiB.");
    return file.text();
  });
  const close = () => {
    request.current += 1;
    setOpened(null);
    setError(null);
  };

  // The list, read again when a build ends. The graph it made opens by itself, once.
  useEffect(() => {
    let cancelled = false;
    api.savedGraphs().then((list) => {
      if (cancelled) return;
      setSaved(list);
      if (finished && arrived !== finished && list.some((x) => x.id === finished)) {
        arrived = finished;
        openSaved(finished);
      }
    }, (e: Error) => !cancelled && setError(e.message));
    return () => { cancelled = true; };
  }, [finished]);

  const nameOf = (id: string) => {
    const run = runs.find((x) => x.id === id);
    return run ? runTitle(run) : id;
  };
  const progress = running?.progress;
  const total = Number(progress?.total ?? 0);
  const status = running && (
    <div className={g.running} role="status">
      <span><Spinner /> {String(progress?.label ?? "Starting")}{total > 0 && ` · ${count(Number(progress?.done ?? 0))} of ${count(total)}`}</span>
      <Progress value={total > 0 ? Number(progress?.done ?? 0) / total : null} label="Building the graph" />
    </div>
  );

  // Kept while a graph is open, so the next one starts from the same run and settings.
  const dialog = <BuildDialog open={building} onOpenChange={setBuilding} saved={saved ?? []} />;
  const page = opened ? (
    <div className={s.view}>
      {status}
      {error && <Callout tone="error">{error}</Callout>}
      <OpenGraph key={request.current} graph={opened.graph} file={opened.file} onClose={close} />
    </div>
  ) : (
    <div className={s.view}>
      <div className={s.head}>
        <div className={s.titleBlock}>
          <h1 className={s.title}>What one answer is made of</h1>
          <p className={s.subtitle}>
            A cross-layer graph traces one prompt’s answer back through features, embeddings and reconstruction error, and
            checks its strongest feature in the live model. It is experimental.
          </p>
        </div>
        <div className={s.headActions}>
          <input ref={input} type="file" accept=".json,application/json" className="visually-hidden" tabIndex={-1} aria-label="Attribution graph JSON" onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) openFile(file);
            e.target.value = "";
          }} />
          <Button icon="file" onClick={() => input.current?.click()}>Open a graph file…</Button>
          <Button variant="primary" onClick={() => setBuilding(true)}>Build a graph…</Button>
        </div>
      </div>
      {status}
      {error && <Callout tone="error">{error}</Callout>}
      {saved && saved.length > 0 && (
        <div className={g.scroll}>
          <table className={s.table}>
            <caption className="visually-hidden">Graphs saved in this project</caption>
            <thead><tr>
              <th scope="col">Source run</th><th scope="col" className={s.num}>Prompt</th><th scope="col" className={s.num}>Features per layer</th>
              <th scope="col" className={s.num}>Active per token</th><th scope="col" className={s.num}>Training steps</th><th scope="col">Graph</th>
            </tr></thead>
            <tbody>
              {saved.map((x) => (
                <tr key={x.id} data-clickable onClick={() => openSaved(x.id)}>
                  <td><button type="button" className={g.open} aria-label={`Open the graph of prompt ${x.settings.prompt} from ${nameOf(x.run)}, ${x.id}`} onClick={(e) => { e.stopPropagation(); openSaved(x.id); }}>{nameOf(x.run)}</button></td>
                  <td className={s.num}>{x.settings.prompt}</td><td className={s.num}>{x.settings.features}</td><td className={s.num}>{x.settings.active}</td>
                  <td className={s.num}>{x.settings.steps}</td><td className={s.faint}>{x.id}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {saved?.length === 0 && !running && (
        <Empty title="No graphs in this project yet">
          Build one from a finished run, or open a Circuit Tracer or Logogram file from this machine.
        </Empty>
      )}
      <p className={s.small}>Opening a file runs no model and saves nothing. Treat the attributions in it as hypotheses.</p>
    </div>
  );
  return <>{page}{dialog}</>;
}

const FIELDS = [
  ["prompt", "Prompt"], ["fit_pairs", "Other prompts to fit"], ["features", "Features per layer"],
  ["active", "Active per token"], ["steps", "Training steps"], ["seed", "Seed"],
] as const;

/** Fit a transcoder on a run's prompts, or take a saved one, and trace one prompt with it. */
function BuildDialog({ open, onOpenChange, saved }: { open: boolean; onOpenChange: (open: boolean) => void; saved: SavedGraph[] }) {
  const runs = useStore((st) => st.runs);
  const active = useStore((st) => st.activeRunId);
  const busy = useStore(runWouldQueue);
  const eligible = runs.filter((x) => x.status === "finished");
  const [source, setSource] = useState("");
  const [checkpoint, setCheckpoint] = useState("");
  const [device, setDevice] = useState("cpu");
  const [settings, setSettings] = useState({ prompt: 0, features: 8, active: 1, steps: 100, seed: 42, fit_pairs: 31 });
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const devices = useStageDevices(open).filter((d) => d !== "mps");
  const run: RunListing | undefined = eligible.find((x) => x.id === (source || active)) ?? eligible[0];
  const limits: Record<(typeof FIELDS)[number][0], [number, number]> = {
    prompt: [0, (run?.n_prompts ?? 1) - 1], fit_pairs: [2, 256], features: [2, 256],
    active: [1, Math.min(settings.features, 8)], steps: [1, 2000], seed: [0, 4294967295],
  };
  const valid = FIELDS.every(([key]) => Number.isInteger(settings[key]) && settings[key] >= limits[key][0] && settings[key] <= limits[key][1]);

  const build = async () => {
    if (!run) return;
    const before = useStore.getState();
    setStarting(true);
    setError(null);
    try {
      const job = await api.crossLayer(run.id, { ...settings, device, ...(checkpoint ? { checkpoint } : {}) });
      if (before.project?.session_id === useStore.getState().project?.session_id) before.applyJob(job);
      onOpenChange(false);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setStarting(false);
    }
  };

  return (
    <Dialog
      open={open}
      onOpenChange={onOpenChange}
      wide
      title="Build a graph"
      description="Fit a sparse transcoder on other clean prompts of a run, then trace one prompt it has not seen."
      footer={<>
        <Button onClick={() => onOpenChange(false)}>Cancel</Button>
        <Button variant="primary" disabled={!run || busy || !valid || starting} tip={busy ? "Something else is running. This can start when it ends." : undefined} onClick={() => void build()}>
          {checkpoint ? "Trace with checkpoint" : "Fit and trace"}
        </Button>
      </>}
    >
      {run ? <>
        <Field label="Source experiment">
          <Select value={run.id} onChange={(e) => { setSource(e.target.value); setSettings({ ...settings, prompt: 0 }); }}>
            {eligible.map((x) => <option key={x.id} value={x.id}>{runTitle(x)} · {x.model_id} · {x.id}</option>)}
          </Select>
        </Field>
        {run.model_id === STABLE && <Callout>{STABLE_NOTE}</Callout>}
        {saved.length > 0 && <Field label="Transcoder checkpoint">
          <Select value={checkpoint} onChange={(e) => {
            const id = e.target.value;
            setCheckpoint(id);
            const original = saved.find((x) => x.id === id)?.settings;
            if (original) setSettings({ ...original, prompt: settings.prompt });
          }}>
            <option value="">Fit a new dictionary</option>
            {saved.map((x) => <option key={x.id} value={x.id}>{x.run} · {x.settings.features} features · {x.settings.steps} steps · {x.id}</option>)}
          </Select>
        </Field>}
        <div className={g.options}>
          {FIELDS.map(([key, label]) => (
            <Field key={key} label={label}>
              <Input type="number" disabled={!!checkpoint && key !== "prompt"} min={limits[key][0]} max={limits[key][1]} value={settings[key]} onChange={(e) => setSettings({ ...settings, [key]: Number(e.target.value) })} />
            </Field>
          ))}
        </div>
        <Field label="Graph device">
          <Select value={device} onChange={(e) => setDevice(e.target.value)}>
            {devices.map((d) => <option key={d} value={d}>{d === "cpu" ? "CPU" : d}</option>)}
          </Select>
        </Field>
        <p className={s.small}>
          {checkpoint && "The fitting settings come from the checkpoint, whose fitting prompts must not include this one. "}
          Prompts count from 0 in the order of the dataset. The graph always measures the final answer minus distractor logit, for
          up to 32 tokens and 360 active slots across all layers. It is saved in the project’s graphs folder with its prompt’s
          tokens and its transcoder.
        </p>
        <p className={s.small}>
          It reads cached GPT-2, GPT-NeoX, Llama, Qwen2 or Qwen3 weights with full attention and default rotary scaling, on plain
          text with single-token answers.
        </p>
      </> : <p>Finish an experiment on plain text first. The graph uses its model and its prompts.</p>}
      {error && <Callout tone="error">{error}</Callout>}
    </Dialog>
  );
}

const STABLE = "EleutherAI/pythia-70m";
const STABLE_NOTE = "Pythia-70M uses float64 on CPU or CUDA with float32 logits. Earlier float32 runs can differ by more than 0.001 logits. Choose CPU on Apple silicon.";

/** The open graph as the page: what it is about, whether it can be trusted, then its nodes. */
function OpenGraph({ graph, file, onClose }: { graph: GraphData; file: string; onClose: () => void }) {
  const { metadata: m } = graph;
  const measured = m.scan === "logogram-clt";
  const title = useRef<HTMLHeadingElement>(null);
  // Whatever opened it (a row that is gone now, or a build that ended) gives way to the graph.
  useEffect(() => {
    title.current?.closest("[data-view-pane]")?.scrollTo(0, 0);
    title.current?.focus({ preventScroll: true });
  }, []);
  return <>
    <div className={s.head}>
      <div className={s.titleBlock}>
        <h1 className={`${s.title} ${g.title}`} ref={title} tabIndex={-1}>
          {measured ? `${m.answer?.trim()} over ${m.distractor?.trim()}, ${signed(m.logit_gap, 3)} logits` : m.slug}
        </h1>
        {measured && <p className={s.sentence}>{m.prompt_tokens.join("")}</p>}
        <p className={s.subtitle}>
          {[
            m.model ? modelName(m.model) : "Model unspecified",
            measured && m.settings?.prompt !== undefined ? `prompt ${m.settings.prompt}` : null,
            m.scan, plural(graph.nodes.length, "node"), plural(graph.links.length, "link"),
          ].filter(Boolean).join(" · ")}
        </p>
      </div>
      <div className={s.headActions}>
        <Button icon="download" onClick={() => downloadBlob(new Blob([JSON.stringify(graph)], { type: "application/json" }), "attribution-graph.json")}>Download JSON</Button>
        <Button icon="arrowLeft" onClick={onClose}>All graphs</Button>
      </div>
    </div>
    <Explorer graph={graph} file={file} />
  </>;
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
  const plot = useRef<HTMLDivElement>(null);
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
          <span className={g.name}>{n.node_id}<small>{n.feature_type}{e.input ? " · " + e.input : ""}</small></span>
          <b>{signed(e.weight, 3)}</b>
          <Bar value={e.weight} bound={bound} color={markColor(color, e.weight)} />
        </button>;
      })}
      {list.length > limit && <Button onClick={() => more(limit+12)}>More {incoming ? "inputs" : "outputs"}</Button>}
    </div>;
  }
  return <>
    {m.scan === "logogram-clt" && <section aria-label="Cross-layer measurements" className={g.measurements}>
      <Measurements graph={graph} onVisit={id => { visit(id); plot.current?.scrollIntoView({ block: "center" }); }} />
    </section>}
    <h2 className={g.heading}>Follow the links</h2>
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
    <div className={g.plot} ref={plot}>{column(true)}
      <div className={g.node} aria-live="polite" data-last={links.some(e => e.source === at) ? undefined : ""} data-first={links.some(e => e.target === at) ? undefined : ""}>
        <strong>{focus.node_id}</strong><span>{focus.feature_type}</span>
        <span>Layer {focus.layer} · {focus.ctx_idx === -1 ? "All positions" : `Token ${focus.ctx_idx} “${m.prompt_tokens[focus.ctx_idx]}”`}</span>
        {focus.activation != null && <span>Activation {signed(focus.activation, 3)}</span>}
        {focus.preactivation != null && <span>Preactivation {signed(focus.preactivation, 3)}</span>}
        {focus.influence != null && <span>Influence {signed(focus.influence, 3)}</span>}
        {focus.clerp && <p>{focus.clerp}</p>}
      </div>{column(false)}</div>
    <details className={g.provenance}><summary>Graph provenance</summary>{file} · {m.transcoder_list?.join(", ") || "No transcoder list supplied"}{m.revision && <p>Model revision · {m.revision}</p>}
      {m.architecture && m.block_structure && m.accumulation && <p>{m.architecture} · {m.block_structure} blocks · fit on {m.fit_device} · trace on {m.device} · {m.accumulation} accumulation</p>}
      {m.transcoder_sha256 && <p>Transcoder SHA-256 · {m.transcoder_sha256}</p>}
      {m.dataset_sha256 && <p>Dataset SHA-256 · {m.dataset_sha256}</p>}
      {m.fit_dataset_sha256 && <p>Fitting dataset SHA-256 · {m.fit_dataset_sha256}</p>}
      {m.method && <p>Method · {m.method} {m.direction}</p>}
      <p>{m.prompt_tokens.join("")}</p></details>
  </>;
}
