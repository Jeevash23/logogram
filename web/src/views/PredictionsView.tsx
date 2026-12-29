import { useEffect, useMemo, useRef, useState } from "react";

import { api } from "../api/client";
import type { LensRef, PredictionReport, PredictionSettings, TrainedLens } from "../api/types";
import { Button, Callout, Empty, Field, Input, Segmented, Select, Spinner } from "../components/ui";
import { font, inkRing, prepareCanvas, useChromeColors, useElementSize } from "../lib/canvas";
import { analysisSourceFor, predictionSettingsKey } from "../lib/analysis";
import { logitAxis, probabilityAxis } from "../lib/ticks";
import { num, pct, promptLabel, signed, visibleToken } from "../lib/format";
import { trainedOnText } from "../lib/training";
import { useActiveRun, useAnalysisContext } from "../lib/hooks";
import { formFromSpec, useStore } from "../store/app";
import { sameData } from "../lib/formHistory";
import s from "./views.module.css";
import p from "./PredictionsView.module.css";

export function PredictionsView() {
  const model = useStore(st => st.model);
  const dataset = useStore(st => st.datasetPath);
  const index = useStore(st => st.promptIndex);
  const token = useStore(st => st.tokenPosition);
  const selectedLayer = useStore(st => st.selection?.layer);
  const context = useAnalysisContext();
  const run = useActiveRun();
  const saved = useStore(st => analysisSourceFor(st) === "run" ? st.runDetails[st.activeRunId ?? ""]?.spec.predictions : st.form.predictions);
  const form = useStore(st => st.form);
  const savedReport = useStore(st => analysisSourceFor(st) === "run" ? st.runDetails[st.activeRunId ?? ""]?.predictions : null);
  const [which, setWhich] = useState<"clean" | "corrupt">(saved?.which ?? "clean");
  const [positionMode, setPositionMode] = useState<"last" | "index">(saved?.position.kind ?? "last");
  const [positionText, setPositionText] = useState(String(saved?.position.kind === "index" ? saved.position.index : 0));
  const position = positionText.trim() ? Number(positionText) : NaN;
  const [topK, setTopK] = useState(saved?.top_k ?? 5);
  const [method, setMethod] = useState<PredictionSettings["method"]>(saved?.method ?? "final_norm_logit_lens");
  const [lens, setLens] = useState<LensRef | null>(saved?.lens ?? null);
  const lenses = useLenses();
  // A lens just trained, chosen from the training dialog.
  const chosen = useStore(st => st.chosenLens);
  useEffect(() => {
    if (!chosen) return;
    setMethod("tuned_lens"); setLens(chosen); useStore.setState({ chosenLens: null });
  }, [chosen]);
  const [response, setResponse] = useState<{ key: string; report: PredictionReport } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const request = useRef(0);
  const tuned = method === "tuned_lens";
  const settings: PredictionSettings = { method, lens: tuned ? lens : null, which, position: positionMode === "last" ? { kind: "last" } : { kind: "index", index: position }, top_k: topK, prompt_index: index };
  const settingsKey = predictionSettingsKey(settings);
  const requestKey = `${context.key}|${settingsKey}`;
  const data = response?.key === requestKey ? response.report : null;
  useEffect(() => {
    request.current += 1; setResponse(savedReport && predictionSettingsKey(savedReport.settings) === settingsKey ? { key: requestKey, report: savedReport } : null); setError(null); setLoading(false);
    return () => { request.current += 1; };
  }, [context.key, settingsKey, savedReport]);
  const supported = model.info?.extra?.prediction_method === "final_norm_logit_lens";
  const valid = Number.isInteger(topK) && topK >= 1 && topK <= 20 && (positionMode === "last" || Number.isInteger(position)) && (!tuned || !!lens);
  const ready = model.state === "ready" && !!dataset && context.n > 0 && !context.error && supported && valid;

  const measure = async () => {
    if (!dataset || !ready) return;
    const seq = ++request.current;
    setLoading(true); setError(null); setResponse(null);
    try {
      const report = await api.predictions({ dataset, index, settings, ...context.options });
      if (seq === request.current) setResponse({ key: requestKey, report });
    } catch (e) { if (seq === request.current) setError((e as Error).message); }
    finally { if (seq === request.current) setLoading(false); }
  };
  // Only when asked: measuring leaves the experiment being set up as it is. With a run open, what is
  // read here has that run's settings, so the diagnostic goes with them: into a copy of the run.
  const fromRun = useStore(st => analysisSourceFor(st) === "run") && !!run.detail;
  // The same diagnostic in another experiment's form isn't in a copy of this run.
  const copy = fromRun && run.detail ? formFromSpec(run.detail.spec) : null;
  const added = !!form.predictions && predictionSettingsKey(form.predictions) === settingsKey
    && (!copy || sameData({ ...copy, predictions: null }, { ...form, predictions: null }));
  const addToExperiment = () => {
    const st = useStore.getState();
    st.replaceForm({ ...(copy ?? st.form), predictions: settings }, fromRun ? {} : { notice: "Prediction diagnostic added to the experiment form" });
  };
  const selectLayer = (layer: number) => useStore.getState().select({ layer, part: "resid", kind: "resid_post", positionKey: String(data?.position ?? -1) });

  return <div className={s.view}>
    <div className={s.head}><div className={s.titleBlock}><h1 className={s.title}>What each layer would predict</h1><p className={s.subtitle}>Read how the residual stream’s vocabulary projection changes across the model.</p></div><span className={p.methodTag}>{tuned ? "Tuned lens" : "Logit lens"}</span></div>
    <section className={p.method} aria-label="Prediction method">{tuned
      ? <><h2>Affine translator, then final norm + vocabulary projection</h2><p>At each layer’s residual output, apply the tuned lens’s translator for that layer (a matrix and a bias, trained in this project so that the readout predicts what the model predicts), then recompute the final normalization and apply the vocabulary projection. Layers without a translator are read as the logit lens reads them. A tuned lens reads earlier layers more faithfully than the logit lens, but it is fitted to the model’s final prediction on a corpus: it is a diagnostic, not a causal effect.</p></>
      : <><h2>Final norm + vocabulary projection</h2><p>At each layer’s residual output, recompute the model’s final normalization and apply its vocabulary projection, including bias. Softmax gives the displayed probabilities. These intermediate projections are a diagnostic; they are not causal effects or calibrated early predictions.</p></>}<p className={s.small}>{context.label} · original length-group batch composition preserved</p></section>
    <div className={p.controls}>
      <Field label="Method"><Segmented label="Prediction method" value={method} onChange={setMethod} options={[{ value: "final_norm_logit_lens", label: "Logit lens" }, { value: "tuned_lens", label: "Tuned lens" }]} /></Field>
      {tuned && <Field label="Tuned lens"><Select value={lens?.name ?? ""} onChange={e => { const found = lenses.find(x => x.name === e.target.value); setLens(found ? { name: found.name, sha256: found.sha256 ?? null } : null); }}>
        <option value="">{lenses.some(x => x.fits) ? "Choose a lens" : "No lens for this model"}</option>
        {lenses.map(x => <option key={x.name} value={x.name} disabled={!x.fits}>{x.name}{x.fits ? ` · layers ${(x.layers ?? []).join(", ")}` : x.error ? " · can’t be read" : ` · trained on ${trainedOnText(x.model)}`}</option>)}
      </Select></Field>}
      {tuned && <Button onClick={() => useStore.setState({ trainDialog: "lens" })}>Train a tuned lens…</Button>}
      <Field label="Prompt variant"><Segmented label="Prediction prompt variant" value={which} onChange={setWhich} options={[{ value: "clean", label: "Clean" }, { value: "corrupt", label: "Corrupt" }]} /></Field>
      <Field label="Read at position"><Select value={positionMode} onChange={e => setPositionMode(e.target.value as "last" | "index")}><option value="last">Last token</option><option value="index">Token index</option></Select></Field>
      {positionMode === "index" && <Field label="Token index"><Input type="number" step={1} value={positionText} onChange={e => setPositionText(e.target.value)} /></Field>}
      <Field label="Top tokens per layer"><Select value={topK} onChange={e => setTopK(Number(e.target.value))}>{Array.from({ length: 20 }, (_, i) => i + 1).map(k => <option key={k} value={k}>{k}</option>)}</Select></Field>
      {token !== null && <Button onClick={() => { setPositionMode("index"); setPositionText(String(token)); }}>Use selected token {token}</Button>}
      <Button variant="primary" disabled={!ready || loading} onClick={() => void measure()}>{loading ? "Measuring…" : "Measure predictions"}</Button>
    </div>
    <div className={p.keep}>
      <p className={s.small}>{promptLabel(index, context.n)} · Measuring changes nothing in the experiment you are setting up. To save these predictions with a run, {fromRun ? "set up a copy of the open run with this diagnostic in it" : "add the diagnostic to the experiment"}.</p>
      <Button size="small" disabled={!valid || added} onClick={addToExperiment}>{added ? "In the experiment" : fromRun ? "Add this diagnostic to a copy of the run" : "Add this diagnostic to the experiment"}</Button>
    </div>
    {savedReport && data !== savedReport && <Button onClick={() => {
      const settings = savedReport.settings; setMethod(settings.method); setLens(settings.lens ?? null); setWhich(settings.which); setPositionMode(settings.position.kind); if (settings.position.kind === "index") setPositionText(String(settings.position.index)); setTopK(settings.top_k); useStore.getState().setPromptIndex(settings.prompt_index);
    }}>Open saved diagnostic · prompt {savedReport.index}</Button>}
    {data && data === savedReport && <p className={s.small}>Saved diagnostic from {run.detail?.spec.name} · available without loading the model</p>}
    {(context.error || error) && <Callout tone="error">{context.error ?? error}</Callout>}
    {!data && (model.state !== "ready" ? <Empty title="Load the model to inspect its layer predictions" action={<Button onClick={() => useStore.setState({ modelDialogOpen: true })}>Load a model</Button>}>This view computes a diagnostic using the model’s actual weights.</Empty> : !supported ? <Callout>Per-layer predictions need the model’s final normalization and unembedding to reproduce its output. For the loaded model they didn’t when it loaded, so this diagnostic would misdescribe it.</Callout> : !dataset ? <Empty title="Choose prompts first" action={<Button onClick={() => useStore.getState().setView("prompts")}>Set up prompts</Button>}>The diagnostic uses one prompt from the selected dataset.</Empty> : null)}
    {loading && <Spinner label="Projecting each layer’s residual output…" />}
    {data && <>
      <div className={p.reportHeading}><div><h2>Prompt {data.index} · token {data.position} <span>{visibleToken(data.tokens[data.position])}</span></h2><p className={s.small}>{data.settings.which} input · {data.layers.length} layers{data.lens ? ` · tuned lens ${data.lens.name} (${data.lens.sha256.slice(0, 12)}), translators for layers ${data.lens.layers.join(", ")}` : " · logit lens"}</p>
        <details className={p.batch}><summary title={`Prompts ${data.batch_members.join(", ")}`}>batch of {data.batch_members.length}</summary>The prompts measured together: {data.batch_members.join(", ")}. Another batch can change the last digits.</details></div><Button disabled={selectedLayer === undefined} onClick={() => { if (selectedLayer !== undefined) selectLayer(selectedLayer); useStore.setState({ exploreMode: "layer" }); useStore.getState().setView("explore"); }}>Open selected layer</Button></div>
      {data.position !== data.tokens.length - 1 && <Callout>The answer and distractor below are the dataset’s reference tokens. At this earlier position, they are not necessarily the expected next token.</Callout>}
      {data.answer_reading === "set" && <p className={s.small}>The answer and distractor are sets of tokens: each layer’s probability is summed over a set’s members.</p>}
      {data.answer_reading === "first_token" && <Callout>The answer or distractor is several tokens. The lens predicts one token, so it reads the probability of each one’s first token only.</Callout>}
      <PredictionTrace data={data} selectedLayer={selectedLayer} />
      <div className={p.tableScroll}><table className={`${s.table} ${p.table}`}><caption>Per-layer vocabulary projections. Select a layer to inspect its residual output.</caption><thead><tr><th scope="col">Layer</th><th scope="col">Top projected tokens · probability</th><th scope="col">Answer · {visibleToken(data.answer)}</th><th scope="col">Distractor · {visibleToken(data.distractor)}</th><th scope="col">Logit difference</th></tr></thead><tbody>{data.layers.map(layer => <tr key={layer.layer} aria-selected={selectedLayer === layer.layer}><th scope="row"><button type="button" aria-label={`Select residual output of layer ${layer.layer}`} aria-pressed={selectedLayer === layer.layer} onClick={() => selectLayer(layer.layer)}>Layer {layer.layer}</button>{data.lens && <small className={p.readout}>{layer.readout === "tuned_lens" ? "tuned lens" : "logit lens"}</small>}</th><td><div className={p.tokens}>{layer.top.map((t, i) => <span key={t.id} title={`Token id ${t.id} · probability ${t.prob.toPrecision(8)}`}><small>{i + 1}</small><strong>{visibleToken(t.token) || "∅"}</strong><span>{pct(t.prob, 2)}</span></span>)}</div></td><td>{pct(layer.answer_prob, 3)}</td><td>{pct(layer.distractor_prob, 3)}</td><td>{signed(layer.logit_diff, 3)}</td></tr>)}</tbody></table></div>
      {data.issues.map(issue => <Callout key={`${issue.index}-${issue.kind}`}>Prompt {issue.index}: {issue.message}</Callout>)}
    </>}
  </div>;
}

type Traced = "logit_diff" | "probability";

/** The answer against the distractor, layer by layer: how far ahead it is in logits, or each one's
 * probability. A probability stays near zero until a layer singles its token out, where the logit
 * difference already moves. */
function PredictionTrace({ data, selectedLayer }: { data: PredictionReport; selectedLayer?: number }) {
  const host = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const { width } = useElementSize(host);
  const colors = useChromeColors();
  const [traced, setTraced] = useState<Traced>("logit_diff");
  const difference = traced === "logit_diff";
  const plot = useMemo(() => {
    if (difference) {
      const { min, max, ticks, digits } = logitAxis(data.layers.map((l) => l.logit_diff));
      return { min, max, ticks: ticks.map((value) => ({ value, text: value === 0 ? "0" : num(value, digits) })), lines: [{ values: data.layers.map((l) => l.logit_diff), second: false }] };
    }
    const { max, ticks, digits } = probabilityAxis(Math.max(...data.layers.flatMap(l => [l.answer_prob, l.distractor_prob])));
    return { min: 0, max, ticks: ticks.map((value) => ({ value, text: pct(value, digits) })), lines: [
      { values: data.layers.map((l) => l.distractor_prob), second: true },
      { values: data.layers.map((l) => l.answer_prob), second: false },
    ] };
  }, [data, difference]);
  useEffect(() => {
    if (!canvas.current || width < 1) return;
    const height = 215, left = 52, right = 20, top = 16, bottom = 30;
    const ctx = prepareCanvas(canvas.current, width, height);
    if (!ctx) return;
    const x = (i: number) => left + i / Math.max(1, data.layers.length - 1) * (width - left - right);
    const y = (v: number) => top + (plot.max - v) / (plot.max - plot.min) * (height - top - bottom);
    ctx.font = font(colors, 11, 450); ctx.textAlign = "right"; ctx.textBaseline = "middle"; ctx.lineWidth = 1;
    for (const { value, text } of plot.ticks) {
      ctx.fillStyle = colors.muted; ctx.fillText(text, left - 10, y(value));
      ctx.strokeStyle = difference && value === 0 ? colors.muted : colors.lineSoft;
      ctx.beginPath(); ctx.moveTo(left, y(value)); ctx.lineTo(width - right, y(value)); ctx.stroke();
    }
    for (const { values, second } of plot.lines) {
      ctx.strokeStyle = second ? colors.muted : colors.text;
      ctx.lineWidth = 2; ctx.setLineDash(second ? [5, 4] : []); ctx.beginPath();
      values.forEach((v, i) => i === 0 ? ctx.moveTo(x(i), y(v)) : ctx.lineTo(x(i), y(v))); ctx.stroke(); ctx.setLineDash([]);
      values.forEach((v, i) => { ctx.fillStyle = colors.surface; ctx.beginPath(); ctx.arc(x(i), y(v), 3, 0, Math.PI * 2); ctx.fill(); ctx.stroke(); });
      if (selectedLayer !== undefined && selectedLayer < values.length && !second) inkRing(ctx, x(selectedLayer) - 4, y(values[selectedLayer]) - 4, 8, 8, colors.signal, colors.surface);
    }
    ctx.font = font(colors, 11, 450); ctx.fillStyle = colors.muted; ctx.textAlign = "center";
    const every = Math.max(1, Math.ceil(data.layers.length / Math.max(2, Math.floor(width / 55))));
    data.layers.forEach((layer, i) => { if (i % every === 0 || i === data.layers.length - 1) ctx.fillText(`L${layer.layer}`, x(i), height - 10); });
  }, [width, data, selectedLayer, colors, plot, difference]);
  const [answer, distractor] = [visibleToken(data.answer), visibleToken(data.distractor)];
  return <div className={p.trace} ref={host}>
    <div className={p.traceControls}>
      <Segmented label="What the chart shows" value={traced} onChange={setTraced} options={[{ value: "logit_diff", label: "Logit difference" }, { value: "probability", label: "Probability" }]} />
      <div className={p.legend}>{difference
        ? <span>{answer} − {distractor}, in logits. Above zero the layer has {answer} ahead of {distractor}.</span>
        : <><span><i />Answer · {answer}</span><span><i className={p.dashed} />Distractor · {distractor}</span></>}</div>
    </div>
    <canvas ref={canvas} role="img" aria-label={`${difference ? "Logit difference between answer and distractor" : "Projected answer and distractor probability"} by layer. Exact values and layer selection are in the table below.`} />
  </div>;
}

/** The tuned lenses trained in the project, each saying whether it reads the loaded model; read
 * again when the model changes or a training ends. */
function useLenses(): TrainedLens[] {
  const version = useStore(st => st.trainedVersion);
  const modelKey = useStore(st => st.model.info ? `${st.model.info.id}@${st.model.info.revision}:${st.model.info.process_weights}` : "");
  const [lenses, setLenses] = useState<TrainedLens[]>([]);
  useEffect(() => {
    let cancelled = false;
    api.lenses().then(list => !cancelled && setLenses(list), () => !cancelled && setLenses([]));
    return () => { cancelled = true; };
  }, [version, modelKey]);
  return lenses;
}
