import * as DropdownMenu from "@radix-ui/react-dropdown-menu";
import { useCallback, useEffect, useId, useLayoutEffect, useMemo, useRef, useState, type ReactNode, type RefObject } from "react";

import type { ExperimentSpec, Layout, Side, SiteBase, SiteResult, Spec, SteeringFeature, Summary } from "../api/types";
import { Heatmap, type Axis } from "../components/Heatmap/Heatmap";
import { ScaleBar } from "../components/Heatmap/ScaleBar";
import { Logogram } from "../components/Logogram";
import { Button, Callout, Checkbox, Dialog, Field, Input, Select, Empty, Icon, menuClasses, Progress, Segmented } from "../components/ui";
import { divergingScale, niceBound, SCALE_FLOOR, type ColorScale, type ResolvedTheme } from "../lib/color";
import { ago, capitalize, ci, count, duration, num, pct, plural, qText, shortRevision, signed } from "../lib/format";
import { modelName, siteValue, useActiveRun, useArchitecture, useRunProfile } from "../lib/hooks";
import { findSite, gridKey, layoutTitle, queryHeadsText, selectionOfSite, siteGrid, type Selection } from "../lib/sites";
import { componentGraph } from "../lib/attributionGraph";
import { baselineWarning } from "../lib/thresholds";
import { metricWords } from "../lib/metrics";
import { baselineText, chatTemplateText, experimentText, graphText, layersText, measureOf, measureWords, positionText, readoutText, receiverLabel, saeWritesText, sharesKeys } from "../lib/spec";
import { useStore } from "../store/app";
import { Distribution } from "../components/Distribution";
import { api } from "../api/client";
import { copyText } from "../components/CopyCommand";
import { usesFeatures } from "../lib/buildSpec";
import { downloadBlob, exportFigure } from "../lib/export";
import { environmentChanges, environmentNote } from "../lib/environment";
import { ReplayDialog } from "../components/ReplayDialog";
import { CircuitDialog } from "../components/CircuitDialog";
import { rankedSites, universeText } from "../lib/circuits";
import { freshName, generatorOf } from "../lib/freshPrompts";
import { sameModel } from "../lib/analysis";
import { membershipText, sweepsOf, sweepsOfRun } from "../lib/sweeps";
import { CircuitResults } from "./CircuitResults";
import { DASResults, ProbeResults } from "./DirectionResults";
import { EdgeResults } from "./EdgeResults";
import { Continuations } from "./Continuations";
import { FlagMark, Forest } from "./Forest";
import { HeadReadsTable } from "./HeadReads";
import { NeuronResults } from "./NeuronResults";
import { PromptEffects } from "./PromptEffects";
import s from "./views.module.css";
import r from "./ResultsView.module.css";

/** How many of an estimate's strongest sites "Verify by patching" patches for real. */
const VERIFY_TOP = 10;
/** How many of an edge attribution's strongest edges "Verify by path patching" measures. */
const VERIFY_EDGES = 20;

/** The results whose strongest sites are also shown prompt by prompt: one row per site, no variants. */
const PROMPTED = new Set<Layout["kind"]>(["heads", "head_inputs", "layer_position", "layer_components", "neurons", "sites"]);
/** The results drawn as a map, which leads the page. */
const MAPPED = new Set<Layout["kind"]>(["heads", "head_inputs", "layer_position", "layer_components", "steering", "das", "neurons"]);

export function ResultsView() {
  const run = useActiveRun();
  const selection = useStore((st) => st.selection);
  const select = useStore((st) => st.select);
  const metric = useStore((st) => st.mapMetric);
  const scaleMode = useStore((st) => st.scaleMode);
  const theme = useStore((st) => st.theme);
  const flags = useStore((st) => (run.id ? st.flags[run.id] : undefined));
  const cellValues = useStore((st) => st.cellValues);
  const profile = useRunProfile(run);
  const runs = useStore((st) => st.runs);
  const job = useStore((st) => st.job);
  const environment = useStore((st) => st.environment);
  useEffect(() => useStore.getState().loadEnvironment(), []);
  const listing = runs.find((x) => x.id === run.id);
  // Where a finished run ran, against where a rerun here would run.
  const environmentText = useMemo(
    () => (run.detail?.summary ? environmentNote(environmentChanges(run.detail.manifest, run.detail.spec, environment)) : null),
    [run.detail, environment],
  );
  // A title someone gave the run is shown instead of its spec's name.
  const title = listing ? listing.title : run.detail?.listing?.title;

  const bound = useMemo(() => {
    if (scaleMode === "unit" && metric === "effect") return 1;
    return niceBound(Object.values(run.results).map((x) => siteValue(x, metric)), SCALE_FLOOR[metric]);
  }, [run.results, metric, scaleMode]);
  const color = useMemo(() => divergingScale(bound, theme), [bound, theme]);
  const flagged = useMemo(() => new Set(flags?.sites ?? []), [flags]);
  // Stays the same array while a run streams progress, so the lists below aren't sorted again.
  const resultList = useMemo(() => Object.values(run.results), [run.results]);
  // A finished run's single heads, attention or MLP outputs, strongest first: the top of them can
  // be tested as a circuit.
  const ranked = useMemo(() => rankedSites(run.detail?.summary?.sites ?? []), [run.detail?.summary]);
  const [circuitOpen, setCircuitOpen] = useState(false);
  const arch = useArchitecture();

  if (!run.id) {
    return (
      <div className={s.view}>
        <Empty
          title="No run selected"
          action={
            <Button variant="primary" onClick={() => useStore.getState().setView("experiment")}>
              Set up an experiment
            </Button>
          }
        >
          Start an experiment, or pick a run from the history.
        </Empty>
      </div>
    );
  }
  const spec = run.detail?.spec;
  const status = run.live?.status === "running" ? "running" : listing?.status ?? (run.detail?.summary ? "finished" : "draft");
  // Running in another process: nothing streams here until it ends.
  const elsewhere = status === "running" && run.live?.status !== "running" && !!listing?.elsewhere;
  const summary = run.detail?.summary;
  const manifest = run.detail?.manifest;
  // A cancelled or failed run that kept what finished: its results are shown like a finished
  // run's, with a note saying how far it got.
  const partial = status === "cancelled" || status === "failed" ? summary?.partial ?? listing?.partial ?? null : null;
  const layout = run.layout;
  const selectedSite = findSite(run.sites, selection);

  const metricSpec = summary?.metric ?? spec?.metric;
  const words = measureWords(spec?.experiment, metricSpec);
  const measured = metricWords(metricSpec);
  const attribution = measureOf(spec?.experiment) === "attribution";
  // A probe's values are accuracies: the most accurate, not the largest in size. A learned
  // subspace run is about its learned subspaces, beside the whole site and a random subspace.
  const accuracy = layout?.kind === "probe";
  const value = accuracy || layout?.kind === "site_sets" || layout?.kind === "edges" ? "effect" : metric;
  const strongest = resultList
    .filter(x => siteValue(x, value) !== null && !x.variant?.control && (layout?.kind !== "das" || x.variant?.subspace === "learned"))
    .sort((a, b) => accuracy ? (b.effect.mean ?? 0) - (a.effect.mean ?? 0)
      : Math.abs(b[value].mean ?? 0) - Math.abs(a[value].mean ?? 0))[0];
  const chosen = selectedSite && !accuracy ? run.results[selectedSite.index] : null;
  const shown = chosen ?? strongest;
  const estimate = shown?.[value];
  const warning = summary && baselineWarning(summary.warnings);
  const held = summary?.features?.reported_on;
  const frozen = spec?.scope.kind === "sites" ? spec.scope.report_on : null;
  // A sweep drawn as a map: the map leads, with the strongest or selected effect beside it, and the
  // baseline is part of the method line. Runs with other figures of their own keep them in a row.
  const pictured = !!layout && MAPPED.has(layout.kind) && !summary?.features && !summary?.steering;
  const leading = summary && shown && estimate && !summary.probe && (
    <div className={r.wide}>
      <dt>{chosen ? (value === "delta" ? "Selected raw change" : "Selected effect") : value === "delta" ? "Largest raw change" : attribution ? "Largest direct effect" : summary.acdc ? "Largest change when removed" : layout?.kind === "das" ? "Strongest learned subspace" : "Strongest effect"}</dt>
      <dd className="figure">
        <button type="button" className={r.figureLink} onClick={() => select(selectionOfSite(shown))}>
          <span className={r.swatch} style={{ background: color(siteValue(shown, value) ?? 0) }} aria-hidden="true" />
          {shown.label} <span className={r.figureValue}>{signed(estimate.mean, 2)}</span>
        </button>
        <span className={r.interval}>
          {estimate.lo != null && estimate.hi != null
            ? `${run.ciLevel}% CI ${ci(estimate.lo, estimate.hi, 2)}${estimate.lo <= 0 && estimate.hi >= 0 ? " · includes zero" : ""}`
            : "Interval unavailable"}
          {measureOf(spec?.experiment) === "intervention" && shown.patched_logit_diff != null && <> · {shown.sign_flips}/{shown.n} preference flips</>}
        </span>
      </dd>
    </div>
  );
  const provenance = [
    status === "running" ? (elsewhere ? "Running in another process" : "Running") : status === "finished" ? `Finished ${ago(manifest?.finished_at)}` : status === "draft" ? "Not run yet" : status === "failed" ? "Failed" : "Cancelled",
    manifest?.wall_time_s !== undefined && manifest?.wall_time_s !== null ? duration(manifest.wall_time_s) : null,
    manifest?.device?.name ? `on ${manifest.device.name}` : null,
  ].filter(Boolean).join(" · ");

  const controls = layout && layout.kind !== "site_sets" && layout.kind !== "edges" && layout.kind !== "probe" && (
    <div className={r.controls}>
      {MAPPED.has(layout.kind) && <span className={s.panelTitle}>{layoutTitle(layout)}</span>}
      <Segmented label="Result values" value={metric} onChange={mapMetric => useStore.setState({ mapMetric })} options={[{ value: "effect", label: words.effect }, { value: "delta", label: words.delta }]} />
      <Segmented label="Result scale" value={scaleMode} onChange={scaleMode => useStore.setState({ scaleMode })} options={[{ value: "auto", label: "Fit" }, { value: "unit", label: "±1", disabled: metric !== "effect" }]} />
      {layout.kind !== "neurons" && <Checkbox checked={cellValues} onChange={(v) => useStore.setState({ cellValues: v })}>Show values</Checkbox>}
      {MAPPED.has(layout.kind) && flagged.size > 0 && (
        <span className={r.flagNote}>
          <FlagMark /> {flagged.size} conclusion{flagged.size === 1 ? "" : "s"} changed in the robustness check
        </span>
      )}
      <span className={r.controlsSpacer} />
      {MAPPED.has(layout.kind) && <ScaleBar bound={bound} theme={theme} label={metric === "effect" ? words.effect : words.delta} />}
    </div>
  );
  const elsewhereLinks = (
    <div className={r.links}>
      {layout && layout.kind !== "neurons" && layout.kind !== "head_inputs" && <Button size="small" variant="ghost" icon="explore" onClick={() => { useStore.setState({ exploreMode: "atlas" }); useStore.getState().setView("explore"); }}>Show on the model map</Button>}
      {run.detail?.predictions && <Button size="small" variant="ghost" onClick={() => useStore.getState().setView("predictions")}>Open saved predictions</Button>}
    </div>
  );

  return (
    <div className={`${s.view} ${r.results}`}>
      <div className={r.hero}>
        <Logogram
          seed={run.id}
          profile={profile}
          size={76}
          className={r.glyph}
          title={profile ? "This run's logogram: layers run clockwise from the top; the ink swells outward where a layer's strongest effect is positive and inward where it is negative." : undefined}
        />
        <div className={r.heroText}>
          <span className="eyebrow">{provenance}</span>
          <h1 className={r.title}>{title || spec?.name || run.id}</h1>
          {title && spec && title !== spec.name && <p className={r.specName}>Spec name: {spec.name}</p>}
          {spec && <MethodsLine spec={spec} n={summary?.n_prompts ?? run.live?.nPrompts} clusters={summary?.statistics.clusters} grouped={sharesKeys(summary?.model)} baseline={pictured && summary ? <BaselineWords summary={summary} short={measured.short} /> : null} />}
          {spec?.notes?.trim() && <RunNotes text={spec.notes.trim()} />}
          <SweepNote runId={run.id} />
          {environmentText && (
            <p className={r.environment} role="note">
              <Icon name="info" size={14} />
              {environmentText}
            </p>
          )}
        </div>
        <div className={r.heroActions}>
          {status === "finished" && (
            <>
              {spec?.experiment.kind === "edge_attribution" && (
                <Button
                  variant="primary"
                  disabled={job?.status === "running"}
                  onClick={() => void useStore.getState().startVerification(run.id as string, VERIFY_EDGES)}
                  tip={
                    job?.status === "running"
                      ? "A run is in progress. This can start when it finishes."
                      : "Path-patch the edges with the largest estimated effects, one at a time, and compare"
                  }
                >
                  Verify top {VERIFY_EDGES} by path patching
                </Button>
              )}
              {spec?.experiment.kind === "attribution_patching" && (
                <Button
                  variant="primary"
                  disabled={job?.status === "running"}
                  onClick={() => void useStore.getState().startVerification(run.id as string, VERIFY_TOP)}
                  tip={job?.status === "running" ? "A run is in progress. This can start when it finishes." : held ? "Patch discovery-ranked features on the same reporting prompts" : "Patch the sites with the largest estimated effects, for real, and compare"}
                >
                  {held ? `Verify ${Math.min(VERIFY_TOP, summary?.sites.length ?? 0)} on held-out prompts` : `Verify top ${VERIFY_TOP} by patching`}
                </Button>
              )}
              {run.id && summary && spec && ((spec.scope.kind === "heads" &&
                (spec.experiment.kind === "activation_patching" || spec.experiment.kind === "attribution_patching")) ||
                spec.scope.kind === "graph") &&
                <FreshPrompts key={run.id} id={run.id} spec={spec} summary={summary} busy={job?.status === "running"} selected={selectedSite?.index} />}
              {ranked.length > 0 && (
                <Button onClick={() => setCircuitOpen(true)} tip="Keep the strongest sites alone, 1, 2, 4, 8 … of them, and replace the rest of the model">
                  Test the top sites as a circuit
                </Button>
              )}
              <Button onClick={() => useStore.setState({ robustnessDialogOpen: true })} icon="refresh" data-tour="robustness">
                Check robustness
              </Button>
              {run.detail && <RunMenu runId={run.id} detail={run.detail} busy={job?.status === "running"} finished />}
            </>
          )}
          {spec && (status === "failed" || status === "cancelled" || status === "draft") && (
            <Button
              variant={status === "draft" ? "primary" : "secondary"}
              onClick={() =>
                status === "draft" && run.id
                  ? void useStore.getState().openDraft(run.id)
                  : useStore.getState().editRun(spec)
              }
            >
              {status === "draft" ? "Open in the form" : "Edit and rerun"}
            </Button>
          )}
          {partial && run.detail
            ? <RunMenu runId={run.id} detail={run.detail} busy={job?.status === "running"} />
            : spec && (status === "failed" || status === "cancelled") && <RerunButton runId={run.id} busy={job?.status === "running"} />}
        </div>
      </div>

      {status === "running" && !elsewhere && <RunningBanner />}
      {elsewhere && (
        <Callout title="This run is running in another process">
          Another process runs it (<code>logogram run</code>, a notebook or another Logogram), so its progress isn&rsquo;t shown here.
          Its results appear here when it finishes.
        </Callout>
      )}
      {partial && (
        <Callout
          tone={status === "failed" ? "error" : undefined}
          title={status === "failed" ? "This run failed before it finished" : "This run was cancelled before it finished"}
        >
          <strong>{partial.note}</strong> Nothing is drawn for the rest. Their statistics are computed as for a finished run.
          {(manifest?.error ?? listing?.error) && <> {manifest?.error ?? listing?.error}</>}
          {partial.left_out.length > 0 && (
            <ul className={r.leftOut} aria-label="What this run doesn't keep">
              {partial.left_out.map((item) => (
                <li key={item}>{item}</li>
              ))}
            </ul>
          )}
          {status === "failed" && run.detail?.traceback && <FailureDetails key={run.id} traceback={run.detail.traceback} />}
        </Callout>
      )}
      {status === "failed" && !partial && (
        <Callout tone="error" title="This run failed">
          {manifest?.error ?? listing?.error ?? "No error message was recorded."}
          {run.detail?.traceback && <FailureDetails key={run.id} traceback={run.detail.traceback} />}
        </Callout>
      )}
      {status === "cancelled" && !partial && (
        <Callout title="This run was cancelled">
          {manifest?.error ? `${manifest.error} ` : ""}Its spec and any dataset snapshot were kept.{" "}
          {spec && usesFeatures(spec.scope)
            ? "It has no results: a run of SAE features reports nothing before it ends, so it keeps none."
            : "It has no results: either nothing had finished when it stopped, or it ran on a version of Logogram before 0.5, which didn't keep what finished."}
        </Callout>
      )}
      {status === "draft" && !run.live && (
        <Callout title="This experiment hasn't run yet">Open it in the form and press Run.</Callout>
      )}

      {manifest?.derived_from?.kind === "verification" && <p className={r.sample}>
        Verification of {manifest.derived_from.run} · {manifest.derived_from.change}
      </p>}
      {manifest?.derived_from?.kind === "rerun" && manifest.derived_from.change && <p className={r.sample}>
        Replay of {manifest.derived_from.run} · {manifest.derived_from.change}
      </p>}
      {held && <p className={r.sample}>Selected on {summary?.features?.chosen_on?.length} prompts · estimated on {held.length} others. Verification keeps the original discovery order and the same reporting prompts.</p>}
      {frozen && <details className={r.sample}><summary>{frozen.length} frozen prompt rows · Show dataset indices</summary>{frozen.join(", ")}</details>}
      {warning && <div role="note" className={r.warning}><strong>Check the baseline. </strong>{warning}
        {metric === "effect" && <Button variant="ghost" size="small" onClick={() => useStore.setState({ mapMetric: "delta" })}>Show raw change</Button>}
      </div>}
      {summary && !pictured && (
        <dl className={r.figures} aria-label="The run at a glance">
          {summary.acdc ? (
            <>
              <div>
                <dt>Edges ACDC kept</dt>
                <dd className="figure">
                  {count(summary.acdc.n_kept)}
                  <span className={r.figureOf}> of {count(summary.acdc.n_edges)}</span>
                </dd>
              </div>
              <div>
                <dt>Faithfulness of the circuit</dt>
                <dd className="figure" title={`${run.ciLevel}% CI ${ci(summary.acdc.faithfulness.lo, summary.acdc.faithfulness.hi, 3)}`}>
                  {num(summary.acdc.faithfulness.mean, 2)}
                  <span className={r.figureOf}> {ci(summary.acdc.faithfulness.lo, summary.acdc.faithfulness.hi, 2)}</span>
                </dd>
              </div>
              <div>
                <dt>Threshold, in the {measured.short}</dt>
                <dd className="figure">{summary.acdc.threshold}</dd>
              </div>
            </>
          ) : summary.features ? (
            <>
              <div>
                <dt>SAE variance explained</dt>
                <dd className="figure">{pct(summary.features.fit.variance_explained)}</dd>
              </div>
              {summary.features.site_estimate != null && summary.features.features_estimate != null ? (
                <>
                  <div>
                    <dt>Estimated effect of the whole site</dt>
                    <dd className="figure">{signed(summary.features.site_estimate)}</dd>
                  </div>
                  <div>
                    <dt>Of it, through the features</dt>
                    <dd className="figure">{signed(summary.features.features_estimate)}</dd>
                  </div>
                  {summary.features.skip_estimate != null && (
                    <div>
                      <dt>Through the skip connection</dt>
                      <dd className="figure">{signed(summary.features.skip_estimate)}</dd>
                    </div>
                  )}
                </>
              ) : (
                <div>
                  <dt>Features per token</dt>
                  <dd className="figure">{num(summary.features.fit.l0, 1)}</dd>
                </div>
              )}
              {summary.features.chosen_on && summary.features.reported_on && (
                <>
                  <div>
                    <dt>Prompts that chose the features</dt>
                    <dd className="figure">{count(summary.features.chosen_on.length)}</dd>
                  </div>
                  <div>
                    <dt>Prompts they are reported on</dt>
                    <dd className="figure">{count(summary.features.reported_on.length)}</dd>
                  </div>
                </>
              )}
            </>
          ) : summary.probe ? (
            <>
              <div>
                <dt>Chance: the most common training class</dt>
                <dd className="figure">{num(summary.probe.chance, 2)}</dd>
              </div>
              <div>
                <dt>Held-out pairs measured</dt>
                <dd className="figure">{count(summary.probe.test.length)}</dd>
              </div>
              <div>
                <dt>Pairs that trained the probes</dt>
                <dd className="figure">{count(summary.probe.train.length)}</dd>
              </div>
            </>
          ) : summary.steering ? (
            <>
              <div>
                <dt>Held-out prompts measured</dt>
                <dd className="figure">{count(summary.steering.test.length)}</dd>
              </div>
              <div>
                <dt>{summary.steering.feature ? "Pairs that measured strength 1" : "Pairs that computed it"}</dt>
                <dd className="figure">{count(summary.steering.train.length)}</dd>
              </div>
              {(() => {
                const control = Object.values(run.results)
                  .filter((x) => x.variant?.control && x.effect.mean !== null)
                  .sort((a, b) => Math.abs(b.effect.mean ?? 0) - Math.abs(a.effect.mean ?? 0))[0];
                return control ? (
                  <div>
                    <dt>Largest random-control effect</dt>
                    <dd className="figure">{signed(control.effect.mean, 2)}</dd>
                  </div>
                ) : null;
              })()}
              {summary.steering.control && summary.steering.control.length > 0 && (
                <div>
                  <dt>Beat their random control</dt>
                  <dd className="figure">
                    {count(summary.steering.control.filter((c) => c.beats_control).length)}
                    <span className={r.figureOf}> of {count(summary.steering.control.length)}</span>
                  </dd>
                </div>
              )}
              {summary.steering.feature && summary.steering.feature.activations.length > 0 && (
                <div>
                  <dt>Strength 1: F{summary.steering.feature.feature}'s typical activation</dt>
                  <dd className="figure">{summary.steering.feature.activations.map((a) => num(a, 2)).join(", ")}</dd>
                </div>
              )}
            </>
          ) : summary.direct ? (
            <>
              <div>
                <dt>{summary.direct.prompts === "clean" ? "Clean" : "Corrupt"} logit diff</dt>
                <dd className="figure">{signed(summary.direct.logit_diff)}</dd>
              </div>
              <div>
                <dt>Attention writes</dt>
                <dd className="figure">{signed(summary.direct.attention)}</dd>
              </div>
              <div>
                <dt>MLPs write</dt>
                <dd className="figure">{signed(summary.direct.mlp)}</dd>
              </div>
              <div>
                <dt>Embeddings and biases</dt>
                <dd className="figure">{signed((summary.direct.embeddings ?? 0) + (summary.direct.biases ?? 0))}</dd>
              </div>
            </>
          ) : (
            <>
              <div>
                <dt>Clean {measured.short}</dt>
                <dd className="figure">{signed((summary.baseline.clean.metric ?? summary.baseline.clean.logit_diff).mean)}</dd>
              </div>
              <div>
                <dt>Corrupt {measured.short}</dt>
                <dd className="figure">{signed((summary.baseline.corrupt.metric ?? summary.baseline.corrupt.logit_diff).mean)}</dd>
              </div>
              <div>
                <dt>Gap the effects are measured against</dt>
                <dd className="figure">{num(summary.baseline.gap.mean)}</dd>
              </div>
            </>
          )}
          {strongest && summary.probe && (
            <div className={r.wide}>
              <dt>Most accurate probe</dt>
              <dd className="figure">
                <button type="button" className={r.figureLink} onClick={() => select(selectionOfSite(strongest))}>
                  {strongest.label} <span className={r.figureValue}>{num(strongest.effect.mean, 2)}</span>
                </button>
              </dd>
            </div>
          )}
          {leading}
        </dl>
      )}
      {run.id && ranked.length > 0 && <CircuitDialog open={circuitOpen} onOpenChange={setCircuitOpen} ranked={ranked} runId={run.id} />}
      {controls}
      {layout?.kind === "sites" && elsewhereLinks}
      {layout?.kind === "site_sets" && (
        <CircuitResults
          sites={run.sites}
          results={run.results}
          circuit={summary?.circuit}
          universe={summary?.circuit?.universe ?? layout.universe}
          effectLabel={words.effect}
          ciLevel={run.ciLevel}
          selectedIndex={selectedSite?.index ?? null}
          onSelect={(site) => select(selectionOfSite(site))}
        />
      )}
      {layout?.kind === "neurons" && (
        <div className={r.heat}>
          {leading && <dl className={r.lead}>{leading}</dl>}
          <NeuronResults
            layout={layout}
            sites={run.sites}
            results={run.results}
            metric={metric}
            color={color}
            bound={bound}
            effectLabel={words.effect}
            ciLevel={run.ciLevel}
            selectedIndex={selectedSite?.index ?? null}
            onSelect={(site) => select(selectionOfSite(site))}
            flagged={flagged}
            running={status === "running"}
            partial={!!partial}
          />
          {elsewhereLinks}
        </div>
      )}
      {layout?.kind === "edges" && run.id && (
        <EdgeResults
          runId={run.id}
          finished={status === "finished"}
          edges={summary?.edges ?? null}
          acdc={summary?.acdc ?? null}
          sites={run.sites}
          results={run.results}
          nLayers={summary?.model?.n_layers ?? arch?.nLayers ?? 1}
          nHeads={summary?.model?.n_heads ?? arch?.nHeads ?? 1}
          nKvHeads={summary?.model?.n_key_value_heads ?? summary?.model?.n_heads ?? arch?.nHeads ?? 1}
          theme={theme}
          effectLabel={words.effect}
          ciLevel={run.ciLevel}
          selectedIndex={selectedSite?.index ?? null}
          onSelect={(site) => select(selectionOfSite(site))}
          receiver={summary?.receiver ?? "receiver"}
          source={summary?.reference ?? "source"}
        />
      )}
      {layout?.kind === "probe" && run.id && (
        <ProbeResults
          runId={run.id}
          probe={summary?.probe}
          sites={run.sites}
          results={run.results}
          ciLevel={run.ciLevel}
          theme={theme}
          selectedIndex={selectedSite?.index ?? null}
          onSelect={(site) => select(selectionOfSite(site))}
          finished={status === "finished"}
        />
      )}
      {layout?.kind === "das" && run.id && (
        <DASResults
          runId={run.id}
          das={summary?.das}
          sites={run.sites}
          results={run.results}
          selectedIndex={selectedSite?.index ?? null}
          onSelect={(site) => select(selectionOfSite(site))}
          finished={status === "finished"}
        />
      )}
      {layout && layout.kind !== "sites" && layout.kind !== "site_sets" && layout.kind !== "neurons" && layout.kind !== "edges" && layout.kind !== "probe" && (
        <div className={r.grid}>
          {pictured && leading && <dl className={r.lead}>{leading}</dl>}
          <div className={r.heat} data-tour="map">
            <ResultsHeatmap
              layout={layout}
              sites={run.sites}
              results={run.results}
              metric={metric}
              experiment={spec?.experiment}
              measuredBy={metricSpec ?? undefined}
              color={color}
              theme={theme}
              flagged={flagged}
              selection={selection}
              showValues={cellValues}
              running={status === "running"}
              partial={!!partial}
            />
            {elsewhereLinks}
          </div>
          <div className={r.side}>
            {(layout.kind === "heads" || layout.kind === "head_inputs") && (
              <SweepSummary
                results={resultList}
                total={run.sites.length}
                unit={layout.kind === "heads" ? "heads" : layout.site === "q" ? "queries" : layout.site === "v" ? "values" : "keys"}
                label={`${capitalize(words.mean)} of each ${layout.kind === "heads" ? "head" : layout.site === "q" ? "query" : layout.site === "v" ? "value" : "key"}`}
              />
            )}
            <Forest measure={words.effect} ciLevel={run.ciLevel} results={resultList} selectedIndex={selectedSite?.index ?? null} onSelect={(site) => select(selectionOfSite(site))} flagged={flagged} />
          </div>
        </div>
      )}
      {layout?.kind === "sites" && (
        <Forest measure={words.effect} ciLevel={run.ciLevel} results={resultList} selectedIndex={selectedSite?.index ?? null} onSelect={(site) => select(selectionOfSite(site))} flagged={flagged} limit={50} />
      )}
      {run.id && layout && summary && PROMPTED.has(layout.kind) && !summary.features && (
        <PromptEffects key={run.id} runId={run.id} value={metric} effectLabel={metric === "effect" ? words.effect : words.delta} short={measured.short} theme={theme} ciLevel={run.ciLevel} unit={scaleMode === "unit"} />
      )}
      {run.id && spec && summary && layout?.kind === "heads" && !accuracy && <HeadReadsTable key={`${run.id} heads`} results={resultList} dataset={spec.dataset.path} n={summary.partial?.prompts_total ?? summary.n_prompts} measured={summary.n_prompts} statistics={spec.statistics} effectLabel={words.effect} />}
      {summary?.steering?.feature && <SteeredFeature feature={summary.steering.feature} trained={summary.steering.train.length} />}
      {run.detail?.continuations && <Continuations data={run.detail.continuations} selectedRow={selectedSite?.row ?? null} />}
      {summary && <Corrections summary={summary} />}

      {summary?.warnings.filter(w => w !== warning).map((w) => (
        <Callout key={w} title="Note">
          {w}
        </Callout>
      ))}
      {summary && <p className={s.faint}>{summary.metric.normalized_effect}.</p>}
    </div>
  );
}

const formatCell = (v: number) => num(v, Math.abs(v) >= 10 ? 0 : 2);

/** What steering along an SAE feature added: its decoder direction where the SAE writes, with
 * strength 1 at its typical activation. */
function SteeredFeature({ feature, trained }: { feature: SteeringFeature; trained: number }) {
  const typical = feature.activations.map((a) => num(a, 3)).join(", ");
  const fired = feature.fired.reduce((a, b) => a + b, 0);
  const measured = feature.measured.reduce((a, b) => a + b, 0);
  return (
    <p className={s.small}>
      Steered along feature {feature.feature} of {feature.sae.repo}
      {feature.sae.path ? `/${feature.sae.path}` : ""}: its decoder direction, added where the SAE writes,{" "}
      {saeWritesText(feature)}. Strength 1 adds what the feature writes at its typical activation, {typical}: the mean of its
      positive activations at the steered token of the clean and corrupt prompts of the {plural(trained, "training pair")}{" "}
      (positive in {count(fired)} of {count(measured)}).
      {feature.standardized ? " The SAE standardizes its inputs, so each prompt's vector is also scaled by the spread of its own activation there." : ""}
    </p>
  );
}

/**
 * Corrections for testing many sites at once: how many sites exclude zero with a band that holds
 * for all of them together, and how many are discoveries at the Benjamini–Hochberg q-value.
 */
function Corrections({ summary }: { summary: Summary }) {
  const st = summary.statistics;
  if (st.band_level === null || st.band_level === undefined) return null;
  // A probe's accuracy is never below zero: what it is tested against is its control (selectivity).
  if (summary.layout.kind === "probe") return null;
  const alpha = Math.round((1 - st.ci) * 1000) / 1000;
  // The corrections cover every row the run reports, steering's random controls included, as the
  // server computes them and the command line counts them. An edge attribution run lists only its
  // strongest edges, so the server counts them over every edge.
  const sites = summary.sites;
  const edges = summary.edges?.corrections ?? summary.acdc?.corrections;
  const banded = edges ? edges.banded : sites.filter((x) => x.band && (x.band.lo > 0 || x.band.hi < 0)).length;
  const discoveries = edges ? edges.discoveries : sites.filter((x) => x.q !== null && x.q !== undefined && x.q < alpha).length;
  const single = edges ? edges.single : sites.filter((x) => x.effect.lo !== null && x.effect.hi !== null && (x.effect.lo > 0 || x.effect.hi < 0)).length;
  const total = edges ? edges.edges : summary.sites.length;
  const unit = summary.layout.kind === "site_sets" ? "set" : summary.layout.kind === "edges" ? "edge" : "site";
  return (
    <section className={r.corrections} aria-label={`Corrected for the number of ${unit}s`}>
      <p className={r.correctionsText}>
        Corrected for {count(total)} {unit}s: <strong>{count(banded)}</strong> exclude zero with simultaneous
        bands and <strong>{count(discoveries)}</strong> have q below {alpha}, where {count(single)} intervals exclude zero one
        {" "}{unit} at a time.
      </p>
      <details className={r.correctionsMore}>
        <summary>What the corrections mean</summary>
        <p className={s.small}>
          With many sites, some intervals exclude zero by chance alone. A simultaneous band holds for every site at once, so a
          site whose band excludes zero still stands out after the number of sites is counted; a q-value is the share of
          false findings expected among the sites at least as strong.{st.multiple_comparisons ? ` ${st.multiple_comparisons}` : ""}
        </p>
      </details>
    </section>
  );
}

/**
 * The sweep as a heatmap. Each cell finds its site in a map built once per run, and the accessors
 * keep their identity while the run streams progress, so cells are drawn again only when results
 * arrive or the display changes.
 */
function ResultsHeatmap({
  layout,
  sites,
  results,
  metric,
  experiment,
  measuredBy,
  color,
  theme,
  flagged,
  selection,
  showValues,
  running,
  partial,
}: {
  layout: Layout;
  sites: SiteBase[];
  results: Record<number, SiteResult>;
  metric: "effect" | "delta";
  experiment: ExperimentSpec | undefined;
  /** The run's metric, which names its values. */
  measuredBy: { kind?: string | null; target?: Side | null } | undefined;
  color: ColorScale;
  theme: ResolvedTheme;
  flagged: Set<number>;
  selection: Selection | null;
  showValues: boolean;
  running: boolean;
  /** A run that stopped early: its missing sites weren't measured. */
  partial: boolean;
}) {
  const select = useStore((st) => st.select);
  const grid = useMemo(() => siteGrid(sites), [sites]);
  const rows: Axis[] = useMemo(() => layout.rows.map((x) => ({ key: x.key, label: x.label })), [layout]);
  const cols: Axis[] = useMemo(
    () =>
      layout.cols.map((x) => ({
        key: x.key,
        label: x.label,
        // Steering: strengths along the direction in ink, the random control muted.
        emphasis: layout.kind === "steering" ? !x.control : x.differs,
      })),
    [layout],
  );
  const words = useMemo(() => measureWords(experiment, measuredBy), [experiment, measuredBy]);
  const attribution = measureOf(experiment) === "attribution";
  const value = useCallback(
    (ri: number, ci_: number) => {
      const site = grid.get(gridKey(ri, ci_));
      return site ? siteValue(results[site.index], metric) : undefined;
    },
    [grid, results, metric],
  );
  const isFlagged = useCallback(
    (ri: number, ci_: number) => {
      const site = grid.get(gridKey(ri, ci_));
      return !!site && flagged.has(site.index);
    },
    [grid, flagged],
  );
  const onSelect = useCallback(
    (ri: number, ci_: number) => {
      const site = grid.get(gridKey(ri, ci_));
      if (site) select(selectionOfSite(site));
    },
    [grid, select],
  );
  const tooltip = useCallback(
    (ri: number, ci_: number) => (
      <CellTooltip
        site={grid.get(gridKey(ri, ci_)) ?? null}
        results={results}
        metric={metric}
        words={words}
        attribution={attribution}
        readers={layout.kind === "head_inputs" ? layout.cols[ci_]?.query_heads : undefined}
      />
    ),
    [grid, results, metric, words, attribution, layout],
  );
  const selectedSite = findSite(sites, selection);
  const selectedR = selectedSite?.row ?? null;
  const selectedC = selectedSite?.col ?? null;
  const selected = useMemo(() => (selectedR !== null && selectedC !== null ? { r: selectedR, c: selectedC } : null), [selectedR, selectedC]);
  const tokenAxis = layout.kind === "layer_position" && layout.cols[0]?.clean !== undefined;
  const place = useRef<HTMLDivElement>(null);
  const room = useRoomBelow(place);
  return (
    <div ref={place}>
      <Heatmap
        rows={rows}
        fitHeight={room}
        stretch={layout.kind === "layer_components" ? 1 : 1.75}
        cols={cols}
        value={value}
        color={color}
        theme={theme}
        rowTitle={layout.row_title}
        colTitle={layout.kind === "layer_position" ? (tokenAxis ? "Position (clean tokens of prompt 0)" : "Named position") : layout.col_title}
        tokens={tokenAxis}
        cellMax={layout.kind === "layer_components" ? 60 : layout.kind === "heads" || layout.kind === "head_inputs" ? 44 : 34}
        aspect={layout.kind === "layer_components" ? 0.45 : 1}
        showValues={showValues}
        format={formatCell}
        fade={running}
        missing={partial ? "Not measured" : undefined}
        selected={selected}
        flagged={isFlagged}
        onSelect={onSelect}
        tooltip={tooltip}
        ariaLabel={`${layoutTitle(layout)} results`}
      />
    </div>
  );
}

/** The height between an element's top, with its view scrolled to the start, and the foot of that
 * view: the room a map has on the first screen. It is read again when the window, the token strip or
 * what is above the element changes height. */
function useRoomBelow(ref: RefObject<HTMLElement | null>): number | null {
  const [room, setRoom] = useState<number | null>(null);
  const measure = useCallback(() => {
    const element = ref.current;
    const pane = element?.closest<HTMLElement>("[data-view-pane]");
    if (!element || !pane) return;
    const top = element.getBoundingClientRect().top - pane.getBoundingClientRect().top + pane.scrollTop;
    setRoom(Math.floor(pane.clientHeight - top));
  }, [ref]);
  // After every render, since what stands above may have come or gone, and whenever a part changes size.
  useLayoutEffect(measure);
  useEffect(() => {
    const pane = ref.current?.closest<HTMLElement>("[data-view-pane]");
    if (!pane) return;
    const observer = new ResizeObserver(measure);
    observer.observe(pane);
    for (const part of pane.firstElementChild?.children ?? []) observer.observe(part);
    return () => observer.disconnect();
  }, [ref, measure]);
  return room;
}

/** The baseline in the method line: the two prompts' scores and the gap between them, or, for a direct
 * attribution, the score it splits and what each part of the model writes of it. */
function BaselineWords({ summary, short }: { summary: Summary; short: string }) {
  if (summary.direct) {
    const d = summary.direct;
    return <>
      {d.prompts} logit diff <strong>{signed(d.logit_diff)}</strong>, of which attention writes <strong>{signed(d.attention)}</strong>,
      MLPs <strong>{signed(d.mlp)}</strong>, embeddings and biases <strong>{signed((d.embeddings ?? 0) + (d.biases ?? 0))}</strong>
    </>;
  }
  const { clean, corrupt, gap } = summary.baseline;
  return <>
    {short} <strong>{signed((clean.metric ?? clean.logit_diff).mean)}</strong> clean,{" "}
    <strong>{signed((corrupt.metric ?? corrupt.logit_diff).mean)}</strong> corrupt, gap <strong>{num(gap.mean)}</strong>
  </>;
}

/** The method as one quiet line: every choice that can change a number, in reading order. */
function MethodsLine({ spec, n, clusters, grouped = false, baseline }: {
  spec: Spec;
  n: number | undefined;
  clusters?: number | null;
  grouped?: boolean;
  /** What the model did before anything was intervened on, for a run whose figures aren't in a row. */
  baseline?: ReactNode;
}) {
  const e = spec.experiment;
  const scope = spec.scope;
  const site =
    scope.kind === "heads"
      ? "each head's output (z)"
      : scope.kind === "layer_position"
        ? scope.site.replace("_", " ")
        : scope.kind === "layer_components"
          ? scope.components.map((c) => c.replace("_", " ")).join(", ")
          : scope.kind === "features"
            ? `every feature of the SAE (keeping the top ${scope.top}${scope.choose_on !== null ? `, chosen on ${Math.round(scope.choose_on * 100)}% of the prompts with seed ${scope.seed} and reported on the rest` : ""})`
            : scope.kind === "site_sets"
              ? `${scope.sets.length} set${scope.sets.length === 1 ? "" : "s"} of sites${scope.universe ? ` (the rest of the model: ${universeText(scope.universe)})` : ""}`
              : scope.kind === "head_inputs"
                ? scope.input === "q" ? "each head's query" : `each key/value head's ${scope.input === "k" ? "key" : "value"}`
                : scope.kind === "neurons"
                  ? `every MLP neuron of ${layersText(scope.layers)}`
                  : scope.kind === "graph"
                    ? graphText(scope)
                    : scope.kind === "edges"
                      ? `${scope.edges.length} edge${scope.edges.length === 1 ? "" : "s"}, each alone`
                      : `${scope.sites.length} chosen site${scope.sites.length === 1 ? "" : "s"}`;
  const position =
    scope.kind === "heads" || scope.kind === "layer_components" || scope.kind === "features" || scope.kind === "head_inputs" || scope.kind === "neurons"
      ? positionText(scope.position)
      : scope.kind === "layer_position"
        ? scope.positions === "each"
          ? "every position"
          : "named positions"
        : scope.kind === "site_sets"
          ? "once per set"
          : scope.kind === "graph" || scope.kind === "edges"
            ? "every position"
            : scope.sites.map((x) => positionText(x.position)).filter((v, i, a) => a.indexOf(v) === i).join(", ");
  return (
    <p className={r.methods}>
      <strong>
        {e.kind === "activation_patching"
          ? e.direction === "clean_to_corrupt" ? "Patch clean → corrupt" : "Patch corrupt → clean"
          : e.kind === "direct_logit_attribution"
            ? `Direct logit attribution of the ${e.prompts} prompts`
            : e.kind === "attribution_patching"
              ? `${experimentText(e)} (attribution patching)`
              : e.kind === "path_patching"
                ? `Path patching ${e.direction === "clean_to_corrupt" ? "clean → corrupt" : "corrupt → clean"} into ${e.receivers.map((x) => receiverLabel(x, grouped)).join(", ")}${e.freeze_mlps ? ", MLPs held" : ""}`
                : e.kind === "steering"
                ? `Steer ${e.apply_to} ${e.direction?.kind === "sae_feature" ? `along SAE feature ${e.direction.feature}` : `→ ${e.apply_to === "clean" ? "corrupt" : "clean"}`} (${e.coefficients.map((c) => `×${c}`.replace("-", "−")).join(", ")}${e.control ? ", random control" : ""})`
                : e.kind === "edge_attribution"
                  ? `${experimentText(e)} (edge attribution)`
                  : e.kind === "acdc" || e.kind === "probe" || e.kind === "das" || e.kind === "subspace_patching"
                    ? experimentText(e)
                    : `Ablate (${baselineText(e.baseline)})`}
      </strong>
      {" "}{site}{scope.kind === "site_sets" ? ", each intervened on at once" : scope.kind === "graph" ? (e.kind === "acdc" ? ", removed one at a time" : ", summed over every position") : ` at ${position}`}
      <span className={r.sep}>·</span>
      {e.kind === "direct_logit_attribution"
        ? `logit difference, as a share of ${spec.metric?.normalization === "dataset_gap" ? "the mean" : "each prompt's"}`
        : !spec.metric
          ? "held-out accuracy, against chance and shuffled labels"
          : spec.metric.kind === "readout"
            ? `reading ${readoutText(spec.metric)}, normalized by ${spec.metric.normalization === "dataset_gap" ? "the dataset gap" : "each prompt's gap"}`
            : `${metricWords(spec.metric).label}, normalized by ${spec.metric.normalization === "dataset_gap" ? "the dataset gap" : "each prompt's gap"}`}
      {baseline && <><span className={r.sep}>·</span>{baseline}</>}
      {n !== undefined && <><span className={r.sep}>·</span>n = {count(n)}</>}
      {spec.tokenization.chat_template && <><span className={r.sep}>·</span>prompts {chatTemplateText(spec.tokenization.chat_template)}</>}
      <span className={r.sep}>·</span>{Math.round(spec.statistics.ci * 100)}% CI{spec.statistics.cluster ? `, resampling ${clusters ? `${count(clusters)} clusters` : "clusters"} of prompts with the same ${spec.statistics.cluster}` : ""}, {count(spec.statistics.bootstrap)} resamples, seed {spec.statistics.seed}
      <span className={r.sep}>·</span>{modelName(spec.model.id)}{spec.model.source === "local" ? `, local files ${(spec.model.sha256 ?? "").slice(0, 12)}` : spec.model.revision ? ` @ ${shortRevision(spec.model.revision)}` : ""}, {spec.model.dtype}
    </p>
  );
}

/** The sweeps this run is a value of, each with a way to it. */
function SweepNote({ runId }: { runId: string }) {
  const runs = useStore((st) => st.runs);
  const openSweep = useStore((st) => st.openSweep);
  const memberships = useMemo(() => sweepsOfRun(sweepsOf(runs), runId), [runs, runId]);
  if (memberships.length === 0) return null;
  return (
    <div className={r.sweeps}>
      {memberships.map(({ sweep, index }) => (
        <p key={sweep.id} className={r.sweepLine}>
          {membershipText(sweep, index)}{" "}
          <button type="button" className={r.sweepLink} onClick={() => openSweep(sweep.id)}>
            Show the sweep
          </button>
        </p>
      ))}
    </div>
  );
}

/**
 * The spec's notes, which say what was expected so the result can be read against them: three
 * lines at most until shown in full.
 */
function RunNotes({ text }: { text: string }) {
  const id = useId();
  const ref = useRef<HTMLParagraphElement>(null);
  const [open, setOpen] = useState(false);
  const [long, setLong] = useState(false);
  useLayoutEffect(() => {
    const element = ref.current;
    if (!element || open) return;
    const measure = () => setLong(element.scrollHeight > element.clientHeight + 1);
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    return () => observer.disconnect();
  }, [text, open]);
  return (
    <div className={r.notes}>
      <p ref={ref} id={id} className={open ? r.notesText : `${r.notesText} ${r.notesClamped}`}>
        <span className={r.notesLabel}>Notes</span> {text}
      </p>
      {(long || open) && (
        <button type="button" className={r.notesToggle} aria-expanded={open} aria-controls={id} onClick={() => setOpen(!open)}>
          {open ? "Show less" : "Show all notes"}
        </button>
      )}
    </div>
  );
}

/** Run the spec again, exactly as it ran: a new run, which says when it finishes whether every
 * per-prompt value matches. */
function RerunButton({ runId, busy }: { runId: string; busy: boolean }) {
  return (
    <Button
      disabled={busy}
      onClick={() => void useStore.getState().rerunRun(runId)}
      tip={
        busy
          ? "A run is in progress. This can start when it finishes."
          : "Run this spec again, exactly as it ran, and say whether every per-prompt value matches"
      }
    >
      Rerun
    </Button>
  );
}

/** What else can be done with a run, in one place: run it again, sweep it, read its spec, and export
 * its tables, figure, methods text and bundles. */
function RunMenu({ runId, detail, busy, finished = false }: {
  runId: string;
  detail: NonNullable<ReturnType<typeof useActiveRun>["detail"]>;
  /** A run is in progress: this one can't start again until it ends. */
  busy: boolean;
  /** The run finished, so it can be swept. One that stopped early can only be run again. */
  finished?: boolean;
}) {
  const kind = detail.summary?.layout.kind;
  const hasMap = !!kind && kind !== "sites" && kind !== "site_sets" && kind !== "edges";
  const everyEdge = !!detail.summary?.edges || !!detail.summary?.acdc;
  const metric = useStore((st) => st.mapMetric);
  const scaleMode = useStore((st) => st.scaleMode);
  const guard = useStore((st) => st.guard);
  const frozen = detail.summary?.edges?.curve?.frozen_indices;
  // The methods whose layers can be split over workers.
  const splits = finished && ["activation_patching", "ablation"].includes(detail.spec.experiment.kind);
  const [replaying, setReplaying] = useState(false);
  const saveGraph = (selection?: number[]) => {
    const summary = detail.summary;
    if (!summary) return;
    const model = summary.model;
    const group = model?.n_key_value_heads ? model.n_heads / model.n_key_value_heads : 1;
    const sites = selection ? summary.sites.filter(site => selection.includes(site.index)) : summary.sites;
    const graph = componentGraph(detail.spec, sites, runId, group);
    if (!graph.links.length || (selection && graph.links.length !== selection.length)) {
      void guard(async () => { throw Error("Some edge estimates are missing. Export the complete run as a replication project."); });
      return;
    }
    downloadBlob(new Blob([JSON.stringify(graph)], { type: "application/json" }), runId + (selection ? "-frozen.json" : "-graph.json"));
  };
  return (
    <>
    {splits && <ReplayDialog open={replaying} onOpenChange={setReplaying} runId={runId} model={detail.spec.model} busy={busy} />}
    <DropdownMenu.Root>
      <DropdownMenu.Trigger asChild>
        <Button iconAfter="chevronDown">More</Button>
      </DropdownMenu.Trigger>
      <DropdownMenu.Portal>
        <DropdownMenu.Content className={menuClasses.menu} sideOffset={6} align="start" collisionPadding={8}>
          <DropdownMenu.Item className={menuClasses.item} disabled={busy} onSelect={() => void useStore.getState().rerunRun(runId)}>
            <Icon name="refresh" size={14} /> Rerun {busy && <span className={menuClasses.shortcut}>a run is in progress</span>}
          </DropdownMenu.Item>
          {finished && <DropdownMenu.Item className={menuClasses.item} onSelect={() => useStore.setState({ sweepDialogRun: runId })}>
            <Icon name="layers" size={14} /> Sweep…
          </DropdownMenu.Item>}
          {splits && <DropdownMenu.Item className={menuClasses.item} onSelect={() => setReplaying(true)}>
            <Icon name="split" size={14} /> Distributed replay…
          </DropdownMenu.Item>}
          <DropdownMenu.Item className={menuClasses.item} onSelect={() => { useStore.setState({ specSource: "run" }); useStore.getState().setView("spec"); }}>
            <Icon name="file" size={14} /> Show the spec
          </DropdownMenu.Item>
          <DropdownMenu.Separator className={menuClasses.separator} />
          <DropdownMenu.Item className={menuClasses.item} onSelect={() => void guard(async () => downloadBlob(await api.runReport(runId), `${runId}.html`))}>
            <Icon name="download" size={14} /> Download the report (HTML)
          </DropdownMenu.Item>
          <DropdownMenu.Separator className={menuClasses.separator} />
          <DropdownMenu.Item className={menuClasses.item} onSelect={() => void guard(async () => downloadBlob(await api.exportSites(runId), `${runId}-sites.csv`))}>
            <Icon name="download" size={14} /> {everyEdge ? "Export every edge (CSV)" : "Export per-site CSV"}
          </DropdownMenu.Item>
          <DropdownMenu.Item className={menuClasses.item} onSelect={() => void guard(async () => downloadBlob(await api.exportRun(runId), `${runId}.csv`))}>
            <Icon name="download" size={14} /> Export per-prompt CSV
          </DropdownMenu.Item>
          <DropdownMenu.Item className={menuClasses.item} onSelect={() => void guard(async () => downloadBlob(await api.exportRun(runId, true), `${runId}-with-prompts.csv`))}>
            <Icon name="download" size={14} /> Export per-prompt CSV with prompt text
          </DropdownMenu.Item>
          {!detail.summary?.partial && <>
            <DropdownMenu.Item className={menuClasses.item} onSelect={() => void guard(async () => downloadBlob(await api.runBundle(runId, false), "measurements.zip"))}>
              <Icon name="download" size={14} /> Numeric evidence only (ZIP)
            </DropdownMenu.Item>
            <DropdownMenu.Item className={menuClasses.item} onSelect={() => void guard(async () => downloadBlob(await api.runBundle(runId, true), "replication.zip"))}>
              <Icon name="download" size={14} /> Replication project with prompts and notes (ZIP)
            </DropdownMenu.Item>
          </>}
          {everyEdge && <DropdownMenu.Item className={menuClasses.item} onSelect={() => saveGraph()}>
            <Icon name="download" size={14} /> Export listed graph (JSON)
          </DropdownMenu.Item>}
          {frozen && <DropdownMenu.Item className={menuClasses.item} onSelect={() => saveGraph(frozen)}>
            <Icon name="download" size={14} /> Export frozen edges (JSON)
          </DropdownMenu.Item>}
          {hasMap && (
            <>
              {kind !== "neurons" && (
                <DropdownMenu.Item className={menuClasses.item} onSelect={() => void guard(() => exportFigure(detail, metric, scaleMode === "unit"))}>
                  <Icon name="download" size={14} /> Export figure PNG
                </DropdownMenu.Item>
              )}
              <DropdownMenu.Item
                className={menuClasses.item}
                onSelect={() => void guard(async () => downloadBlob(await api.runFigure(runId, metric, scaleMode === "unit"), `${runId}.svg`))}
              >
                <Icon name="download" size={14} /> Export figure SVG
              </DropdownMenu.Item>
            </>
          )}
          <DropdownMenu.Separator className={menuClasses.separator} />
          <DropdownMenu.Item
            className={menuClasses.item}
            onSelect={() =>
              void guard(async () => {
                const { text } = await api.methods(runId);
                if (!(await copyText(text))) throw new Error("Couldn't access the clipboard. Use Download methods instead.");
                useStore.getState().notify("Methods copied.");
              })
            }
          >
            <Icon name="copy" size={14} /> Copy methods
          </DropdownMenu.Item>
          <DropdownMenu.Item
            className={menuClasses.item}
            onSelect={() =>
              void guard(async () => {
                const { text } = await api.methods(runId);
                downloadBlob(new Blob([text], { type: "text/plain;charset=utf-8" }), `${runId}-methods.txt`);
              })
            }
          >
            <Icon name="download" size={14} /> Download methods
          </DropdownMenu.Item>
        </DropdownMenu.Content>
      </DropdownMenu.Portal>
    </DropdownMenu.Root>
    </>
  );
}

function RunningBanner() {
  const run = useActiveRun();
  const p = run.live?.progress;
  const model = useStore((st) => st.model);
  const kind = run.detail?.spec?.experiment.kind;
  const edges = kind === "edge_attribution";
  return (
    <div className={r.running}>
      <div className={r.runningText}>
        {p && edges
          ? `Estimating every edge, then the curve · ${count(p.done)} of ${count(p.total)} steps · ${pct(p.done / p.total)}`
          : p && kind === "acdc"
          ? `Testing the edges one at a time, from the logits back · layer ${p.layer} · ${count(p.done)} of ${count(p.total)} passes · ${pct(p.done / p.total)}`
          : p
          ? `Layer ${p.layer} · ${count(p.done)} of ${count(p.total)} rows · ${pct(p.done / p.total)}`
          : model.state === "loading"
            ? `Loading ${modelName(model.id)}…`
            : "Preparing prompts…"}
      </div>
      <Progress value={p ? p.done / p.total : null} label="Progress of this run" />
    </div>
  );
}

/** A failed run's traceback, behind a disclosure, with a way to copy it into a bug report. It
 * was saved without the paths and names of the machine the run ran on. */
function FailureDetails({ traceback }: { traceback: string }) {
  const [open, setOpen] = useState(false);
  const notify = useStore((st) => st.notify);
  const copy = async () => {
    if (await copyText(traceback)) notify("Traceback copied.");
    else notify("Couldn't reach the clipboard. Select the traceback and copy it instead.", "error");
  };
  return (
    <details className={r.failure} onToggle={(e) => setOpen(e.currentTarget.open)}>
      <summary>{open ? "Hide details" : "Show details"}</summary>
      <div className={r.failureBody}>
        <pre className={r.traceback} tabIndex={0} aria-label="Traceback">
          {traceback}
        </pre>
        <Button size="small" icon="copy" aria-label="Copy the traceback" onClick={() => void copy()}>
          Copy
        </Button>
      </div>
    </details>
  );
}

function CellTooltip({
  site,
  results,
  metric,
  words,
  attribution,
  readers,
}: {
  site: { index: number; label: string } | null;
  results: Record<number, SiteResult>;
  metric: "effect" | "delta";
  words: ReturnType<typeof measureWords>;
  attribution: boolean;
  /** A key/value head's column: the query heads that read it. */
  readers?: number[];
}) {
  if (!site) return null;
  const res = results[site.index];
  return (
    <>
      <div style={{ fontWeight: 650 }}>{site.label}</div>
      {readers && readers.length > 1 && <div style={{ opacity: 0.72 }}>Read by {queryHeadsText(readers)}</div>}
      {res ? (
        <>
          <div>
            {metric === "effect" ? words.effect : words.delta} <strong>{signed(siteValue(res, metric), 3)}</strong>
          </div>
          <div style={{ opacity: 0.72 }}>
            CI {metric === "effect" ? ci(res.effect.lo, res.effect.hi) : ci(res.delta.lo, res.delta.hi)}
            {!attribution && <> · flipped {res.sign_flips} of {res.n}</>}
            {res.q !== null && res.q !== undefined && <> · q {qText(res.q)}</>}
          </div>
        </>
      ) : (
        <div style={{ opacity: 0.72 }}>Waiting for this layer</div>
      )}
    </>
  );
}


function SweepSummary({ results, total, label, unit = "heads" }: { results: SiteResult[]; total: number; label: string; unit?: string }) {
  const select = useStore((st) => st.select);
  const done = useMemo(() => results.filter((x) => x.effect.mean !== null), [results]);
  const pos = done.filter((x) => (x.effect.lo ?? 0) > 0);
  const neg = done.filter((x) => (x.effect.hi ?? 0) < 0);
  const byIndex = useMemo(() => new Map(done.map((x) => [x.index, x])), [done]);
  // The same array while nothing new arrives: the beeswarm is laid out again only for new values.
  const values = useMemo(() => done.map((x) => ({ index: x.index, value: x.effect.mean })), [done]);
  return (
    <div className={r.summary}>
      <div className={r.summaryHead}>Across all {count(total)} {unit}</div>
      <dl className={r.summaryStats}>
        <dt>CI above zero</dt>
        <dd>{count(pos.length)}</dd>
        <dt>CI below zero</dt>
        <dd>{count(neg.length)}</dd>
        <dt>CI includes zero</dt>
        <dd>{count(done.length - pos.length - neg.length)}</dd>
        {done.length < total && (
          <>
            <dt>Still running</dt>
            <dd>{count(total - done.length)}</dd>
          </>
        )}
      </dl>
      <Distribution
        values={values}
        mean={null}
        lo={null}
        hi={null}
        label={label}
        pointName="Site"
        showKey={false}
        onPick={(i) => {
          const site = byIndex.get(i);
          if (site) select(selectionOfSite(site));
        }}
      />
      <p className={r.summaryNote}>Select a dot or a heatmap cell to inspect its per-prompt evidence.</p>
    </div>
  );
}


/** Test only the sites selected before opening the second sample. */
function FreshPrompts({ id, spec, summary, busy, selected }: { selected?: number; id: string; spec: Spec; summary: Summary; busy: boolean }) {
  const [open, setOpen] = useState(false);
  const [path, choose] = useState("");
  const [templates, requireTemplates] = useState(false);
  const [seen, setSeen] = useState("unknown");
  /** What was generated here, said under the dataset it chose. */
  const [made, setMade] = useState("");
  const datasets = useStore(st => st.project?.datasets);
  const graph = spec.scope.kind === "graph";
  const [joint, setJoint] = useState(graph);
  const [manual, setManual] = useState<number[] | null>(null);
  const [draws, setDraws] = useState(4);
  const [seed, setSeed] = useState(0);
  const [reuse, setReuse] = useState(false);
  const [patch, setPatch] = useState<"chosen" | "rest">(summary.acdc ? "rest" : "chosen");
  const [search, setSearch] = useState("");
  const title = graph ? "Test frozen circuit" : "Test on fresh prompts";
  const noun = graph ? "edges" : "heads";
  const kept = useMemo(() => summary.acdc ? new Set(summary.acdc.kept) : null, [summary]);
  const ranked = useMemo(() => summary.sites.filter(s => s.effect.mean != null && (!kept || kept.has(s.index)))
    .sort((a,b) => Math.abs(b.effect.mean!) - Math.abs(a.effect.mean!) || a.index - b.index), [summary]);
  const max = Math.min(ranked.length, 200);
  const [top, setTop] = useState(Math.min(5, max));
  const choices = (datasets ?? []).filter(d => !d.error && d.sha256 !== spec.dataset.sha256);
  const indices = manual ?? ranked.slice(0, top).map(x => x.index);
  const valid = manual ? manual.length > 0 && manual.length <= 200 : Number.isInteger(top) && top > 0 && top <= max;
  const validControls = Number.isInteger(draws) && draws >= 1 && draws <= 16 && Number.isInteger(seed) && seed >= 0 && seed < 2**32;
  const same = joint && reuse;
  return <>
    <Button onClick={() => setOpen(true)} disabled={!max || busy}>{title}</Button>
    <Dialog
      open={open}
      onOpenChange={setOpen}
      title={title}
      footer={<>
        <Button onClick={() => setOpen(false)}>Cancel</Button>
        <Button variant="primary" disabled={busy || !valid || (joint && !validControls) || (!same && !choices.some(d => d.path === path))} onClick={() => {
          setOpen(false);
          void useStore.getState().startVerification(id, indices.length, same ? undefined : path, !same && templates,
            same || seen === "unknown" ? null : seen === "yes", joint ? { circuit: true, patch, draws, seed, indices } : undefined);
        }}>{joint ? "Run circuit check" : "Patch frozen heads"}</Button>
      </>}
    >
      <p>Freeze {noun} by absolute effect in this run{kept ? ", among those ACDC kept" : ""}. Exact patching keeps the original direction, metric and gate.</p>
      {!graph && <Checkbox checked={joint} onChange={v => { setJoint(v); setManual(null); }}>Test together, individually and against layer-matched random heads</Checkbox>}
      <Field label={`Number of ${noun}`}>
        <Input type="number" min={1} max={max} value={top} disabled={!!manual} onChange={ev => setTop(Number(ev.target.value))} />
      </Field>
      {joint && <div>
        <Checkbox checked={manual !== null} onChange={v => setManual(v ? (selected != null && ranked.some(x => x.index === selected) ? [selected] : indices) : null)}>Choose specific {noun}</Checkbox>
        {manual && <>
          <Field label={`Filter listed ${noun}`}><Input value={search} onChange={ev => setSearch(ev.target.value)} /></Field>
          <div className={r.candidates}>
          {ranked.filter(x => x.label.toLowerCase().includes(search.trim().toLowerCase())).map(x =>
            <Checkbox key={x.index} checked={manual.includes(x.index)} onChange={v => setManual(v ? [...manual, x.index] : manual.filter(i => i !== x.index))}>
              {x.label} · {signed(x.effect.mean, 3)}
            </Checkbox>)}
          </div>
        </>}
      </div>}
      <p className={s.small}>{valid ? indices.map(i => ranked.find(x => x.index === i)?.label).join(" · ") : `Choose 1 to ${max} ${noun}.`}</p>
      {joint && <>
        {graph && <Field label="Edges carrying source values">
          <Select value={patch} onChange={ev => setPatch(ev.target.value as "chosen" | "rest")}>
            <option value="chosen">Only the frozen edges</option>
            <option value="rest">Every edge except the frozen edges</option>
          </Select>
        </Field>}
        <div className={s.grid2}>
          <Field label="Random control sets"><Input type="number" min={1} max={16} value={draws} onChange={ev => setDraws(Number(ev.target.value))}/></Field>
          <Field label="Control seed"><Input type="number" min={0} max={4294967295} value={seed} onChange={ev => setSeed(Number(ev.target.value))}/></Field>
        </div>
        {graph && <p className={s.small}>The joint patch is compared with equally sized random edge sets. New gradient estimates are descriptive and cannot change the frozen set.</p>}
        <Checkbox checked={reuse} onChange={setReuse}>Reuse discovery prompts for an exploratory check</Checkbox>
      </>}
      {!same && <>
      {choices.length > 0
        ? <Field label="Confirmation dataset">
          <Select value={path} onChange={ev => { choose(ev.target.value); setSeen("unknown"); setMade(""); }}>
            <option value="">Choose another dataset</option>
            {choices.map(d => <option key={d.path} value={d.path}>{d.name}</option>)}
          </Select>
        </Field>
        : <SecondDataset spec={spec} n={summary.n_prompts} onLeave={() => setOpen(false)} onMade={(made, note) => { choose(made); setSeen("unknown"); setMade(note); }} />}
      {made && <p className={s.small} role="status">{made}</p>}
      <p className={s.small}>Reused clean or corrupt text is rejected. Template IDs come from the dataset and can miss equivalent wording.</p>
      <Checkbox checked={templates} onChange={requireTemplates}>Require disjoint template IDs (meta.template on every pair)</Checkbox>
      <Field label="Have you seen results on the confirmation prompts?">
        <Select value={seen} onChange={ev => setSeen(ev.target.value)}>
          <option value="unknown">Unknown</option>
          <option value="no">No</option>
          <option value="yes">Yes · exploratory follow-up</option>
        </Select>
      </Field>
      </>}
    </Dialog>
  </>;
}

/** The way to a second dataset, for a project that has only the one the run used: fresh prompts from
 * the task that generated the first, or Prompts, to import some. */
function SecondDataset({ spec, n, onMade, onLeave }: {
  spec: Spec;
  n: number;
  onMade: (path: string, note: string) => void;
  /** Close the dialog, to go to another view. */
  onLeave: () => void;
}) {
  const [found, setFound] = useState<ReturnType<typeof generatorOf> | undefined>(undefined);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const info = useStore(st => st.model.state === "ready" ? st.model.info : null);
  const datasets = useStore(st => st.project?.datasets);
  const file = spec.dataset.path;
  useEffect(() => {
    let cancelled = false;
    Promise.all([api.tasks(), api.dataset(file, spec.tokenization.prepend_bos)]).then(
      ([tasks, detail]) => { if (!cancelled) setFound(generatorOf(detail.records, tasks)); },
      () => { if (!cancelled) setFound(null); },
    );
    return () => { cancelled = true; };
  }, [file, spec.tokenization.prepend_bos]);
  if (found === undefined) return <p className={s.small}>Reading the first dataset…</p>;
  if (!found) return <div className={r.second}>
    <p>This project has no second dataset. Import or write one in Prompts, then come back to this run.</p>
    <Button onClick={() => { onLeave(); useStore.getState().setView("prompts"); }}>Go to Prompts</Button>
  </div>;
  const size = Math.max(32, n);
  const fits = !!info && sameModel({ ...spec.model, device: info.device, dtype: info.dtype }, info);
  const generate = async () => {
    setBusy(true); setError(null);
    try {
      const out = await api.generateTask({ task: found.task.id, name: freshName(found.task, (datasets ?? []).map(d => d.name)), n: size, seed: 1, options: found.options, avoid: file });
      await useStore.getState().refreshProject();
      onMade(out.path, `Made ${plural(out.n, "prompt")} with seed ${out.seed} and saved them as ${out.name}.${out.left_out ? ` ${plural(out.left_out, "pair")} that repeated a text ${out.left_out === 1 ? "was" : "were"} left out.` : ""}`);
    } catch (e) { setError((e as Error).message); setBusy(false); }
  };
  return <div className={r.second}>
    <p>This project has no second dataset. The first came from the {found.task.name} task, which can make new prompts with another seed.</p>
    {fits
      ? <Button disabled={busy} onClick={() => void generate()}>{busy ? "Generating…" : `Generate ${size} fresh prompts`}</Button>
      : <>
        <p className={s.small}>Load {modelName(spec.model.id)} first, so that words it splits into several tokens are left out.</p>
        <Button onClick={() => { onLeave(); useStore.setState({ modelDialogOpen: true }); }}>Load {modelName(spec.model.id)}</Button>
      </>}
    {error && <Callout tone="error">{error}</Callout>}
  </div>;
}
