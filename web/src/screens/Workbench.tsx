import { lazy, Suspense, useEffect, useRef, useState } from "react";

import { CancelRunDialog } from "../components/CancelRunDialog";
import { ErrorBoundary } from "../components/ErrorBoundary";
import { DatasetChip, ModelChip } from "../components/Header";
import { History } from "../components/History";
import { Inspector } from "../components/Inspector";
import { ModelDialog } from "../components/ModelDialog";
import { RobustnessDialog } from "../components/RobustnessDialog";
import { Splitter } from "../components/Splitter";
import { StatusLine } from "../components/StatusLine";
import { SweepDialog } from "../components/SweepDialog";
import { TrainDialog } from "../components/TrainDialog";
import { TokenStrip } from "../components/TokenStrip";
import { TopBar } from "../components/TopBar";
import { ViewTabs } from "../components/ViewTabs";
import { Button, Dialog, escapeStaysInFields, Icon, Tip } from "../components/ui";
import { useAnalysisContext } from "../lib/hooks";
import { useStore, workspaceFor, WORKSPACE_VIEWS, type View, type Workspace } from "../store/app";
import { useHelp } from "../store/help";
import { AttentionView } from "../views/AttentionView";
import { BaselineView } from "../views/BaselineView";
import { CompareView } from "../views/CompareView";
import { CorpusView } from "../views/CorpusView";
import { ExperimentView } from "../views/ExperimentView";
import { ExploreView } from "../views/ExploreView";
import { HeadComparisonView } from "../views/HeadComparisonView";
import { PredictionsView } from "../views/PredictionsView";
import { PromptsView } from "../views/PromptsView";
import { RepresentationsView } from "../views/RepresentationsView";
import { ResearchView, NoteEditorDialog } from "../views/ResearchView";
import { ResultsView } from "../views/ResultsView";
import { SpecView } from "../views/SpecView";
import { SweepView } from "../views/SweepView";
import { TextView } from "../views/TextView";
import s from "./Workbench.module.css";

const FeaturesView = lazy(async () => ({ default: (await import("../views/FeaturesView")).FeaturesView }));

const GraphsView = lazy(async () => ({ default: (await import("../views/GraphsView")).GraphsView }));

export function Workbench() {
  const view = useStore(st => st.view);
  const setView = useStore(st => st.setView);
  const workspace = workspaceFor(view);
  const pins = useStore(st => st.headPins.length);
  const staged = useStore(st => st.stagedSites.length);
  const singleKeys = useStore(st => st.singleKeys);
  const runs = useStore(st => st.runs.length);
  const inspectorFocus = useStore(st => st.inspectorFocus);
  const project = useStore(st => st.project?.session_id);
  const activeRunId = useStore(st => st.activeRunId);
  const exploreMode = useStore(st => st.exploreMode);
  const viewPane = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(window.innerWidth);
  const [inspector, setInspector] = useState(true);
  const [drawer, setDrawer] = useState<"history" | "inspector" | null>(null);
  const [inspectorWidth, setInspectorWidth] = useState(() => {
    try { return Math.max(280, Math.min(480, Number(localStorage.getItem("logogram.inspectorWidth")) || 320)); }
    catch { return 320; }
  });
  const startWidth = useRef(inspectorWidth);
  const lastView = useRef<Record<Workspace, View>>({ explore: "explore", experiment: "experiment", evidence: "results" });
  const narrow = width < 1120;
  const supportsInspector = ["explore", "attention", "results"].includes(view);
  const showInspector = !narrow && inspector && supportsInspector;
  useEffect(() => { const resize = () => setWidth(window.innerWidth); window.addEventListener("resize", resize); return () => window.removeEventListener("resize", resize); }, []);
  // Another project or view closes the drawer; the place restored as a project opens doesn't close
  // one opened meanwhile (a place chosen then wins over the restored one, too).
  const drawerProject = useRef(project);
  useEffect(() => {
    lastView.current[workspace] = view;
    const switched = drawerProject.current !== project;
    drawerProject.current = project;
    if (switched || !useStore.getState().entering) setDrawer(null);
  }, [workspace, view, project]);
  useEffect(() => { viewPane.current?.scrollTo({ top: 0, left: 0 }); }, [view, exploreMode, activeRunId]);
  useEffect(() => {
    if (!inspectorFocus) return;
    if (narrow || !supportsInspector) setDrawer("inspector");
    else setInspector(true);
  }, [inspectorFocus, narrow, supportsInspector]);

  const goWorkspace = (w: Workspace) =>
    w === "experiment" && staged > 0 ? useStore.getState().configureStaged() : setView(lastView.current[w]);

  return <div className={s.workbench} style={{ ["--ws" as string]: `var(--${workspace})` }}>
    {/* Past the top bar and the tabs, straight to the view. It moves focus without touching the
        URL, whose fragment holds the route. */}
    <a href="#main" className={s.skip} onClick={(e) => { e.preventDefault(); document.getElementById("main")?.focus(); }}>Skip to the view</a>
    <TopBar workspace={workspace} onWorkspace={goWorkspace} onHistory={() => setDrawer("history")} runs={runs} staged={staged} />
    <div className={s.subbar}>
      <ViewTabs
        label={`${workspace} views`}
        views={WORKSPACE_VIEWS.find((w) => w.id === workspace)?.views ?? []}
        view={view}
        onView={setView}
        shortcuts={singleKeys}
        badge={(id) => (id === "heads" && pins > 0 ? <span className={s.count}>{pins}/2</span> : null)}
      />
      <div className={s.context}>
        <NextStep />
        <ModelChip />
        <DatasetChip />
        <Button size="small" variant="ghost" data-tour="inspector-button" aria-expanded={showInspector || drawer === "inspector"} onClick={() => narrow || !supportsInspector ? setDrawer("inspector") : setInspector(!inspector)}>{showInspector ? "Hide inspector" : "Inspector"}</Button>
      </div>
    </div>
    <div className={s.body}>
      <main className={s.center} id="main" tabIndex={-1}>
        <div className={s.view} ref={viewPane} data-view-pane><ErrorBoundary key={view} name="This view"><ActiveView view={view} /></ErrorBoundary></div>
        {!["notes", "graphs", "compare", "sweep", "spec", "features", "text", "corpus", "representations"].includes(view) && <ErrorBoundary name="The token strip" resetKey={view}><TokenStrip /></ErrorBoundary>}
      </main>
      {showInspector && <aside className={s.inspectorPane} aria-label="Inspector" data-tour="inspector"><Splitter orientation="vertical" label="Resize the inspector" value={inspectorWidth} min={280} max={480} onReset={() => setInspectorWidth(320)} onResize={(delta, phase) => {
        if (phase === "start") { startWidth.current = inspectorWidth; return; }
        const next = Math.max(280, Math.min(480, startWidth.current - delta)); setInspectorWidth(next);
        if (phase === "end") { try { localStorage.setItem("logogram.inspectorWidth", String(next)); } catch { /* use session size */ } }
      }} /><div className={s.inspector} style={{ width: inspectorWidth }}><SafeInspector /></div></aside>}
    </div>
    <StatusLine />
    <CancelRunDialog />
    <ModelDialog />
    <RobustnessDialog />
    <SweepDialog />
    <TrainDialog />
    <NoteEditorDialog />
    <Dialog open={drawer !== null} onOpenChange={open => { if (!open) setDrawer(null); }} title={drawer === "history" ? "Experiment history" : "Inspector"} wide onEscapeKeyDown={escapeStaysInFields}><div className={s.drawer}>{drawer === "history" ? <ErrorBoundary name="The history"><History onOpen={() => setDrawer(null)} /></ErrorBoundary> : <SafeInspector />}</div></Dialog>
  </div>;
}

const STEPS = ["Load a model", "Prepare prompts", "Check the baseline", "Run the experiment"];

/** The view each step is done in. The first is done in the model dialog. */
const STEP_VIEWS: (View | null)[] = [null, "prompts", "baseline", "experiment"];

/** Until the first run finishes: the next of four steps, one click away. Nothing is next while a
 * run is going or on the view the step is done in, and the walkthrough, while it is shown, counts
 * its own steps instead. */
function NextStep() {
  const view = useStore((st) => st.view);
  const touring = useHelp((st) => st.tourStep !== null);
  const model = useStore((st) => st.model);
  const dataset = useStore((st) => st.dataset);
  const completed = useStore((st) => st.runs.some((r) => r.status === "finished"));
  const context = useAnalysisContext();
  const baseline = useStore((st) => st.baselines[context.baselineKey]);
  const running = useStore((st) => st.job?.kind === "run" && st.job.status === "running");
  if (completed || touring || running) return null;
  const step = model.state !== "ready" ? 0 : !dataset ? 1 : !baseline ? 2 : 3;
  const target = STEP_VIEWS[step];
  if (target === view) return null;
  const go = () => (target ? useStore.getState().setView(target) : useStore.setState({ modelDialogOpen: true }));
  return <Tip text="Your first experiment, in four steps" side="bottom"><button type="button" className={s.next} onClick={go} aria-label={`Step ${step + 1} of 4 ${STEPS[step]}`}>
    <span className={s.nextDots} aria-hidden="true">{STEPS.map((label, i) => <span key={label} data-state={i < step ? "done" : i === step ? "now" : "todo"} />)}</span>
    <span className={s.nextText}><span className={s.nextCount}>Step {step + 1} of 4</span>{" "}{STEPS[step]}</span>
    <Icon name="arrowRight" size={14} />
  </button></Tip>;
}

/** The inspector, contained: an error in it leaves the rest of the workbench working. Choosing
 * another component or run tries again. */
function SafeInspector() {
  const view = useStore((st) => st.view);
  const activeRunId = useStore((st) => st.activeRunId);
  const selection = useStore((st) => st.selection);
  return (
    <ErrorBoundary name="The inspector" resetKey={`${view}|${activeRunId}|${JSON.stringify(selection)}`}>
      <Inspector />
    </ErrorBoundary>
  );
}

function ActiveView({ view }: { view: View }) {
  switch (view) {
    case "explore": return <ExploreView />;
    case "heads": return <HeadComparisonView />;
    case "predictions": return <PredictionsView />;
    case "features": return <Suspense fallback={<p role="status">Opening features…</p>}><FeaturesView /></Suspense>;
    case "notes": return <ResearchView />;
    case "graphs": return <Suspense fallback={<p role="status">Opening graphs…</p>}><GraphsView /></Suspense>;
    case "prompts": return <PromptsView />;
    case "baseline": return <BaselineView />;
    case "experiment": return <ExperimentView />;
    case "results": return <ResultsView />;
    case "attention": return <AttentionView />;
    case "compare": return <CompareView />;
    case "sweep": return <SweepView />;
    case "spec": return <SpecView />;
    case "text": return <TextView />;
    case "corpus": return <CorpusView />;
    case "representations": return <RepresentationsView />;
  }
}
