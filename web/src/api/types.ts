// Types mirroring the Python API payloads (src/logogram/server/app.py and friends).

export type ThemeSetting = "light" | "dark" | "system";

export interface ModelInfo {
  id: string;
  revision: string | null;
  architecture: string;
  n_layers: number;
  n_heads: number;
  d_model: number;
  d_head: number;
  d_mlp: number | null;
  d_vocab: number;
  n_ctx: number;
  n_params: number | null;
  dtype: Dtype;
  device: "cpu" | "cuda" | "mps" | `cuda:${number}`;
  device_name: string;
  process_weights: boolean;
  /** Where the weights came from (Hugging Face when absent), and a local model's files' hash. */
  source?: "hub" | "local";
  sha256?: string | null;
  site_kinds: string[];
  backend: string;
  backend_version: string;
  extra?: {
    /** How each layer adds attention and MLP into the residual stream, as measured on loading. */
    block_structure?: string;
    normalization?: string;
    activation?: string;
    prediction_method?: string | null;
    model_type?: string;
    n_key_value_heads?: number;
    /** Why a site the model doesn't offer is missing (q, k, v or neuron), as measured on loading. */
    site_notes?: Partial<Record<HeadInputKind | "neuron", string>>;
    /** Whether the tokenizer has a beginning-of-sequence token to prepend. */
    bos?: boolean;
    checks?: ModelChecks;
    /** Whether it is made for chat (prompts run as plain text, without its chat template). */
    chat?: ChatFormat;
    /** The SHA-256 of the chat template its tokenizer uses by default: prompts can be wrapped in
     * it (a spec's tokenization.chat_template). Null when it has none. */
    chat_template_sha256?: string | null;
    /** A soft cap on its logits, or null. */
    logit_soft_cap?: number | null;
  };
}

/** What Logogram measured about a model when it loaded (backends/transformer_lens.check_model). */
export interface ModelChecks {
  tolerance: number;
  function: number;
  structure: string;
  residual: number | null;
  lens: number | null;
  heads?: number | null;
  /** Every query, key and value together reproduce the attention output; each one alone changes
   * only the heads that read it; heads' outputs are their patterns times their values. */
  qkv?: number | null;
  q_alone?: number | null;
  k_alone?: number | null;
  v_alone?: number | null;
  values?: number | null;
  /** Every neuron together reproduces the MLP output; the MLP output is what they write. */
  neurons?: number | null;
  neuron_writes?: number | null;
}

export interface ModelPreset {
  id: string;
  label: string;
  detail: string;
  tested: boolean;
  gated: boolean;
}

export interface ModelStatus {
  state: "none" | "loading" | "ready" | "error";
  id?: string;
  /** checking: a local model's files are checked against their hash before it loads. */
  stage?: "resolving" | "downloading" | "checking" | "loading" | "processing" | "ready";
  done?: number;
  total?: number;
  file?: string;
  error?: string;
  revision?: string;
  info?: ModelInfo;
  memory?: number | null;
  ref?: ModelRef;
}

export interface Job {
  project_session?: string | null;
  id: string;
  kind: "load_model" | "load_sae" | "run" | "add_model" | "import_corpus" | "train_sae" | "train_lens" | "cross_layer";
  title: string;
  status: "running" | "finished" | "failed" | "cancelled";
  run_id: string | null;
  progress: Record<string, unknown>;
  error: string | null;
  started: number;
  /** Increases with every change of status: a lower version is an older snapshot. */
  version: number;
  cancelling?: boolean;
}

/** A run waiting for the job in progress to end, in the open project's queue. */
export interface QueuedRun {
  id: string;
  /** The spec's name. */
  title: string;
  spec: Spec;
  draft_id: string | null;
  derived_from: DerivedFrom | null;
  project_session: string;
  /** Seconds since the epoch, like a job's start. */
  queued_at: number;
}

/** How the open project's queue stands: "waiting" (its next run starts when the job in progress
 * ends), "running" (one of its runs is in progress, here or in another process, and the next
 * follows), "paused" (nothing starts until it is started: a queue that comes back with its project
 * is paused) or "idle" (empty). */
export type QueueState = "idle" | "waiting" | "running" | "paused";

/** The open project's queue, kept in the project, and how it stands (GET /api/queue/state and
 * the "queue" event). */
export interface QueueStatus {
  project_session: string | null;
  runs: QueuedRun[];
  state: QueueState;
  /** Who runs it, when another process does: "`logogram queue run` (process 1234)". */
  runner?: string | null;
  /** Why the project's saved queue can't be read, and how to fix it. */
  error?: string | null;
}

/** A run sent to the queue: started at once when nothing was running (run_id and job), or
 * waiting its turn (queued). */
export interface QueueAdded {
  run_id: string | null;
  job: Job | null;
  queued: QueuedRun | null;
  queue: QueuedRun[];
}

export interface DatasetListing {
  name: string;
  path: string;
  modified: string | null;
  n?: number;
  has_positions?: boolean;
  sha256?: string;
  error?: string;
}

/** A direction saved in the project (logogram.directions): vectors in the model's activation
 * space, orthonormal rows, found by a probe, a learned subspace, a principal component or a mean
 * difference. One that can't be read has only its name and why. */
export interface DirectionListing {
  name: string;
  error: string | null;
  model?: { id: string; source: "hub" | "local"; revision: string | null; sha256: string | null };
  site?: { kind: string; layer: number } | null;
  width?: number;
  dimensions?: number;
  made_by?: { method: "probe" | "das" | "pca" | "mean_difference" | "import" | "sae_feature"; run: string | null; detail: string };
  created?: string;
  sha256?: string;
  norms?: number[];
  notes?: string;
  path?: string;
}

/** A corpus in the project (logogram.corpora): plain texts, each with an optional label. */
export interface CorpusListing {
  name: string;
  path: string;
  error: string | null;
  n?: number;
  sha256?: string;
  labels?: string[];
  source?: CorpusSource | null;
  created?: string | null;
}

/** Where a corpus's texts came from: a file (by its name only), a Hugging Face dataset's file at
 * an exact commit, a project dataset's prompts, or texts written from Python. */
export interface CorpusSource {
  kind: "file" | "hub" | "dataset" | "texts";
  detail: string;
  repo?: string | null;
  path?: string | null;
  revision?: string | null;
  /** The hash of the file the texts were read from. */
  sha256?: string | null;
}

/** One text on a page of a corpus: its start, when it is long (`length` says how long). */
export interface CorpusText {
  index: number;
  text: string;
  length: number;
  label: string | null;
  id: string | null;
  meta: Record<string, unknown> | null;
}

/** A page of a corpus's texts, those a search finds. */
export interface CorpusPage {
  name: string;
  path: string;
  sha256: string;
  n: number;
  labels: string[];
  source: CorpusSource | null;
  created: string | null;
  query: string;
  matches: number;
  page: number;
  pages: number;
  size: number;
  start: number;
  texts: CorpusText[];
}

/** How an uploaded file's texts are laid out. */
export type CorpusFormat = "lines" | "paragraphs" | "jsonl" | "json" | "csv" | "tsv";

/** A corpus just written, and how many rows were left out for having no text. */
export interface CorpusImported {
  name: string;
  path: string;
  sha256: string;
  n: number;
  labels: string[];
  skipped: number;
  source: CorpusSource | null;
}

/** A Hugging Face dataset's files at the exact commit its revision resolves to. */
export interface HubDatasetFiles {
  repo: string;
  revision: string;
  files: { path: string; size: number; readable: boolean }[];
}

/** Where activations are read: a residual stream site, or an attention or MLP output. */
export interface ReadSite {
  kind: StreamKind;
  layer: number;
}

/** The token of each prompt or text read: the last, an index (negative from the end), a labelled
 * position of a dataset's prompts, or the mean over the tokens after the BOS token. */
export type ReadPosition = { kind: "last" } | { kind: "index"; index: number } | { kind: "label"; label: string } | { kind: "mean" };

/** What is read: a dataset's prompts (marked by side, by a meta field as "meta:FIELD", or not),
 * or a corpus's texts (marked by their labels), each cut to `max_tokens`. */
export type RowsSource =
  | { kind: "dataset"; path: string; sha256?: string | null; sides: "clean" | "corrupt" | "both"; mark: string | null; limit: number | null }
  | { kind: "corpus"; name: string; sha256?: string | null; limit: number | null; max_tokens: number };

/** A unit whose activity over a corpus is read: a neuron, a feature of the loaded SAE, a saved
 * direction (at its own site, or at `site`) or a head (the length of what it writes). */
export type TopUnit =
  | { kind: "neuron"; layer: number; neuron: number }
  | { kind: "sae_feature"; feature: number }
  | { kind: "direction"; name: string; sha256: string | null; site?: ReadSite | null }
  | { kind: "head"; layer: number; head: number };

/** A token where a unit is active, with a window of its text: `tokens` from token `start`, and
 * the unit's value at each (null where it isn't counted: the BOS token). `open` is the text up to
 * the window's end, when Your text can read it. */
export interface TopExample {
  text: number;
  id: string | null;
  label: string | null;
  position: number;
  value: number;
  start: number;
  tokens: string[];
  values: (number | null)[];
  open: string | null;
}

/** Where a unit is most active in a corpus, with every choice that made it. */
export interface CorpusTop {
  corpus: { name: string; path: string; sha256: string; n: number };
  unit: Record<string, unknown>;
  description: string;
  signed: boolean;
  settings: { texts: number | null; max_tokens: number; prepend_bos: boolean; batch_size: number; top_k: number; context: number };
  texts_read: number;
  truncated: number;
  tokens: number;
  first_counted: number;
  active: number;
  active_share: number;
  mean: number;
  min: number;
  max: number;
  histogram: { edges: number[]; counts: number[] };
  top: TopExample[];
  bottom: TopExample[] | null;
  notes: string[];
}

export interface RepresentationPoint {
  row: number;
  index: number;
  side: "clean" | "corrupt" | null;
  mark: string | null;
  text: string;
  coords: number[];
}

/** The principal components of the activations at a site over prompts or texts. */
export interface Representations {
  source: Record<string, unknown> & { kind: "dataset" | "corpus"; sha256: string; n: number };
  position: ReadPosition;
  prepend_bos: boolean;
  batch_size: number;
  site: ReadSite;
  n: number;
  width: number;
  components: number;
  explained: number[];
  variances: number[];
  total_variance: number;
  marks: string[];
  points: RepresentationPoint[];
  description: string;
}

/** Activations written to the project's activations folder. */
export interface ActivationsExported {
  name: string;
  path: string;
  json_path: string;
  n: number;
  sites: string[];
  sha256: string;
  bytes: number;
}

export interface ProjectInfo {
  session_id: string;
  name: string;
  description: string;
  path: string;
  datasets: DatasetListing[];
}

/** What is known about newer versions of Logogram (see src/logogram/updates.py). */
export interface UpdateStatus {
  current: string;
  released: string | null;
  /** The user's choice about daily checks; null until asked. */
  automatic: boolean | null;
  latest: string | null;
  available: boolean;
  /** This version is months old and nothing newer is known: worth a look. */
  old: boolean;
  checked_at: string | null;
  error: string | null;
  notes_url: string | null;
  command: string;
}

export interface ServerState {
  version: string;
  project: ProjectInfo | null;
  model: ModelStatus;
  job: Job | null;
  first_run: boolean;
  theme: ThemeSetting;
  /** Whether single keys act as shortcuts (on until turned off). */
  single_key_shortcuts?: boolean;
  /** How the walkthrough of the example ended, or null while it never has. */
  walkthrough?: "finished" | "skipped" | null;
  projects_parent: string;
  update: UpdateStatus;
  sae?: SAEStatus;
  /** The runs waiting for the job in progress, first in line first. */
  queue?: QueuedRun[];
  /** The same runs, how the queue stands, and who runs it. */
  queue_status?: QueueStatus | null;
}

export interface RecentProject {
  path: string;
  name: string;
  opened: string | null;
  /** Null when the project can't be read now. */
  modified: string | null;
  /** Its folder isn't there now (or holds no project Logogram can read): it stays in the list
   * until it is removed from it, and `problem` says why. */
  missing?: boolean;
  problem?: string | null;
}

/** What deleting a project would delete, and what stops it now (logogram.project.DeletionPlan). */
export interface DeletionPlan {
  path: string;
  name: string;
  runs: number;
  drafts: number;
  datasets: number;
  queued: number;
  /** The folder's entries Logogram doesn't make there: while there are any, it isn't deleted. */
  others: string[];
  /** Why it can't be deleted now: a run in progress in it, its queue being run. */
  busy: string | null;
  /** Why it can't be deleted (others, or busy), and what to do; null when it can. */
  problem: string | null;
  /** What deleting it deletes, in words. */
  text: string;
}

/** Whether a rerun reproduced the run it reran, value by value (logogram.compare.reproduction_of). */
export interface Reproduction {
  run_id: string;
  original: string;
  /** Every per-prompt value matches exactly. */
  identical: boolean;
  rows: number;
  original_rows: number;
  /** The largest change in a per-prompt value; null when the rows differ. */
  largest: number | null;
  /** What a replay changed on purpose, in words. Absent for a rerun of the same spec. */
  change?: string | null;
  /** The sentence `logogram run` says it in. */
  text: string;
}

/** Each head's direct effect beside its total effect (logogram.compare.direct_against_total). */
export interface DirectAgainstTotal {
  /** The run each measure comes from. */
  direct: string;
  total: string;
  points: DirectTotalPoint[];
  n_prompts: number;
  direct_ci: number;
  total_ci: number;
}

export interface DirectTotalPoint {
  layer: number;
  head: number;
  label: string;
  direct: Stat;
  total: Stat;
}

/** The prompts that share a value of a meta field, and their mean at each site. */
export interface PromptGroup {
  name: string;
  n: number;
  /** Their mean clean minus corrupt score; null where the run reads one side alone. */
  gap: number | null;
  means: { mean: number | null; lo: number | null; hi: number | null }[];
}

/** The per-prompt values behind a run's strongest sites (logogram.runs.effects_by_prompt). */
export interface EffectsByPrompt {
  run_id: string;
  value: "effect" | "delta";
  sites: SiteResult[];
  prompts: number[];
  /** A row per site and a column per prompt. */
  values: (number | null)[][];
  gaps: (number | null)[];
  fields: { name: string; values: string[]; groups: PromptGroup[] }[];
  dataset_available: boolean;
}

/** A dataset file renamed (its new name and path) or deleted (the ones it had). */
export interface DatasetChanged {
  name: string;
  path: string;
}

/** A bundled example (logogram.gallery): what it asks, the result to expect, and its spec. */
export interface ExampleInfo {
  id: string;
  name: string;
  question: string;
  expect: string;
  /** The publication the result is read against. */
  source: string;
  /** Where its copy goes in the projects folder, and whether one is there already (opening the
   * example then opens that copy as it was left). */
  path: string;
  copied: boolean;
  experiment: string;
  n_prompts: number;
  spec: Spec;
}

export interface FolderListing {
  path: string;
  parent: string | null;
  is_project: boolean;
  entries: { name: string; path: string; is_project: boolean }[];
}

/** A problem report to paste into an issue (logogram.support): its rows, and the same as text. */
export interface ProblemReport {
  rows: { label: string; value: string }[];
  /** Whether the processor, GPUs, memory and operating system's version are in it. */
  hardware: boolean;
  text: string;
  new_issue_url: string;
}

export interface SystemIssue {
  severity: "error" | "warning" | "info";
  title: string;
  detail: string;
  fix: string | null;
}

export interface SystemReport {
  os: string;
  machine: string;
  python: string;
  cpu: string;
  cpu_cores: number | null;
  cpu_threads: number | null;
  memory_total: number;
  memory_available: number;
  /** Each GPU, by its index among those PyTorch sees (a spec names one as cuda:N); Apple's has no
   * index. */
  gpus: { name: string; memory_total: number; memory_free: number | null; bf16: boolean; index?: number | null }[];
  /** The GPU "cuda" (and "auto") runs on. */
  default_gpu?: number | null;
  backend: "cuda" | "mps" | "cpu";
  torch: string;
  torch_cuda: string | null;
  transformer_lens: string | null;
  transformers: string | null;
  recommended_dtype: Dtype;
  precision_note: string;
  hf_cache_free: number | null;
  /** Apple's GPU is there, but used only when chosen (TransformerLens reports silent errors on it). */
  mps_available: boolean;
  issues: SystemIssue[];
}

// -- spec --------------------------------------------------------------------------------------

export type Dtype = "float32" | "float16" | "bfloat16";
/** A robustness check reruns a sweep with one choice changed: the experiment, or the precision. */
export type RobustnessChange = { experiment: ExperimentSpec } | { dtype: Dtype };
/** Where the model runs: `cuda:N` is one GPU of several. */
export type Device = "auto" | "cpu" | "cuda" | "mps" | `cuda:${number}`;
export type StreamKind = "resid_pre" | "resid_mid" | "resid_post" | "attn_out" | "mlp_out";
/** A head's query, key or value. With grouped-query attention a key or value belongs to a
 * key/value head, which every query head of its group reads. */
export type HeadInputKind = "q" | "k" | "v";
export type SiteKind = StreamKind | "head" | "sae_feature" | HeadInputKind | "neuron";

export type PositionSpec =
  | { kind: "all" }
  | { kind: "last" }
  | { kind: "index"; index: number }
  | { kind: "label"; label: string };

export interface SiteSpec {
  kind: SiteKind;
  layer: number;
  /** A head's output (head), a query head (q), or a key/value head (k and v). */
  head?: number | null;
  /** A feature of the spec's SAE (kind sae_feature). */
  feature?: number | null;
  /** An MLP neuron (kind neuron): its activation, the input to the MLP's output projection. */
  neuron?: number | null;
  position: PositionSpec;
}

/** A sparse autoencoder: one published on Hugging Face (repository, folder and exact commit), or
 * one trained in the project (`source` "project": its name as `repo`, its folder saes/NAME as
 * `path`, and the hash of its files). */
export interface SAERef {
  repo: string;
  path: string;
  revision: string | null;
  source: "hub" | "project";
  sha256: string | null;
}

export interface SAEFit {
  variance_explained: number;
  l0: number;
  tokens: number;
  logit_diff?: number | null;
  spliced_logit_diff?: number | null;
  n?: number;
  skipped?: number;
}

export interface SAEInfo extends SAERef {
  /** The site it writes: heads' outputs (z, every head of the layer side by side) for "head". */
  site: StreamKind | "head";
  layer: number;
  d_in: number;
  d_sae: number;
  activation: string;
  k: number | null;
  normalize: string;
  format: string;
  note: string;
  fit: SAEFit | null;
  /** The site it reads: the MLP's input ("mlp_in") for a transcoder. */
  site_in?: string;
  transcoder?: boolean;
  /** A transcoder that also adds its input times a skip matrix to what it writes. */
  skip?: boolean;
  /** An SAE trained in the project: the model it was trained on, its corpus and what its training
   * measured on the held-out texts. */
  trained?: { model: TrainedModel | null; corpus: string | null; held_out: SAEHeldOut | null } | null;
  /** What to know before trusting it here, such as that it was trained on another model. */
  warnings?: string[];
}

/** One SAE of SAELens's registry, as the catalogue that ships with Logogram describes it: where
 * it is published, what its configuration states, and whether Logogram reads it exactly. */
export interface CatalogueSAE {
  release: string;
  id: string;
  /** The model as SAELens names it, and its Hugging Face id. */
  model: string;
  hf_model: string;
  repo: string;
  folder: string;
  /** The commit whose files the catalogue read; loading pins the repository's current one. */
  revision: string | null;
  licence: string | null;
  gated: boolean;
  hook: string | null;
  /** The site it writes (a transcoder reads its MLP's input), and its layer. */
  site: string | null;
  layer: number | null;
  width: number | null;
  architecture: string | null;
  kind: "sae" | "transcoder" | "skip_transcoder";
  reads: "exact" | "refused" | "unknown";
  reason: string | null;
  l0: number | null;
  verified: {
    revision: string;
    read: "header" | "weights";
    fit: { model: string; process_weights: boolean; tokens: number; variance_explained: number; l0: number } | null;
  } | null;
}

export interface SAECatalogue {
  model: string;
  source: string;
  /** SAEs for the model, how many Logogram reads exactly, and how many match the search. */
  total: number;
  exact: number;
  matches: number;
  saes: CatalogueSAE[];
}

/** What one feature writes directly into the logits: one unit of its decoder direction, read
 * through the final normalization (its scale held at its value at one token) and the
 * unembedding, skipping every later layer. Logit changes are relative to the vocabulary's mean. */
export interface FeatureWrites {
  feature: number;
  site: StreamKind | "head";
  layer: number;
  index: number;
  which: "clean" | "corrupt";
  tokens: string[];
  /** The token it was read at, and why that one: chosen, where the feature fires most in the
   * prompt, or the last token (it fires nowhere in the prompt). */
  position: number;
  token: string;
  chosen: "given" | "fires_most" | "last";
  /** The feature's activation at that token. */
  activation: number;
  promoted: { id: number; token: string; logit: number }[];
  suppressed: { id: number; token: string; logit: number }[];
  /** The length of one unit of the feature in the residual stream. */
  norm: number;
  /** The model's soft cap on its logits (the values are before it), or null. */
  soft_cap: number | null;
}

/** Whether a loaded model is made for chat: Logogram runs prompts as plain text, without the chat
 * template such models are trained on. */
export interface ChatFormat {
  instruct: boolean;
  /** Whether its tokenizer has a chat template. */
  template: boolean;
  /** Why it counts as made for chat, or null. */
  reason: string | null;
}

export interface SAEStatus {
  state: "none" | "loading" | "ready" | "error";
  repo?: string;
  path?: string;
  stage?: string;
  done?: number;
  total?: number;
  error?: string;
  info?: SAEInfo;
}

export interface TokenFeatures {
  index: number;
  which: "clean" | "corrupt";
  tokens: string[];
  labels: Record<string, number>;
  features: { feature: number; activation: number }[][];
  active: number[];
  first_real_token: number;
}

export interface FeatureReport {
  feature: number;
  which: "clean" | "corrupt";
  index: number;
  tokens: string[];
  activations: number[];
  top: { index: number; max: number; position: number; token: string; text: string }[];
  active_prompts: number;
  n: number;
}

/** What "the rest of the model" is made of, for a set that keeps its sites and replaces the rest:
 * components, or the queries, keys, values or neurons they are made of. */
export type UniverseKind = "head" | "attn_out" | "mlp_out" | HeadInputKind | "neuron";

/** Sites intervened on together, in one forward pass. With `complement`, the intervention covers
 * every component of the scope's universe except these sites ("keep the circuit, replace the
 * rest"); a complement set without sites replaces the whole universe. */
export interface SiteSetSpec {
  label: string;
  sites: SiteSpec[];
  complement: boolean;
}

/** Random sets beside each set of sites: `n` for each, redrawn within each site's own layer or
 * among every layer. */
export interface RandomSetsSpec {
  n: number;
  seed: number;
  match: "layer" | "model";
}

export type ScopeSpec =
  | { kind: "heads"; position: PositionSpec }
  | { kind: "layer_position"; site: StreamKind; positions: "each" | "labels" }
  | { kind: "layer_components"; components: StreamKind[]; position: PositionSpec }
  | { kind: "sites"; sites: SiteSpec[]; report_on?: number[] | null }
  /** Every feature of the spec's SAE; attribution patching keeps the top ones. With `choose_on`, a
   * seeded share of the prompts chooses them and the rest report them (both null: every prompt). */
  | { kind: "features"; position: PositionSpec; top: number; choose_on: number | null; seed: number | null }
  /** Sets of sites, each intervened on at once: one result per set (1 to 64 sets). With `singles`,
   * each site of a set of two or more is also intervened on alone; with `controls`, random sets
   * of the same size are drawn beside each set. */
  | { kind: "site_sets"; universe: UniverseKind[] | null; sets: SiteSetSpec[]; singles: boolean; controls: RandomSetsSpec | null }
  /** Every head's query, or every key/value head's key or value, at one position. */
  | { kind: "head_inputs"; input: HeadInputKind; position: PositionSpec }
  /** Every neuron of the MLPs of the chosen layers, at one position. */
  | { kind: "neurons"; layers: number[]; position: PositionSpec }
  /** The edges of the model's graph, for edge attribution: into the heads and MLPs of `layers`
   * (null: every layer) from every earlier node, and into the logits with `logits`. */
  | { kind: "graph"; layers: number[] | null; logits: boolean }
  /** Edges measured one at a time by path patching, everything else held (1 to 64). */
  | { kind: "edges"; edges: EdgeSpec[] };

/** A direction saved in the project, pinned by the hash of its tensor file when a run starts
 * (null until then). */
export interface DirectionRefSpec {
  name: string;
  sha256: string | null;
}

export interface DonorGroupSpec {
  field: string;
  match: "same" | "different";
}

/** What the baseline must show before anything is intervened on: a least share of the clean
 * prompts on which the model prefers the answer, a least mean clean–corrupt gap, or both. */
export interface GateSpec {
  min_correct: number | null;
  gap_direction?: "absolute" | "clean_higher" | "corrupt_higher";
  min_gap: number | null;
}

export type BaselineSpec =
  | { kind: "zero" }
  | { kind: "mean"; reference: "clean" | "corrupt" }
  /** With `group`, a prompt's donors are drawn only among the prompts with the same value of a
   * field of their meta, or a different one. */
  | { kind: "resample"; pool: "clean" | "corrupt"; donors: number; seed: number; group: DonorGroupSpec | null }
  /** Multiply the activation by a factor (0 removes it, 2 doubles it). */
  | { kind: "scale"; factor: number }
  /** Remove the activation's component along a saved direction, or set it to the reference
   * prompts' mean component. */
  | { kind: "projection"; direction: DirectionRefSpec; reference: "clean" | "corrupt" | null };

export type Direction = "clean_to_corrupt" | "corrupt_to_clean";

/** Where a path ends: a later head's query, key or value, a later MLP's input (before its
 * normalization), or the logits read directly. */
export type PathReceiverSpec =
  | { kind: "head"; layer: number; head: number; input: "q" | "k" | "v" }
  | { kind: "mlp"; layer: number }
  | { kind: "logits" };

/** The node an edge of the model's graph starts from: the embeddings, a head's output or an MLP's. */
export type EdgeSenderSpec =
  | { kind: "embed"; layer?: null; head?: null }
  | { kind: "head"; layer: number; head: number }
  | { kind: "mlp"; layer: number; head?: null };

/** An edge: a sender's output read directly by one receiver's input, through the residual stream. */
export interface EdgeSpec {
  sender: EdgeSenderSpec;
  receiver: PathReceiverSpec;
}

/** The faithfulness curve of an edge attribution run: the k strongest edges as a circuit, for each
 * k of `counts`, patching the chosen edges (`chosen`) or every edge but them (`rest`), beside edges
 * chosen at random (`draws` seeded shuffles). */
export interface FrozenEdge { index: number; edge: EdgeSpec }
export interface CircuitOptions { circuit: true; indices: number[]; patch: "chosen" | "rest"; draws: number; seed: number }
export interface FaithfulnessCurveSpec {
  frozen: FrozenEdge[] | null;
  counts: number[];
  patch: "chosen" | "rest";
  control: { seed: number; draws: number };
}

/** How attribution patching estimates: one gradient at the receiver run, or integrated gradients
 * averaged over `steps` runs between the two prompts (2 to 64; null for one gradient). */
export type AttributionMethod = "gradient" | "integrated_gradients";

/** Which change in the metric ACDC compares with its threshold: how far removing an edge moves it
 * toward the source prompt's (the paper's rule), or how far in either direction. */
export type AcdcRule = "toward_source" | "either_way";

/** What steering adds: the mean difference of the training pairs, or one SAE feature's decoder
 * direction where the SAE reads. */
export type SteeringDirection =
  | { kind: "mean_difference" }
  | { kind: "sae_feature"; feature: number }
  /** A saved direction of one dimension; strength 1 moves along it as far as the training pairs'
   * mean difference does. */
  | { kind: "direction"; direction: DirectionRefSpec };

/** What a probe reads: which prompt of the pair it is, or a field of the pair's meta. */
export type ProbeLabels = { kind: "side" } | { kind: "meta"; field: string; prompts: "clean" | "corrupt" | "both" };

/** Greedy continuations of the first held-out prompts, unsteered and at each strength. */
export interface Continuations {
  prompts: number;
  tokens: number;
}

export type ExperimentSpec =
  | { kind: "activation_patching"; direction: Direction }
  | { kind: "ablation"; baseline: BaselineSpec }
  | { kind: "direct_logit_attribution"; prompts: "clean" | "corrupt" }
  | { kind: "attribution_patching"; direction: Direction; method: AttributionMethod; steps: number | null }
  | { kind: "path_patching"; direction: Direction; receivers: PathReceiverSpec[]; freeze_mlps: boolean }
  | { kind: "edge_attribution"; direction: Direction; method: AttributionMethod; steps: number | null; curve: FaithfulnessCurveSpec | null }
  /** ACDC: the graph's edges removed one at a time, each kept out when removing it changes the
   * metric's mean by less than `threshold` (in the metric's units), counted as `rule` says. */
  | { kind: "acdc"; direction: Direction; threshold: number; rule: AcdcRule }
  | {
      kind: "steering";
      apply_to: "clean" | "corrupt";
      direction: SteeringDirection;
      coefficients: number[];
      train_fraction: number;
      seed: number;
      control: boolean;
      continuations: Continuations | null;
    }
  /** Patch only the component along a saved direction (or within a saved subspace). */
  | { kind: "subspace_patching"; direction: Direction; subspace: DirectionRefSpec }
  /** Distributed alignment search: learn a subspace whose patching carries the effect. */
  | {
      kind: "das";
      direction: Direction;
      dimensions: number;
      train_fraction: number;
      seed: number;
      steps: number;
      learning_rate: number;
      control: boolean;
    }
  /** A linear probe at each site, measured on held-out pairs. It has no metric. */
  | {
      kind: "probe";
      labels: ProbeLabels;
      train_fraction: number;
      seed: number;
      regularization: number;
      iterations: number;
      control: boolean;
    };

export type ExperimentKind = ExperimentSpec["kind"];

/** What a run's per-prompt values are: patched runs, estimates of them, terms of a split, or a
 * probe's held-out accuracy. */
export type Measure = "intervention" | "estimate" | "attribution" | "probe";

/** What a forward pass is measured by (src/logogram/spec.py, METRIC_LABELS). */
export type MetricKind = "logit_diff" | "logprob_diff" | "logprob" | "prob" | "prob_diff" | "kl" | "readout";

/** What a readout metric reads inside the model: a neuron, a saved direction's component at a
 * stream site, or a feature of the spec's SAE. */
export type ReadoutUnit =
  | { kind: "neuron"; layer: number; neuron: number }
  | { kind: "direction"; direction: DirectionRefSpec; site: StreamKind; layer: number }
  | { kind: "sae_feature"; feature: number };
export type Normalization = "dataset_gap" | "prompt_gap";
export type Side = "clean" | "corrupt";

/** The metric of a spec. The KL divergence is measured from a target prompt's next-token
 * distribution, which has no default. */
export type MetricSpec =
  | { kind: Exclude<MetricKind, "kl" | "readout">; normalization: Normalization }
  | { kind: "kl"; target: Side; normalization: Normalization }
  | {
      kind: "readout";
      unit: ReadoutUnit;
      position: { kind: "last" } | { kind: "index"; index: number } | { kind: "label"; label: string };
      normalization: Normalization;
    };

/** The model of a spec: from Hugging Face, pinned by its revision, or a local folder found by the
 * hash of its files (`sha256`). */
export interface ModelRef {
  id: string;
  source: "hub" | "local";
  revision: string | null;
  sha256: string | null;
  dtype: Dtype;
  device: Device;
  process_weights: boolean;
}

/** How prompts are wrapped in the model's own chat template: as the person's message, or as the
 * start of the model's reply to a fixed message. */
export type ChatTemplateSpec =
  | { kind: "user_turn"; system: string | null }
  | { kind: "assistant_prefix"; system: string | null; user: string };

/** A version 7 spec: every choice that can change a number is stated. A probe has no metric. */
export interface Spec {
  logogram_spec: 7;
  name: string;
  notes: string;
  model: ModelRef;
  dataset: { path: string; sha256: string | null; limit: number | null };
  tokenization: { prepend_bos: boolean; chat_template: ChatTemplateSpec | null };
  experiment: ExperimentSpec;
  scope: ScopeSpec;
  metric: MetricSpec | null;
  /** Percentile bootstrap; with `cluster`, over groups of prompts sharing that field of their
   * meta; with `cross` too, over both fields at once. */
  statistics: { bootstrap: number; ci: number; seed: number; cluster: string | null; cross: string | null };
  execution: { batch_size: number };
  gate: GateSpec | null;
  predictions?: PredictionSettings | null;
  sae?: SAERef | null;
}

/** A tuned lens trained in the project, pinned by the hash of its file. */
export interface LensRef {
  name: string;
  sha256: string | null;
}

export interface PredictionSettings {
  method: "final_norm_logit_lens" | "tuned_lens";
  /** The tuned lens, for the tuned_lens method; null for the logit lens. */
  lens: LensRef | null;
  prompt_index: number;
  which: "clean" | "corrupt";
  position: { kind: "last" } | { kind: "index"; index: number };
  top_k: number;
}

export interface PredictionReport {
  index: number;
  position: number;
  tokens: string[];
  settings: PredictionSettings;
  /** The tuned lens read; null (or absent, in older reports) for the logit lens. */
  lens?: { name: string; sha256: string; layers: number[]; width: number; model: TrainedModel } | null;
  layers: {
    layer: number;
    top: { id: number; token: string; prob: number }[];
    answer_prob: number;
    distractor_prob: number;
    logit_diff: number;
    /** Read through a tuned lens's translator, or as the logit lens reads it. */
    readout?: "logit_lens" | "tuned_lens";
  }[];
  batch_members: number[];
  answer: string;
  distractor: string;
  /** How the lens reads the answer: one token, a set (summed), or a continuation's first token. */
  answer_reading?: "token" | "set" | "first_token";
  issues: { index: number; kind: string; message: string }[];
}

export interface NoteInput {
  title: string;
  body: string;
  model: Spec["model"];
  sites: SiteSpec[];
  run_id: string | null;
}

export interface ResearchNote extends NoteInput {
  id: string;
  revision: number;
  created: string;
  updated: string;
}

// -- results -----------------------------------------------------------------------------------

export interface Stat {
  mean: number | null;
  sd: number | null;
  lo: number | null;
  hi: number | null;
}

/** A site of a run's results: a site of the model, a set of sites (a row of a site_sets run,
 * whose layer is -1 and whose members are its sites), or an edge of the model's graph (whose
 * layer is its receiver's, the last for the logits). */
export type ResultKind = SiteKind | "site_set" | "edge";

export interface SiteBase {
  index: number;
  kind: ResultKind;
  layer: number;
  head: number | null;
  feature?: number | null;
  /** The MLP neuron of a neuron site. */
  neuron?: number | null;
  position: PositionSpec;
  position_key: string;
  row: number;
  col: number;
  label: string;
  /** One of several measurements of the same site, such as a steering strength or its control,
   * or a set of sites (whether it keeps its sites, and how many). */
  variant?: {
    coefficient?: number;
    control?: boolean;
    complement?: boolean;
    size?: number;
    subspace?: "learned" | "full" | "random";
    /** A site intervened on alone because its set asked for its sites alone (`singles`). */
    single?: boolean;
    /** A random set: the index of the set it was drawn beside (`controls`). */
    control_of?: number;
  } | null;
  variant_key?: string | null;
  /** The sites of a set intervened on together (kind site_set). */
  members?: SiteSpec[] | null;
  /** An edge's sender and receiver (kind edge). */
  edge?: EdgeSpec;
}

export interface SiteResult extends SiteBase {
  n: number;
  effect: Stat;
  delta: Stat;
  /** The spec's metric, patched (absent in runs that measured the logit difference only). */
  patched_metric?: number | null;
  /** log P(answer) − log P(distractor), patched: the logit difference for single tokens. */
  patched_logit_diff: number | null;
  answer_prob: number | null;
  answer_prob_delta: number | null;
  sign_flips: number;
  opposite_sign: number;
  /** Corrected for the number of sites (finished runs only): a band that holds for every site
   * together, and the Benjamini–Hochberg q-value. */
  band?: { lo: number; hi: number } | null;
  q?: number | null;
  /** The Holm-adjusted p-value over the run's sites (runs since 0.8). */
  p_holm?: number | null;
}

export interface LayoutAxis {
  key: string;
  label: string;
  position?: number;
  clean?: string;
  corrupt?: string;
  differs?: boolean;
  /** Steering columns: the strength, and whether it is along the random control direction. */
  coefficient?: number;
  control?: boolean;
  /** Sets of sites: whether the row's set keeps its sites, and how many it holds. */
  complement?: boolean;
  size?: number;
  /** A key/value head's column: the query heads that read it. */
  query_heads?: number[];
  /** A layer's row of a neurons run: how many neurons it has (its columns). */
  neurons?: number;
  /** Edges: the sender (a row) or receiver (a column) it is: its kind, layer and head. */
  node?: "embed" | "head" | "mlp" | "q" | "k" | "v" | "logits";
  layer?: number;
  head?: number | null;
}

export interface Layout {
  /** head_inputs: every head's query or key/value head's key or value (`site`); neurons: every
   * neuron of the chosen layers, a row per layer with no columns listed; edges: senders by
   * receivers of an edge attribution run. */
  kind: "heads" | "layer_position" | "layer_components" | "sites" | "steering" | "site_sets" | "head_inputs" | "neurons" | "edges" | "probe" | "das";
  site?: StreamKind | HeadInputKind | "neuron";
  row_title: string;
  col_title: string;
  rows: LayoutAxis[];
  cols: LayoutAxis[];
  /** Sets of sites: the components a set that keeps its sites replaces. */
  universe?: UniverseKind[] | null;
}

export interface GroupStats {
  mean: number | null;
  sd: number | null;
}

export interface ModelShape {
  id: string;
  n_layers: number;
  n_heads: number;
  /** Fewer than n_heads with grouped-query attention. */
  n_key_value_heads?: number | null;
  d_model?: number;
  d_head?: number;
  d_mlp?: number | null;
  site_kinds?: string[] | null;
  block_structure?: string | null;
  normalization?: string | null;
  activation?: string | null;
}

export interface Summary {
  run_id: string;
  name: string;
  description: string;
  model: ModelShape | null;
  n_prompts: number;
  n_sites: number;
  layout: Layout;
  receiver: "clean" | "corrupt";
  reference: "clean" | "corrupt";
  /** Absent in runs from before it existed: those are interventions. */
  measure?: Measure;
  metric: SummaryMetric;
  statistics: SummaryStatistics;
  baseline: {
    clean: PromptSetStats;
    corrupt: PromptSetStats;
    /** The metric's gap the effects are normalized by: reference − receiver. */
    gap: GroupStats;
  };
  sites: SiteResult[];
  per_prompt: Record<string, (number | null)[]>;
  donors: number[][] | null;
  warnings: string[];
  /** Direct logit attribution: the mean logit difference and what it splits into. */
  direct?: DirectSplit | null;
  /** Steering: the prompts that trained the directions, the held-out ones measured, the length of
   * each row's vector at strength 1, each steered site and strength against its random control,
   * and for an SAE feature what strength 1 is. */
  steering?: {
    train: number[];
    test: number[];
    norms: number[];
    control?: ControlComparison[] | null;
    feature?: SteeringFeature | null;
    /** Along a saved direction: which, and how far strength 1 moves along it at each row. */
    direction?: { name: string; sha256: string; along: number[] } | null;
  } | null;
  /** Runs on SAE features: the SAE, its fit on these prompts, and (attribution patching) how much
   * of the site's estimated effect its features account for. */
  features?: {
    sae: SAEInfo;
    fit: SAEFit;
    site_estimate?: number | null;
    features_estimate?: number | null;
    /** Through a transcoder's skip connection, which no feature carries. */
    skip_estimate?: number | null;
    evaluated?: number | null;
    /** Every feature, chosen on some prompts and reported on the others: their dataset indices. */
    chosen_on?: number[] | null;
    reported_on?: number[] | null;
  } | null;
  /** Sets of sites: each set against the set that replaces the whole universe. */
  circuit?: CircuitInfo | null;
  /** Attribution patching: one gradient, or integrated gradients over steps. */
  attribution?: { method: AttributionMethod; steps?: number | null } | null;
  /** How the prompts were wrapped in the model's own chat template: the template's SHA-256, and
   * its text before and after each prompt. */
  chat_template?: {
    kind: ChatTemplateSpec["kind"];
    system: string | null;
    user: string | null;
    sha256: string;
    before: string;
    after: string;
  } | null;
  /** A run that stopped before the end: what it kept. Absent or null for a finished run. */
  partial?: PartialRun | null;
  /** Edge attribution: the graph, how the estimates were taken, what it cost, and the curve. */
  edges?: EdgeRun | null;
  /** A probe run: the labels and classes, chance, the split, each site's probe and its control. */
  probe?: ProbeRun | null;
  /** Distributed alignment search: the subspace's size, its training, and the split. */
  das?: DASRun | null;
  /** ACDC: the circuit it found, the rule it kept edges by, and how faithful the circuit is. */
  acdc?: AcdcRun | null;
}

/** One point of a faithfulness curve: k edges and how much of the behavior they carry. */
export interface EdgeCurvePoint {
  k: number;
  faithfulness: Stat;
  /** The mean metric of the patched runs. */
  metric: number | null;
  /** The random control: each draw's mean faithfulness. */
  draws?: (number | null)[] | null;
}

/** The k strongest edges as a circuit for each k, beside edges chosen at random, and every edge
 * of the scope patched (with the whole graph, the source run: `source_difference` is how far its
 * metric is from the source prompt's, over prompts). */
export interface EdgeCurve {
  frozen_indices?: number[] | null;
  patch: "chosen" | "rest";
  counts: number[];
  dropped: number[];
  seed: number;
  draws: number;
  strongest: EdgeCurvePoint[];
  random: EdgeCurvePoint[];
  every: EdgeCurvePoint;
  source_difference?: number | null;
  per_prompt: Record<string, (number | null)[][]>;
}

/** What a run would cost, or cost: per batch of prompts and for the whole run. */
export interface EdgeCost {
  edges: number;
  batches: number;
  forward_per_batch: number;
  backward_per_batch: number;
  patched_per_batch: number;
  forward: number;
  backward: number;
  memory_per_batch: number;
  values: number;
  text?: string;
  /** ACDC: the memory the source prompts' senders take, kept for every pass. */
  cache?: number;
  /** ACDC, before a run: how long one edge-patched pass of the largest batch took here, and the
   * whole run at that pace. */
  seconds_per_pass?: number;
  seconds?: number | null;
}

/** An edge attribution run: the graph, how its estimates were taken, the model's measured
 * properties they rely on, what it cost, and its faithfulness curve. The summary lists the
 * `reported` strongest edges; edges.parquet holds every edge. */
export interface EdgeRun {
  method: AttributionMethod;
  steps?: number | null;
  n_edges: number;
  n_senders: number;
  n_receivers: number;
  reported: number;
  structure: "sequential" | "parallel";
  gradient: string;
  checks: Record<string, number>;
  cost: EdgeCost;
  curve?: EdgeCurve | null;
  /** Over every edge, not only those listed: intervals that exclude zero one edge at a time
   * (single), simultaneous bands that do (banded), and q-values below 1 − the CI level. */
  corrections?: { edges: number; single: number; banded: number; discoveries: number } | null;
}

/** An ACDC run: the graph, the rule and threshold its edges were kept by, the circuit (`kept`,
 * the indices of its edges) and how faithful it is (0 is the source run, 1 the receiver run with
 * every edge). Each listed edge's values are the change its removal made when it was tested. */
export interface AcdcRun {
  threshold: number;
  rule: AcdcRule;
  /** The sign of a change toward the source run's metric. */
  source_sign: 1 | -1;
  order: string;
  n_edges: number;
  n_kept: number;
  kept: number[];
  n_senders: number;
  n_receivers: number;
  reported: number;
  structure: "sequential" | "parallel";
  checks: Record<string, number>;
  cost: EdgeCost;
  /** The mean metric with every edge kept, and of the circuit. */
  full: number | null;
  circuit: number | null;
  faithfulness: Stat;
  per_prompt: Record<string, (number | null)[]>;
  corrections?: { edges: number; single: number; banded: number; discoveries: number } | null;
}

/** An edge attribution or ACDC spec on the loaded model, before it runs (POST /api/edges/plan). */
export interface EdgePlan {
  n_edges: number | null;
  n_senders: number | null;
  n_receivers: number | null;
  structure?: "sequential" | "parallel" | null;
  cost?: EdgeCost | null;
  text?: string | null;
  free?: number | null;
  /** Why a run would be refused, and how to fix it; null when it would run. */
  refusal: string | null;
}

/** An edge attribution run's estimates against its latest verification by path patching. */
export interface EdgeVerification {
  run: string;
  n: number;
  spearman: number | null;
  same_sign: number;
  rows: {
    label: string;
    edge: EdgeSpec;
    estimate: Stat;
    measured: Stat;
    estimate_index: number;
    measured_index: number;
    estimate_rank?: number | null;
    measured_rank?: number | null;
  }[];
}

export interface SummaryMetric {
  kind: MetricKind | string;
  target?: Side | null;
  /** The metric in words, such as "logit difference" (absent in older runs). */
  label?: string | null;
  normalization: Normalization;
  denominator: number | null;
  description: string;
  normalized_effect: string;
}

export interface SummaryStatistics {
  bootstrap: number;
  ci: number;
  seed: number;
  method: string;
  /** The meta field whose values group prompts into clusters, and how many clusters there were. */
  cluster?: string | null;
  clusters?: number | null;
  /** The second field of a bootstrap crossed over two, and how many values it has. */
  cross?: string | null;
  cross_clusters?: number | null;
  /** The two-sided tail each site's simultaneous band keeps, and what the bands and q-values mean. */
  band_level?: number | null;
  multiple_comparisons?: string | null;
}

export interface PromptSetStats {
  /** log P(answer) − log P(distractor): the logit difference for single tokens. */
  logit_diff: GroupStats;
  answer_prob: GroupStats;
  prefers_answer: number;
  /** The spec's metric (absent in older runs, which measured the logit difference). */
  metric?: GroupStats | null;
}

/** A steered site and strength against its random control, from the same resamples: the
 * difference of their effects' magnitudes, |direction| − |control|. */
/** Steering along an SAE feature: the feature and its SAE, where the SAE writes (the site its
 * decoder direction is added to; "head" is every head's output z), and for each row of the
 * layout what strength 1 is: the feature's typical activation, the mean of its positive
 * activations at the row's token of the training pairs' clean and corrupt prompts (`fired` of
 * the `measured` activations were positive). */
export interface SteeringFeature {
  feature: number;
  sae: SAERef & { revision: string };
  site: StreamKind | "head";
  layer: number;
  transcoder: boolean;
  /** The SAE standardizes its inputs: each prompt's vector is also scaled by its input's spread. */
  standardized: boolean;
  activations: number[];
  fired: number[];
  measured: number[];
}

/** Tokens a model generated, and each as its tokenizer writes it. */
export interface GeneratedTokens {
  ids: number[];
  tokens: string[];
}

/** A probe at one site of the layout: its accuracy on the training and the held-out examples. */
export interface ProbeSite {
  index: number;
  control: boolean;
  train_accuracy: number;
  test_accuracy: number;
}

/** A site's probe against its control, pair by pair: the difference of their held-out accuracies
 * and its interval; selective where the interval lies above zero. */
export interface ProbeSelectivity {
  row: number;
  index: number;
  control_index: number;
  difference: number | null;
  lo: number | null;
  hi: number | null;
  selective: boolean;
}

export interface ProbeRun {
  labels: string;
  classes: string[];
  /** The held-out accuracy of always answering the most common training class. */
  chance: number;
  train: number[];
  test: number[];
  examples: { train: number; test: number };
  /** The scope's own layout of the probed sites, and where each (a row of the layout) is in it. */
  grid: Layout & { sites: { row: number; col: number }[] };
  sites: ProbeSite[];
  selectivity: ProbeSelectivity[];
}

export interface DASRun {
  dimensions: number;
  steps: number;
  learning_rate: number;
  train: number[];
  test: number[];
  /** Each site's learned subspace (`index` in the layout, of row `row`): the mean normalized
   * effect on the training pairs after each step. */
  sites: { index: number; row: number; curve: number[]; train_effect: number | null }[];
}

/** A steering run's continuations.json: greedy continuations of the first held-out prompts,
 * without steering and with each row's vector at each strength (and its random control). */
export interface ContinuationsFile {
  logogram_continuations: 1;
  run_id: string;
  receiver: Side;
  tokens: number;
  decoding: "greedy";
  rows: { row: number; label: string }[];
  prompts: {
    index: number;
    /** The steered prompt as written, and as the model read it. */
    text: string;
    prompt: string[];
    unsteered: GeneratedTokens;
    steered: (GeneratedTokens & { row: number; coefficient: number; control: boolean; key: string })[];
  }[];
}

export interface ControlComparison {
  row: number;
  coefficient: number;
  index: number;
  control_index: number;
  difference: number | null;
  lo: number | null;
  hi: number | null;
  beats_control: boolean;
}

export interface CircuitControl {
  n: number;
  mean: number;
  sd: number;
  lo: number;
  hi: number;
  /** How many random sets are at least as far from zero as the set's own effect. */
  beyond: number;
  p: number;
}

export interface CircuitRow {
  index: number;
  label: string;
  complement: boolean;
  size: number;
  /** The set's effect as a share of the set that replaces everything. */
  share?: Stat | null;
  /** For a set that keeps its sites: 1 − share, the part of the behavior they carry alone. */
  faithfulness?: Stat | null;
  /** For a keeping set one site short of another: how much faithfulness that site adds. */
  without?: { of: string; site: string; drop: Stat } | null;
  /** For a set of two sites also run alone: effect(both) − effect(a) − effect(b). */
  /** What the set does beyond the sum of its sites alone. `parts` and `sum` list every site and
   * their effects' sum (runs since 0.8; before, a set of two with `a` and `b`). */
  interaction?: { a: string; b: string | null; parts?: string[] | null; sum?: Stat | null; effect: Stat } | null;
  /** Where the set's effect lies among the random sets drawn beside it. */
  control?: CircuitControl | null;
  /** A site added alone by the scope's `singles`, not one of the scope's own sets. */
  single?: boolean;
}

export interface CircuitInfo {
  universe: UniverseKind[] | null;
  /** The index of the set that replaces the whole universe, if the scope has one. */
  everything: number | null;
  rows: CircuitRow[];
}

export interface DirectSplit {
  prompts: "clean" | "corrupt";
  logit_diff: number | null;
  embeddings: number | null;
  attention: number | null;
  mlp: number | null;
  biases: number | null;
}

export interface Manifest {
  run_id: string;
  status: string;
  started_at?: string;
  finished_at?: string;
  wall_time_s?: number;
  error?: string | null;
  versions?: Record<string, string | null>;
  model?: {
    id: string;
    revision: string;
    /** A local model, by the hash of its files. */
    source?: "hub" | "local" | null;
    sha256?: string | null;
    architecture: string;
    process_weights: boolean;
    backend: string;
    backend_version: string;
    /** Whether the model is made for chat: its prompts ran as plain text, without its template. */
    chat?: ChatFormat | null;
  };
  device?: {
    type: string;
    /** Which of the machine's GPUs (cuda:N). */
    index?: number | null;
    name: string;
    cuda: string | null;
    threads: number;
    deterministic_algorithms: boolean;
  };
  dtype?: string;
  /** The prompts the run read: its saved copy, and the dataset it was copied from. */
  dataset?: { path: string; sha256: string; n: number; source_path?: string | null };
  derived_from?: DerivedFrom | null;
  /** The chat template the prompts were wrapped in. */
  chat_template?: { kind: ChatTemplateSpec["kind"]; sha256: string } | null;
}

/** Where a run came from: another run (a robustness check, a rerun, a verification), or a sweep. */
export type DerivedFrom =
  | { run: string; kind: "robustness" | "rerun" | "verification"; change?: string | null }
  | SweepMember;

/** A value a sweep runs: a seed, or a dataset's path or a revision as given. */
export type SweepValue = number | string;

/** A run of a sweep (src/logogram/schema.py SweepMember): every run of it records the sweep. */
export interface SweepMember {
  kind: "sweep";
  sweep: string;
  /** The field it varies, dotted as in the spec, and this run's value and place among the values. */
  field: string;
  value: SweepValue;
  index: number;
  of: number;
  values: SweepValue[];
  /** The run the sweep was made from, and the value it stands in for (not run again). */
  run: string | null;
  original: number | null;
  /** This run's value in words, such as "bootstrap seed 2". */
  change: string | null;
}

export type SweepKind = "seed" | "dataset" | "revision";

/** A field a run's spec can be swept over (GET /api/runs/{id}/sweep-fields). */
export interface SweepField {
  field: string;
  kind: SweepKind;
  label: string;
  plural: string;
  description: string;
  current: SweepValue | null;
  current_label: string | null;
  /** What the app offers at first: the spec's own value first, so its run stands in for it. */
  suggested: SweepValue[];
}

/** What a sweep is asked for: a run (or a spec) and the values of one of its fields, in order. */
export interface SweepRequest {
  run?: string;
  spec?: Spec;
  field: string;
  values: SweepValue[];
}

/** The runs a sweep makes, one per value (POST /api/sweeps/plan). */
export interface SweepPlan {
  sweep: string;
  field: string;
  kind: SweepKind;
  label: string;
  plural: string;
  values: SweepValue[];
  labels: string[];
  original: string | null;
  stands_in: number | null;
  runs: { index: number; value: SweepValue; label: string; name: string | null; original: boolean }[];
}

export interface SweepStarted {
  sweep: string;
  plan: SweepPlan;
  run_id: string | null;
  job: Job | null;
  queue: QueuedRun[];
}

export type SweepStatus = "finished" | "failed" | "cancelled" | "running" | "draft" | "missing" | "deleted";

export interface SweepValueRow {
  index: number;
  value: SweepValue;
  label: string;
  run: string | null;
  status: SweepStatus;
  /** The run the sweep was made from, standing in for this value. */
  original: boolean;
  title: string | null;
  error: string | null;
  n_prompts: number | null;
  /** The commit a revision resolved to, and the prompts a dataset held, as the run pinned them. */
  revision: string | null;
  dataset_sha256: string | null;
}

/** One site at one value: the run's mean effect, its interval and SD over prompts, and n. */
export interface SweepPoint {
  mean: number | null;
  lo: number | null;
  hi: number | null;
  sd: number | null;
  n: number | null;
}

export type SweepVerdict = "holds" | "size" | "sign" | "uncertain" | "unknown";

export interface SweepSite {
  key: string;
  rank: number;
  label: string;
  kind: ResultKind;
  layer: number;
  head: number | null;
  feature: number | null;
  neuron?: number | null;
  position: PositionSpec | null;
  position_key: string;
  variant: SiteBase["variant"];
  variant_key: string | null;
  /** One per value; null where the value has no results for this site (never zero). */
  points: (SweepPoint | null)[];
  measured: number;
  /** The spread of its means across the values that measured it. */
  spread: { mean: number; sd: number | null; min: number; max: number } | null;
  /** The median half-width of the runs' own intervals. */
  half_width: number | null;
  above: number[];
  below: number[];
  /** Two values whose intervals exclude zero on opposite sides; two whose intervals exclude each other. */
  sign: number[] | null;
  apart: number[] | null;
  missing: number[];
  excludes_zero: "every" | "some" | "none";
  verdict: SweepVerdict;
  text: string;
}

/** A sweep read back (GET /api/sweeps/{id}). */
export interface SweepTable {
  sweep: string;
  field: string;
  kind: SweepKind;
  label: string;
  plural: string;
  description: string;
  name: string;
  created: string | null;
  original: string | null;
  stands_in: number | null;
  values: SweepValueRow[];
  finished: number;
  choose: "first" | "all";
  top: number;
  chosen: string;
  problem: string | null;
  n_sites: number;
  sites: SweepSite[];
  counts: Record<SweepVerdict, number>;
  headline: string;
  spread: string;
  notes: string[];
  ci: number | null;
  measure: Measure | null;
  metric: SummaryMetric | null;
  experiment: ExperimentSpec | null;
}

/** A model's branches and tags on Hugging Face, each with its commit (GET /api/models/revisions). */
export interface Revisions {
  id: string;
  revisions: { name: string; commit: string; kind: "branch" | "tag" }[];
}

export interface RunListing {
  id: string;
  name: string;
  description: string;
  status: "finished" | "failed" | "cancelled" | "draft" | "running";
  created: string | null;
  finished: string | null;
  wall_time_s: number | null;
  n_prompts: number | null;
  layout_kind: Layout["kind"] | null;
  model_id: string;
  dataset: string;
  experiment: ExperimentSpec;
  scope: ScopeSpec;
  derived_from: DerivedFrom | null;
  error: string | null;
  /** Per layer, the largest normalized effect (signed): writes the run's logogram. */
  profile?: number[] | null;
  /** Running in another process (logogram run, a notebook, another server): its progress isn't
   * streamed here, so the app reads the history again to see it end. */
  elsewhere?: boolean;
  /** The dataset the run read, as it was named when it ran (`dataset` is then its snapshot). */
  dataset_source?: string | null;
  /** What a person says about the run, kept beside its spec (annotations.json): a title shown
   * instead of the spec's name, a star, archived (kept out of the history until shown). */
  title?: string | null;
  starred?: boolean;
  archived?: boolean;
  /** Why the run's annotations.json was ignored, when it can't be read. */
  annotations_error?: string | null;
  /** The run's spec can't be read: `error` says what is wrong and how to fix it. Its folder can
   * be deleted; it can't be opened. */
  damaged?: boolean;
  /** A cancelled or failed run that kept what finished. */
  partial?: PartialRun | null;
}

/** What a run that stopped before the end (cancelled, or failed mid-sweep) kept. A sweep that goes
 * layer by layer (site by site, set by set) keeps the sites every prompt ran at; a method that
 * measures every site at once keeps every site over the prompts that finished. Statistics come
 * from the kept rows as for a finished run. */
export interface PartialRun {
  status: "cancelled" | "failed";
  unit: "layers" | "sites" | "sets" | "prompts";
  done: number;
  total: number;
  sites: number;
  sites_total: number;
  prompts: number;
  prompts_total: number;
  /** "Stopped after 7 of 12 layers: these are the layers that finished." */
  note: string;
  /** What the run doesn't keep, or keeps over the finished part only. */
  left_out: string[];
}

/** A change to what is said about a run. What is left out stays; a title of "" or null (or the
 * spec's own name) shows the spec's name again. */
export interface RunAnnotationsChange {
  title?: string | null;
  starred?: boolean;
  archived?: boolean;
}

export interface RunDetail {
  id: string;
  spec: Spec;
  summary: Summary | null;
  manifest: Manifest | null;
  predictions?: PredictionReport | null;
  /** What a steering run's model went on to say, when the run recorded it. */
  continuations?: ContinuationsFile | null;
  listing: RunListing | null;
  folder: string;
  /** A failed run's traceback, without the paths and names of the machine it ran on. */
  traceback?: string | null;
}

export interface PromptEvidence {
  index: number;
  clean: string | null;
  corrupt: string | null;
  answer: string | null;
  distractor: string | null;
  effect: number | null;
  delta: number | null;
  /** The spec's metric: patched, in the receiver prompt and in the reference prompt. */
  patched_metric?: number | null;
  receiver_metric?: number | null;
  reference_metric?: number | null;
  /** log P(answer) − log P(distractor): the logit difference for single tokens. */
  patched_logit_diff: number | null;
  receiver_logit_diff: number | null;
  reference_logit_diff: number | null;
  patched_answer_prob: number | null;
  receiver_answer_prob: number | null;
  flipped: boolean;
}

export interface SiteDetail {
  run_id: string;
  site: SiteResult;
  receiver: "clean" | "corrupt";
  reference: "clean" | "corrupt";
  metric: Summary["metric"];
  statistics: Summary["statistics"];
  prompts: PromptEvidence[];
  strongest: number[];
  weakest: number[];
  dataset_changed: boolean;
  dataset_available: boolean;
}

// -- prompts and analyses ----------------------------------------------------------------------

/** An answer or distractor: one string (a token, or a continuation of several tokens), or a set of
 * single tokens any of which counts. */
export type Answer = string | string[];

export interface PromptRecord {
  clean: string;
  corrupt: string;
  answer: Answer;
  distractor: Answer;
  positions?: Record<string, [number, number]>;
  /** The same labels as `positions`, as character spans in the corrupt prompt: with them the two
   * prompts may have different token lengths, and are matched label by label. */
  corrupt_positions?: Record<string, [number, number]>;
  id?: string;
  meta?: Record<string, unknown>;
}

/** A pair whose prompts have different token lengths for the loaded model, and those lengths. */
export interface UnevenPair {
  index: number;
  clean: number;
  corrupt: number;
}

export interface PromptIssue {
  index: number;
  kind: string;
  message: string;
}

export interface DatasetDetail {
  name: string;
  path: string;
  sha256: string;
  n: number;
  records: PromptRecord[];
  issues?: PromptIssue[];
  lengths?: number[];
  /** With a model loaded: the prompts whose answer or distractor is a continuation of several of
   * its tokens, which only the metrics that read continuations can score. */
  continuations?: number[];
  /** With a model loaded: the pairs whose prompts have different token lengths. They are matched
   * label by label, so they can be patched at a label or the last token only. */
  uneven?: UnevenPair[];
}

/** An answer or distractor as the loaded model reads it: its tokens, or the members of a set. */
export interface AnswerTokens {
  text: string;
  tokens: string[];
  id: number | null;
  /** A set of single tokens, any of which counts (its tokens are the members). */
  alternatives?: boolean;
}

export interface TokenStripData {
  clean: { tokens: string[]; ids: number[] };
  corrupt: { tokens: string[]; ids: number[] };
  /** With a chat template: the clean tokens that hold the prompt (first, one past the last); the
   * others are the template's. */
  prompt?: [number, number] | null;
  aligned: boolean;
  differs: number[];
  labels: Record<string, number>;
  /** The corrupt prompt's own labels, when the dataset gives them (corrupt_positions). */
  corrupt_labels?: Record<string, number> | null;
  /** Prompts of different lengths side by side: per column, a clean token's index and a corrupt
   * token's (null where that prompt has none there). Labelled tokens share a column. */
  columns?: [number | null, number | null][] | null;
  answer: AnswerTokens;
  distractor: AnswerTokens;
  issues: PromptIssue[];
}

export interface TopToken {
  token: string;
  id: number;
  prob: number;
}

export interface BaselinePrompt {
  index: number;
  clean: string;
  corrupt: string;
  answer: string;
  distractor: string;
  /** log P(answer) − log P(distractor): the logit difference for single tokens. */
  clean_logit_diff: number | null;
  corrupt_logit_diff: number | null;
  clean_answer_prob: number | null;
  corrupt_answer_prob: number | null;
  /** The requested metric (absent from servers that measured the logit difference only). */
  clean_metric?: number | null;
  corrupt_metric?: number | null;
  clean_top: TopToken[];
  corrupt_top: TopToken[];
}

/** The requested metric over the prompts, beside the preference the baseline always reports. */
export interface BaselineMetric {
  kind: MetricKind | string;
  target: Side | null;
  label: string;
  description: string;
  clean: number | null;
  corrupt: number | null;
  /** clean − corrupt. */
  gap: number | null;
}

export interface BaselineReport {
  n: number;
  prompts: BaselinePrompt[];
  issues: PromptIssue[];
  summary: {
    /** Means of log P(answer) − log P(distractor), the logit difference for single tokens. */
    clean_logit_diff: number | null;
    corrupt_logit_diff: number | null;
    gap: number | null;
    clean_prefers_answer: number;
    corrupt_prefers_answer: number;
    clean_answer_prob: number | null;
    corrupt_answer_prob: number | null;
    metric?: BaselineMetric | null;
  } | null;
}

export interface LookToken {
  id: number;
  token: string;
  prob: number;
}

/** Any text read without a dataset (POST /api/look). */
export interface LookReport {
  tokens: string[];
  ids: number[];
  prepend_bos: boolean;
  /** The chat template the text was wrapped in, and the tokens that hold the text itself. */
  chat_template?: ChatTemplateSpec | null;
  text_tokens?: [number, number] | null;
  top_k: number;
  position: number;
  /** After each token: the model's most likely next tokens. */
  predictions: LookToken[][];
  /** At `position`: what each layer would predict, when the logit lens holds for this model. */
  lens: { layer: number; top: LookToken[] }[] | null;
  lens_note: string | null;
}

export interface LookAttention {
  tokens: string[];
  layer: number;
  head: number;
  pattern: number[][];
}

export interface LookFeatures {
  tokens: string[];
  features: { feature: number; activation: number }[][];
  active: number[];
  first_real_token: number;
}

/** One SAE feature along any text: its activation at each token, and its largest from the first
 * real token on (POST /api/look/feature). */
export interface LookFeatureAlong {
  tokens: string[];
  feature: number;
  activations: number[];
  largest: number;
  position: number;
  first_real_token: number;
}

/** What to add while a text continues: `activation` units of a feature of the loaded SAE, at
 * every position from token `start` on. */
export interface LookSteer {
  feature: number;
  activation: number;
  start: number;
}

/** What the model writes after a text, greedily, and with a feature added if asked
 * (POST /api/look/continue). */
export interface LookContinuation {
  tokens: string[];
  ids: number[];
  prepend_bos: boolean;
  new: number;
  plain: GeneratedTokens;
  steer: (LookSteer & { site: string; layer: number; where: string; largest: number; largest_at: number }) | null;
  steered: GeneratedTokens | null;
}

export type HeadKindName = "previous_token" | "duplicate_token" | "induction";

export interface HeadKindScores {
  description: string;
  /** [layer][head]: the mean over sequences and its bootstrap interval. */
  mean: number[][];
  lo: number[][];
  hi: number[][];
  /** [sequence][layer][head]: the values the statistics come from. */
  per_sequence: number[][][];
}

export interface TopHead {
  layer: number;
  head: number;
  mean: number;
  lo: number;
  hi: number;
}

/** Every head scored by what it attends to on random tokens repeated twice (POST /api/heads/kinds). */
export interface HeadKindsReport {
  settings: { seed: number; sequences: number; length: number; prepend_bos: boolean; batch_size: number; bootstrap: number; ci: number; chat_template?: ChatTemplateSpec | null };
  n_layers: number;
  n_heads: number;
  kinds: Record<HeadKindName, HeadKindScores>;
  top: Record<HeadKindName, TopHead[]>;
}

/** What some heads read from one token, averaged over prompts (logogram.analysis.head_reads). */
export interface HeadReads {
  which: Side;
  /** "last", or a label of the prompts. */
  query: string;
  heads: { layer: number; head: number }[];
  /** "first", the prompts' labels and "elsewhere", with the prompts each is averaged over. */
  columns: { key: string; label: boolean; n: number }[];
  /** A row per head and a cell per column: null where the column's token always comes later. */
  cells: ({ mean: number | null; lo: number | null; hi: number | null } | null)[][];
  first_token: string | null;
  n: number;
  n_total: number;
  ci: number;
}

export interface AttentionData {
  layer: number;
  head: number;
  which: "clean" | "corrupt";
  index: number;
  tokens: string[];
  labels: Record<string, number>;
  pattern: number[][];
  average: number[][];
  /** Tokens shared by every averaged prompt (null where they differ). */
  average_tokens: (string | null)[];
  /** Labels at the same position in every averaged prompt. */
  average_labels: Record<string, number>;
  n_average: number;
  n_total: number;
  length: number;
}

export interface ComparisonChange {
  label: string;
  kind: ResultKind;
  layer: number;
  head: number | null;
  feature?: number | null;
  neuron?: number | null;
  position_key: string;
  variant_key?: string | null;
  index_a: number;
  index_b: number;
  row: number;
  col: number;
  effect_a: Stat;
  effect_b: Stat;
  rank_a: number;
  rank_b: number;
  /** "differs": the paired, prompt-by-prompt difference's interval excludes zero. */
  flags: ("sign" | "left_top" | "entered_top" | "differs")[];
  /** b − a in per-prompt effects, when both runs measured the same prompts. */
  difference?: { mean: number; lo: number; hi: number } | null;
}

export interface Comparison {
  run_a: string;
  run_b: string;
  n_common: number;
  n_a: number;
  n_b: number;
  spearman: number | null;
  top_k: number;
  top_overlap: number;
  top_a: string[];
  top_b: string[];
  changes: ComparisonChange[];
  flagged: number[];
  n_sign_changes: number;
  diff: { index_a: number; row: number; col: number; value: number }[];
  same_layout: boolean;
  spec_differences: { path: string; a: unknown; b: unknown }[];
  /** Whether both runs measured the same prompts, so effects were compared prompt by prompt. */
  paired?: boolean;
  /** Sites whose paired difference excludes zero. */
  n_differs?: number;
  /** Versions or devices the two manifests differ in: these alone can change the last digits. */
  environment_differences?: EnvironmentDifference[];
  /** A run that stopped early: what it kept (only the sites both runs have are compared). */
  partial_a?: PartialRun | null;
  partial_b?: PartialRun | null;
}

export interface EnvironmentDifference {
  /** A version ("torch"), or a device's "device.type", "device.name" or "device.cuda". */
  key: string;
  label: string;
  a: string;
  b: string;
}

/** What the server's results depend on beyond a spec (GET /api/environment). */
export interface Environment {
  logogram: string;
  python: string;
  implementation: string;
  os: string;
  architecture: string;
  /** Named as in run manifests: torch, transformer_lens, transformers, numpy, … */
  versions: Record<string, string | null>;
  torch_cuda: string | null;
  devices: string[];
  /** What a spec's "auto" device runs on here. */
  default_device: string;
}

/** What a run would need beyond the loaded model's weights (POST /api/models/run-memory). */
export interface RunMemory {
  device: string;
  batch_size: number;
  seq_len: number;
  /** Whether the method holds every layer's activations at once. */
  all_layers: boolean;
  activations: number;
  total: number;
  available: number;
  verdict: "fits" | "tight" | "wont_fit";
  explanation: string;
  /** The scope's sites, and what they hold (in total). */
  sites?: number;
  site_bytes?: number;
}

export interface MemoryEstimate {
  device: string;
  dtype: Dtype;
  n_params: number;
  weights: number;
  activations: number;
  /** Extra memory for a moment while the model loads, when its weights are processed. */
  processing: number;
  margin: number;
  total: number;
  available: number;
  verdict: "fits" | "tight" | "wont_fit";
  explanation: string;
}

export interface EstimateResponse {
  id: string;
  /** Null for a local model, which has no revisions. */
  revision: string | null;
  architecture: {
    n_layers: number;
    n_heads: number;
    d_model: number;
    d_mlp: number;
    d_vocab: number;
    n_ctx: number;
    architecture: string;
  };
  download_bytes: number;
  total_bytes: number;
  gated: boolean;
  /** Whether TransformerLens can load this architecture; if not, why (known before downloading). */
  supported: boolean;
  support_note: string | null;
  estimate: MemoryEstimate;
}

/** Whether a device is there to load a model on: what it resolves to here, or why it isn't and
 * what to choose instead. */
export interface DeviceCheck {
  device: Device;
  resolved: string | null;
  error: string | null;
}

export interface IOITemplate {
  id: string;
  text: string;
  default: boolean;
}

/** A setting of a task: true or false, one of `allowed`, or a list of distinct `allowed` values. */
export interface TaskOption {
  name: string;
  type: "bool" | "choice" | "choices";
  default: boolean | string | string[];
  description: string;
  allowed: string[];
}

/** A task Logogram generates prompts for (src/logogram/tasks.py). */
export interface TaskInfo {
  id: string;
  name: string;
  description: string;
  /** The metric that reads its answers, and the option values that change it. */
  metric: MetricKind;
  metric_when: { option: string; value: unknown; metric: MetricKind }[];
  options: TaskOption[];
  templates: IOITemplate[];
}

export interface DatasetCreated {
  name: string;
  path: string;
  n: number;
}

/** A dataset's prompt pairs, some edited and some left out, to save as a new dataset (POST
 * /api/datasets/derive). The dataset they come from never changes. */
export interface DeriveRequest {
  /** The dataset edited, by its path in the project, and the version of it that was edited. */
  dataset: string;
  dataset_sha256: string;
  name: string;
  /** Indices of the prompt pairs to leave out, and the new value of each edited one by index. */
  remove: number[];
  replace: Record<number, PromptRecord>;
}

export interface TaskDatasetCreated extends DatasetCreated {
  /** The metric that reads the new dataset's answers. */
  metric: MetricKind;
  /** The seed its prompts were made with, which can be a later one than asked for when prompts of
   * another dataset are avoided, and how many pairs were left out for repeating its text. */
  seed: number;
  left_out: number;
}

/** A prompt in the loaded model's own chat template: the whole text, where the prompt is in it
 * (null when the template changes the prompt, as `problem` says), the template's text before and
 * after a prompt, and its SHA-256. */
export interface ChatWrapped {
  text: string;
  start: number | null;
  end: number | null;
  before: string;
  after: string;
  sha256: string;
  problem: string | null;
}

/** A model added from a folder on this machine. Specs name it by its name and the hash of its
 * files; the folder is shown on this machine only. */
export interface LocalModel {
  name: string;
  folder: string;
  sha256: string;
  added: string;
  size: number;
  files: number;
}

// -- SAEs and lenses trained in the project -----------------------------------------------------

/** The model something was trained on: a Hugging Face model by id and revision, a local model by
 * the hash of its files, and whether TransformerLens processed its weights. */
export interface TrainedModel {
  id: string;
  source: "hub" | "local";
  revision: string | null;
  sha256: string | null;
  process_weights: boolean;
}

/** What an SAE's training measured on its held-out texts. */
export interface SAEHeldOut {
  tokens: number;
  fvu: number | null;
  variance_explained: number | null;
  l0: number;
  dead_share: number;
  loss: { clean: number; spliced: number; zero: number; recovered: number | null; tokens: number } | null;
}

/** How each text of a corpus becomes tokens, for training. */
export interface TextTokenization {
  prepend_bos: boolean;
  max_tokens: number;
}

/** An SAE's training spec (src/logogram/sae_training.py): every choice that can change its
 * weights. */
export interface SAETrainingSpec {
  logogram_sae_training: 1;
  name: string;
  notes?: string;
  model: ModelRef;
  corpus: { name: string; sha256: string | null };
  tokenization: TextTokenization;
  site: "resid_pre" | "resid_post" | "attn_out" | "mlp_out";
  layer: number;
  architecture: { kind: "topk"; k: number };
  d_sae: number;
  steps: number;
  batch_tokens: number;
  lr: number;
  betas: [number, number];
  eps: number;
  seed: number;
  held_out: number;
  normalize: "mean_squared_norm" | "none";
  auxk: { k: number; coefficient: number; dead_after: number } | null;
  log_every: number;
  model_batch: number;
}

/** A tuned lens's training spec (src/logogram/lenses.py). */
export interface LensTrainingSpec {
  logogram_lens_training: 1;
  name: string;
  notes?: string;
  model: ModelRef;
  corpus: { name: string; sha256: string | null };
  tokenization: TextTokenization;
  layers: number[] | null;
  steps: number;
  batch_tokens: number;
  lr: number;
  betas: [number, number];
  eps: number;
  weight_decay: number | null;
  seed: number;
  held_out: number;
  log_every: number;
  model_batch: number;
}

/** An SAE trained in the project, as its training recorded it, or why it can't be read. */
export interface TrainedSAE {
  name: string;
  path: string;
  error: string | null;
  sha256?: string | null;
  site?: string | null;
  layer?: number | null;
  d_in?: number | null;
  d_sae?: number | null;
  k?: number | null;
  model?: TrainedModel | null;
  corpus?: { name: string; sha256: string | null } | null;
  steps?: number | null;
  created?: string | null;
  held_out?: SAEHeldOut | null;
  spec?: SAETrainingSpec | null;
}

/** A tuned lens trained in the project, whether it reads the loaded model and if not why, or why
 * it can't be read. */
export interface TrainedLens {
  name: string;
  path: string;
  error: string | null;
  sha256?: string | null;
  layers?: number[] | null;
  width?: number | null;
  model?: TrainedModel | null;
  corpus?: { name: string; sha256: string | null } | null;
  steps?: number | null;
  created?: string | null;
  held_out?: { tokens: number; layers: { layer: number; logit_lens: number; tuned_lens: number | null }[] } | null;
  spec?: LensTrainingSpec | null;
  fits?: boolean | null;
  reason?: string | null;
}

/** What a training would take, or why it can't train. */
export interface TrainingPlan {
  refusal: string | null;
  layers?: number[] | null;
  texts?: { corpus: string; sha256: string; total: number; train: number; held_out: number; read?: number } | null;
  tokens?: { train: number; used: number; held_out: number; per_step: number; epochs: number | null } | null;
  memory?: { total: number; available: number; verdict: "fits" | "tight" | "wont_fit" } | null;
  seconds?: { total: number; collect?: number; train?: number; evaluate?: number } | null;
}

/** A point of a training's loss curve: an SAE's fraction of variance unexplained and features per
 * token, or a lens's KL divergence (the mean over its layers, and each layer's). */
export interface CurvePoint {
  step: number;
  tokens: number;
  fvu?: number;
  l0?: number;
  aux?: number | null;
  dead?: number | null;
  kl?: number;
  layers?: number[];
}

/** A training job's progress: its stage, how far along, and the loss curve so far. */
export interface TrainingProgress {
  stage?: "loading" | "reading" | "collecting" | "training" | "evaluating" | "writing" | "finished";
  done?: number;
  total?: number;
  curve?: CurvePoint[];
  name?: string;
  sha256?: string;
}
