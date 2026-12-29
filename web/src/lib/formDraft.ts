// An unsaved experiment form, kept in this browser's storage per project so a reload or reopening
// the project doesn't lose it. Storage can be missing, full or blocked: every access is guarded,
// and a stored form is used only when it has exactly the current form's shape. A form stored
// before a field existed takes the value the form starts with (and shows) for that field.

import { DEFAULT_FORM, type FormState } from "./formState";

const VERSION = 1;

export interface StoredForm {
  form: FormState;
  /** When it was stored, in milliseconds since 1970. */
  savedAt: number;
}

/** A short, stable name for a project folder, so storage keys don't spell out its path. */
export function projectKey(path: string): string {
  // 32-bit FNV-1a: enough to tell a person's projects apart.
  let hash = 0x811c9dc5;
  for (let i = 0; i < path.length; i++) {
    hash ^= path.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  return (hash >>> 0).toString(16).padStart(8, "0");
}

export function formStorageKey(projectPath: string): string {
  return `logogram.experimentForm.${projectKey(projectPath)}`;
}

export function serializeForm(form: FormState, savedAt: number): string {
  return JSON.stringify({ version: VERSION, savedAt, form });
}

/** The stored form, or null when there is none or it doesn't fit the current form exactly. */
export function parseStoredForm(text: string | null | undefined): StoredForm | null {
  if (!text) return null;
  let data: unknown;
  try {
    data = JSON.parse(text);
  } catch {
    return null;
  }
  if (!isObject(data) || data.version !== VERSION || !isNumber(data.savedAt)) return null;
  const form = parseForm(data.form);
  return form ? { form, savedAt: data.savedAt } : null;
}

/** A form, if the value has every field of one with the right kind of value; otherwise null.
 * Fields added since forms were first stored may be missing: they take the form's starting
 * value. */
export function parseForm(value: unknown): FormState | null {
  if (!isObject(value)) return null;
  const form: Record<string, unknown> = {};
  for (const [key, valid] of Object.entries(FIELDS)) {
    if (!(key in value) && ADDED.has(key as keyof FormState)) {
      form[key] = DEFAULT_FORM[key as keyof FormState];
      continue;
    }
    if (!(key in value) || !valid(value[key])) return null;
    form[key] = value[key];
  }
  form.scope = upgradeScope(form.scope as Record<string, unknown>);
  form.baseline = upgradeBaseline(form.baseline as Record<string, unknown> | null);
  form.modelRef = upgradeModelRef(form.modelRef as Record<string, unknown> | null);
  form.saeRef = upgradeSaeRef(form.saeRef as Record<string, unknown> | null);
  form.predictions = upgradePredictions(form.predictions as Record<string, unknown> | null);
  return form as unknown as FormState;
}

/** An SAE stored before SAEs could be trained in the project was a published one. */
function upgradeSaeRef(ref: Record<string, unknown> | null): Record<string, unknown> | null {
  if (!ref || "source" in ref) return ref;
  return { ...ref, source: "hub", sha256: null };
}

/** A diagnostic stored before tuned lenses read the logit lens, with no lens. */
function upgradePredictions(settings: Record<string, unknown> | null): Record<string, unknown> | null {
  if (!settings || "lens" in settings) return settings;
  return { ...settings, lens: null };
}

/** A model stored before models had a source came from Hugging Face. */
function upgradeModelRef(ref: Record<string, unknown> | null): Record<string, unknown> | null {
  if (!ref || "source" in ref) return ref;
  const { id, revision, ...rest } = ref;
  return { id, source: "hub", revision, sha256: null, ...rest };
}

/** Fields of the form that a form stored by an earlier version doesn't have. A form stored before
 * steering had a direction steered along the mean difference, without continuations, and one
 * stored before chat templates read prompts as plain text. */
const ADDED = new Set<keyof FormState>([
  "cross",
  "gate",
  "atpMethod",
  "atpSteps",
  "metric",
  "klTarget",
  "cluster",
  "chatTemplate",
  "steerDirection",
  "steerFeature",
  "steerContinue",
  "steerContinuePrompts",
  "steerContinueTokens",
  "edgeCurve",
  "edgeFrozen",
  "edgeCounts",
  "edgePatch",
  "edgeSeed",
  "edgeDraws",
  "steerSaved",
  "probeLabels",
  "probeField",
  "probePrompts",
  "probeTrain",
  "probeSeed",
  "probeL2",
  "probeIterations",
  "probeControl",
  "dasDimensions",
  "dasTrain",
  "dasSeed",
  "dasSteps",
  "dasRate",
  "dasControl",
  "subspace",
  "readout",
  "readoutPosition",
  "acdcThreshold",
  "acdcRule",
]);

/** A sweep stored before it had every field: an every-feature sweep chose and reported its
 * features on every prompt. */
function upgradeScope(scope: Record<string, unknown>): Record<string, unknown> {
  if (scope.kind === "features" && !("choose_on" in scope)) return { ...scope, choose_on: null, seed: null };
  if (scope.kind === "site_sets" && !("singles" in scope && "controls" in scope)) return { singles: false, controls: null, ...scope };
  return scope;
}

/** Donors stored before they could be drawn by a field of the meta were drawn among every prompt. */
function upgradeBaseline(baseline: Record<string, unknown> | null): Record<string, unknown> | null {
  if (!baseline || baseline.kind !== "resample" || "group" in baseline) return baseline;
  return { ...baseline, group: null };
}

export function readStoredForm(projectPath: string): StoredForm | null {
  try {
    return parseStoredForm(globalThis.localStorage?.getItem(formStorageKey(projectPath)));
  } catch {
    return null; // storage blocked: nothing to restore
  }
}

export function writeStoredForm(projectPath: string, form: FormState, savedAt = Date.now()): void {
  try {
    globalThis.localStorage?.setItem(formStorageKey(projectPath), serializeForm(form, savedAt));
  } catch {
    // Storage full or blocked: the form still works, it just won't survive a reload.
  }
}

export function clearStoredForm(projectPath: string): void {
  try {
    globalThis.localStorage?.removeItem(formStorageKey(projectPath));
  } catch {
    // Storage blocked: there is nothing stored to clear.
  }
}

// -- the shape of a form -----------------------------------------------------------------------

type Check = (value: unknown) => boolean;

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

const isString: Check = (v) => typeof v === "string";
const isBoolean: Check = (v) => typeof v === "boolean";
function isNumber(v: unknown): v is number {
  return typeof v === "number" && Number.isFinite(v);
}
const oneOf = (...values: string[]): Check => (v) => typeof v === "string" && values.includes(v);
const orNull = (check: Check): Check => (v) => v === null || check(v);
const listOf = (check: Check): Check => (v) => Array.isArray(v) && v.every(check);
const optional = (check: Check): Check => (v) => v === undefined || v === null || check(v);

const STREAMS = ["resid_pre", "resid_mid", "resid_post", "attn_out", "mlp_out"];
const SIDES = oneOf("clean", "corrupt");

const isPosition: Check = (v) => {
  if (!isObject(v)) return false;
  if (v.kind === "all" || v.kind === "last") return true;
  if (v.kind === "index") return isNumber(v.index);
  if (v.kind === "label") return isString(v.label);
  return false;
};

const isSite: Check = (v) =>
  isObject(v) &&
  oneOf(...STREAMS, "head", "sae_feature", "q", "k", "v", "neuron")(v.kind) &&
  isNumber(v.layer) &&
  optional(isNumber)(v.head) &&
  optional(isNumber)(v.feature) &&
  optional(isNumber)(v.neuron) &&
  isPosition(v.position);

const isSiteSet: Check = (v) => isObject(v) && isString(v.label) && listOf(isSite)(v.sites) && isBoolean(v.complement);

const isRandomSets: Check = (v) => isObject(v) && isNumber(v.n) && isNumber(v.seed) && oneOf("layer", "model")(v.match);
const isDonorGroup: Check = (v) => isObject(v) && isString(v.field) && oneOf("same", "different")(v.match);
const isGate: Check = (v) => isObject(v) && orNull(isNumber)(v.min_correct) && orNull(isNumber)(v.min_gap) && (!("gap_direction" in v) || oneOf("absolute", "clean_higher", "corrupt_higher")(v.gap_direction));

const isScope: Check = (v) => {
  if (!isObject(v)) return false;
  switch (v.kind) {
    case "heads":
      return isPosition(v.position);
    case "layer_position":
      return oneOf(...STREAMS)(v.site) && oneOf("each", "labels")(v.positions);
    case "layer_components":
      return listOf(oneOf(...STREAMS))(v.components) && isPosition(v.position);
    case "sites":
      return listOf(isSite)(v.sites) && (!("report_on" in v) || orNull(listOf(isNumber))(v.report_on));
    case "features":
      // Stored before the held-out choice existed, it has neither field (see upgradeScope).
      return isPosition(v.position) && isNumber(v.top) &&
        (("choose_on" in v) ? orNull(isNumber)(v.choose_on) && orNull(isNumber)(v.seed) : !("seed" in v));
    case "site_sets":
      // Stored before sets had controls, it has neither field (see upgradeScope).
      return orNull(listOf(oneOf("head", "attn_out", "mlp_out", "q", "k", "v", "neuron")))(v.universe) && listOf(isSiteSet)(v.sets) &&
        (!("singles" in v) || isBoolean(v.singles)) && (!("controls" in v) || orNull(isRandomSets)(v.controls));
    case "head_inputs":
      return oneOf("q", "k", "v")(v.input) && isPosition(v.position);
    case "neurons":
      return listOf(isNumber)(v.layers) && isPosition(v.position);
    case "graph":
      return orNull(listOf(isNumber))(v.layers) && isBoolean(v.logits);
    case "edges":
      return listOf(isEdge)(v.edges);
    default:
      return false;
  }
};

const isDirectionRef: Check = (v) => isObject(v) && isString(v.name) && orNull(isString)(v.sha256);

const isBaseline: Check = (v) => {
  if (!isObject(v)) return false;
  if (v.kind === "zero") return true;
  if (v.kind === "mean") return SIDES(v.reference);
  // Stored before donors could be drawn by a field, it has no group (see upgradeBaseline).
  if (v.kind === "resample") return SIDES(v.pool) && isNumber(v.donors) && isNumber(v.seed) && (!("group" in v) || orNull(isDonorGroup)(v.group));
  if (v.kind === "scale") return isNumber(v.factor);
  if (v.kind === "projection") return isDirectionRef(v.direction) && orNull(SIDES)(v.reference);
  return false;
};

const isReadoutPosition: Check = (v) =>
  isObject(v) && (v.kind === "last" || (v.kind === "index" && isNumber(v.index)) || (v.kind === "label" && isString(v.label)));

const isReadout: Check = (v) =>
  isObject(v) &&
  ((v.kind === "neuron" && isNumber(v.layer) && isNumber(v.neuron)) ||
    (v.kind === "direction" && isDirectionRef(v.direction) && oneOf("resid_pre", "resid_mid", "resid_post", "attn_out", "mlp_out")(v.site) && isNumber(v.layer)) ||
    (v.kind === "sae_feature" && isNumber(v.feature)));

const isReceiver: Check = (v) =>
  isObject(v) &&
  (v.kind === "logits" ||
    (v.kind === "mlp" && isNumber(v.layer)) ||
    (v.kind === "head" && isNumber(v.layer) && isNumber(v.head) && oneOf("q", "k", "v")(v.input)));

const isSender: Check = (v) =>
  isObject(v) &&
  ((v.kind === "embed" && v.layer == null && v.head == null) ||
    (v.kind === "mlp" && isNumber(v.layer)) ||
    (v.kind === "head" && isNumber(v.layer) && isNumber(v.head)));

const isEdge: Check = (v) => isObject(v) && isSender(v.sender) && isReceiver(v.receiver);

const isLensRef: Check = (v) => isObject(v) && isString(v.name) && orNull(isString)(v.sha256);

const isPredictions: Check = (v) =>
  isObject(v) &&
  (v.method === "final_norm_logit_lens" || v.method === "tuned_lens") &&
  (!("lens" in v) || orNull(isLensRef)(v.lens)) &&
  isNumber(v.prompt_index) &&
  SIDES(v.which) &&
  isObject(v.position) &&
  (v.position.kind === "last" || (v.position.kind === "index" && isNumber(v.position.index))) &&
  isNumber(v.top_k);

const isSaeRef: Check = (v) =>
  isObject(v) &&
  isString(v.repo) &&
  isString(v.path) &&
  orNull(isString)(v.revision) &&
  (!("source" in v) || v.source === "hub" || v.source === "project") &&
  (!("sha256" in v) || orNull(isString)(v.sha256));

const isModelRef: Check = (v) =>
  isObject(v) && isString(v.id) && orNull(isString)(v.revision) && isString(v.dtype) && isString(v.device) && isBoolean(v.process_weights);

const isSavedDataset: Check = (v) => isObject(v) && isString(v.path) && orNull(isString)(v.sha256);

const isChatTemplate: Check = (v) =>
  isObject(v) &&
  orNull(isString)(v.system) &&
  (v.kind === "user_turn" || (v.kind === "assistant_prefix" && isString(v.user)));

/** Every field of the form and what it may hold. Adding a field to FormState without adding it
 * here is a type error, so a stored form always has every field. */
const FIELDS: { [K in keyof FormState]-?: Check } = {
  predictions: orNull(isPredictions),
  name: isString,
  nameEdited: isBoolean,
  kind: oneOf(
    "activation_patching",
    "ablation",
    "attribution_patching",
    "direct_logit_attribution",
    "path_patching",
    "steering",
    "edge_attribution",
    "acdc",
    "subspace_patching",
    "das",
    "probe",
  ),
  direction: oneOf("clean_to_corrupt", "corrupt_to_clean"),
  baseline: orNull(isBaseline),
  dlaPrompts: orNull(SIDES),
  steerApplyTo: orNull(SIDES),
  steerStrengths: isString,
  steerTrain: isNumber,
  steerSeed: isNumber,
  steerControl: isBoolean,
  steerDirection: oneOf("mean_difference", "sae_feature", "direction"),
  steerFeature: orNull(isNumber),
  steerContinue: isBoolean,
  steerContinuePrompts: isNumber,
  steerContinueTokens: isNumber,
  pathReceivers: listOf(isReceiver),
  pathFreezeMlps: isBoolean,
  atpMethod: oneOf("gradient", "integrated_gradients"),
  atpSteps: isNumber,
  edgeCurve: isBoolean,
  edgeFrozen: orNull(listOf(v => isObject(v) && isNumber(v.index) && isEdge(v.edge))),
  edgeCounts: isString,
  edgePatch: orNull(oneOf("chosen", "rest")),
  edgeSeed: isNumber,
  edgeDraws: isNumber,
  steerSaved: orNull(isDirectionRef),
  probeLabels: orNull(oneOf("side", "meta")),
  probeField: orNull(isString),
  probePrompts: oneOf("clean", "corrupt", "both"),
  probeTrain: isNumber,
  probeSeed: isNumber,
  probeL2: isNumber,
  probeIterations: isNumber,
  probeControl: isBoolean,
  dasDimensions: isNumber,
  dasTrain: isNumber,
  dasSeed: isNumber,
  dasSteps: isNumber,
  dasRate: isNumber,
  dasControl: isBoolean,
  subspace: orNull(isDirectionRef),
  readout: orNull(isReadout),
  readoutPosition: isReadoutPosition,
  acdcThreshold: isString,
  acdcRule: orNull(oneOf("toward_source", "either_way")),
  saeRef: orNull(isSaeRef),
  scope: isScope,
  metric: oneOf("logit_diff", "logprob_diff", "logprob", "prob", "prob_diff", "kl", "readout"),
  klTarget: orNull(SIDES),
  normalization: oneOf("dataset_gap", "prompt_gap"),
  bootstrap: isNumber,
  ci: isNumber,
  statSeed: isNumber,
  cluster: orNull(isString),
  cross: orNull(isString),
  gate: orNull(isGate),
  batchSize: isNumber,
  limit: orNull(isNumber),
  prependBos: isBoolean,
  chatTemplate: orNull(isChatTemplate),
  notes: isString,
  modelRef: orNull(isModelRef),
  savedDataset: orNull(isSavedDataset),
  draftId: orNull(isString),
};
