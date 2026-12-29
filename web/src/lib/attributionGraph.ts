import type { ModelInfo, SAEInfo, SiteResult, Spec } from "../api/types";
import { num, signed } from "./format";
import { ERROR_OVER_ANSWER } from "./thresholds";

export const GRAPH_BYTES = 16 * 1024 * 1024;
export type GraphNode = {
  node_id: string; layer: string; ctx_idx: number; feature_type: string;
  is_target_logit?: boolean; clerp?: string; activation?: number | null; preactivation?: number; influence?: number | null;
};
type Link = { source: string; target: string; input?: string; weight: number };
export type GraphData = {
  metadata: { slug: string; scan: string; prompt_tokens: string[]; transcoder_list?: string[]; model?: string; revision?: string | null; dataset_sha256?: string | null; method?: string; direction?: string; schema_version?: number;
    answer?: string; distractor?: string; logit_gap?: number; reconstruction_score?: number | null;
    error_contribution?: number; max_reconstruction_error?: number; transcoder_sha256?: string; fit_dataset_sha256?: string;
    architecture?: string; block_structure?: string; fit_device?: string; device?: string; accumulation?: string;
    training_tokens?: number; active_nodes?: number; settings?: { prompt?: number };
    intervention?: { node: string; direct_prediction: number; observed_delta: number; patched_logit_gap: number } | null;
  };
  nodes: GraphNode[];
  links: Link[];
};

const string = (v: unknown, limit = 1024) => typeof v === "string" && v.length <= limit;

/** Structural validation only. Never interpret graph text as HTML, paths or URLs. */
export function parseGraph(text: string): GraphData {
  if (text.length > GRAPH_BYTES) throw Error("Use a JSON graph up to 16 MiB.");
  let graph: GraphData;
  try { graph = JSON.parse(text); } catch { throw Error("Choose a Circuit Tracer graph JSON file."); }
  const m = graph?.metadata;
  if (!m || !string(m.slug) || !string(m.scan) || !Array.isArray(m.prompt_tokens) ||
    !m.prompt_tokens.every(t => string(t, 16384)) ||
    [m.model, m.revision, m.architecture, m.block_structure, m.fit_device, m.device, m.accumulation, m.dataset_sha256, m.fit_dataset_sha256, m.transcoder_sha256, m.method, m.direction].some(v => v != null && !string(v)) ||
    (m.transcoder_list != null && (!Array.isArray(m.transcoder_list) || !m.transcoder_list.every(t => string(t)))) ||
    (m.schema_version != null && m.schema_version !== 1)) throw Error("Missing or unsupported graph metadata. Use schema version 1.");
  if (!Array.isArray(graph.nodes) || !graph.nodes.length || graph.nodes.length > 20000 ||
      !Array.isArray(graph.links) || graph.links.length > 120000) throw Error("Use 1–20,000 nodes and up to 120,000 links.");
  const ids = new Set<string>();
  for (const n of graph.nodes) {
    if (!n || !string(n.node_id, 256) || !n.node_id || ids.has(n.node_id) || !string(n.layer, 64) ||
        !string(n.feature_type, 128) || !Number.isSafeInteger(n.ctx_idx) ||
        (n.ctx_idx === -1 ? m.scan !== "logogram-components" : n.ctx_idx < 0 || n.ctx_idx >= m.prompt_tokens.length) ||
        (n.clerp != null && !string(n.clerp, 65536)) ||
        [n.activation, n.preactivation, n.influence].some(v => v != null && !Number.isFinite(v))) {
      throw Error("Check node IDs, positions and values. Every node needs a unique ID and valid token position.");
    }
    ids.add(n.node_id);
  }
  for (const link of graph.links) {
    if (!link || (link.input != null && !string(link.input,64)) || !ids.has(link.source) || !ids.has(link.target) || !Number.isFinite(link.weight)) {
      throw Error("Every link needs known endpoints and a finite weight.");
    }
  }
  if (m.scan === "logogram-clt") {
    const probe = m.intervention;
    if (![m.answer, m.distractor, m.transcoder_sha256].every(v => string(v)) ||
        ![m.logit_gap, m.error_contribution, m.max_reconstruction_error, m.training_tokens, m.active_nodes].every(Number.isFinite) ||
        (m.reconstruction_score != null && !Number.isFinite(m.reconstruction_score)) ||
        (probe != null && (!ids.has(probe.node) ||
        ![probe.direct_prediction, probe.observed_delta, probe.patched_logit_gap].every(Number.isFinite)))) {
      throw Error("Missing or inconsistent cross-layer measurements.");
    }
  }
  return graph;
}

/** What each kind of node contributes to a cross-layer graph's answer, in logits. The links into the
 * answer add up to its logit difference, so these do. */
export function answerParts(graph: GraphData): { features: number; embeddings: number; biases: number; error: number } {
  const target = graph.nodes.find((n) => n.is_target_logit)?.node_id;
  const kind = new Map(graph.nodes.map((n) => [n.node_id, n.feature_type]));
  const sum = (type: string) =>
    graph.links.reduce((total, e) => (e.target === target && kind.get(e.source) === type ? total + e.weight : total), 0);
  return {
    features: sum("cross-layer transcoder"),
    embeddings: sum("embedding + position"),
    biases: sum("affine biases"),
    error: sum("MLP reconstruction error"),
  };
}

/** Why a cross-layer graph shouldn't be read as an explanation of its answer, most serious first:
 * its error outweighs the answer, or the live model moved the other way than it predicts. */
export function graphCautions(m: GraphData["metadata"]): { title: string; detail: string }[] {
  const out: { title: string; detail: string }[] = [];
  const answer = Math.abs(m.logit_gap ?? 0);
  const error = m.error_contribution ?? 0;
  if (Math.abs(error) > ERROR_OVER_ANSWER * answer) {
    const times = answer > 0 ? `${num(Math.abs(error) / answer, 1)} times the size of the answer` : "where the answer is 0";
    out.push({
      title: "The features do not explain this answer",
      detail: `Reconstruction error contributes ${signed(error, 3)} logits, ${times}. The cutoff is ${num(ERROR_OVER_ANSWER, 1)}. Above it, what the transcoder missed outweighs what the graph is about.`,
    });
  }
  const check = m.intervention;
  if (check && check.direct_prediction * check.observed_delta < 0) {
    out.push({
      title: "The live model moved the other way",
      detail: `Without ${check.node}, the graph predicts a change of ${signed(check.direct_prediction, 3)} logits. The model changed by ${signed(check.observed_delta, 3)}. The graph holds attention patterns and normalization scales fixed, and the live model recomputes them.`,
    });
  }
  return out;
}

/** A compact, prompt-free interchange view of the reported component edges. */
export function componentGraph(spec: Spec, sites: SiteResult[], id: string, group = 1) {
  const nodes = new Map<string, GraphNode>();
  const node = (kind: string, layer?: number | null, head?: number | null) => {
    const key = kind === "head" ? `L${layer} H${head}` : kind === "mlp" ? `L${layer} MLP` : kind;
    nodes.set(key, { node_id: key, layer: layer == null ? kind : String(layer), feature_type: kind, ctx_idx: -1 });
    return key;
  };
  const links = sites.flatMap(site => {
    if (!site.edge || site.effect.mean == null) return [];
    const { sender: a, receiver: b } = site.edge;
    const shared = b.kind === "head" && b.input !== "q" && group > 1;
    const target = shared && b.kind === "head" ? node("shared K/V " + b.layer + "." + b.head, b.layer) :
      b.kind === "logits" ? node("logits") : node(b.kind, b.layer, b.kind === "head" ? b.head : null);
    return [{ source: node(a.kind, a.layer, a.head), target, weight: site.effect.mean,
      input: b.kind === "head" ? b.input : b.kind, index: site.index, edge: site.edge, interval: site.effect }];
  });
  return { metadata: { slug: id, scan: "logogram-components", model: spec.model.id, revision: spec.model.revision,
    model_sha256: spec.model.sha256, dataset_sha256: spec.dataset.sha256, method: spec.experiment.kind,
    direction: "direction" in spec.experiment ? spec.experiment.direction : undefined,
    curve: spec.experiment.kind === "edge_attribution" ? spec.experiment.curve : undefined,
    metric: spec.metric, prompt_tokens: [], schema_version: 1, listed_only: true }, nodes: [...nodes.values()], links };
}

export function featureURL(model: ModelInfo | null | undefined, sae: SAEInfo, feature: number): string | null {
  if (!model || model.source === "local" || !["gpt2", "openai-community/gpt2"].includes(model.id) ||
      model.revision !== "607a30d783dfa663caf39e06633721c8d4cfcd7e" || model.n_layers !== 12 ||
      sae.source !== "hub" || sae.repo !== "jbloom/GPT2-Small-SAEs-Reformatted" ||
      sae.revision !== "57d08a4fd333fbf18caf3fbea63ceeb88e2f50d9" ||
      !Number.isInteger(sae.layer) || sae.layer < 0 || sae.layer > 11 || sae.site !== "resid_pre" ||
      sae.path !== `blocks.${sae.layer}.hook_resid_pre` || sae.d_sae !== 24576 || sae.transcoder ||
      !Number.isInteger(feature) || feature < 0 || feature >= sae.d_sae) return null;
  return `https://www.neuronpedia.org/gpt2-small/${sae.layer}-res-jb/${feature}`;
}
