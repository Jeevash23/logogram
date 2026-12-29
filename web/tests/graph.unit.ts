import { expect, test } from "@playwright/test";
import { answerParts, graphCautions, parseGraph, featureURL } from "../src/lib/attributionGraph";
import type { ModelInfo, SAEInfo } from "../src/api/types";

const graph = {
  metadata: { slug: "test", scan: "clt", prompt_tokens: ["a","b"], transcoder_list: ["one"] },
  nodes: [
    {node_id:"2_11_0", layer:"2", ctx_idx:0, feature_type:"cross layer transcoder",activation:2},
    {node_id:"0_3_1", layer:"3", ctx_idx:1, feature_type:"mlp reconstruction error"},
  ],
  links: [{source:"2_11_0", target:"0_3_1", weight:-2.5}],
};

test("attribution graph retains error nodes, edge direction, signs and metadata", () => {
  expect(parseGraph(JSON.stringify(graph))).toEqual(graph);
  for (const changed of [
    {nodes:[graph.nodes[0],graph.nodes[0]]},
    {links:[{...graph.links[0],weight:"2"}]},
    {links:[{...graph.links[0],target:"missing"}]},
    {nodes:[{...graph.nodes[0],ctx_idx:4}]},
    {metadata:{...graph.metadata,schema_version:2}},
  ]) expect(() => parseGraph(JSON.stringify({...graph,...changed}))).toThrow();
});

test("feature reference refuses the wrong model, weights, site and index", () => {
  const model = {id:"openai-community/gpt2",revision:"607a30d783dfa663caf39e06633721c8d4cfcd7e",n_layers:12} as ModelInfo;
  const sae = {source:"hub",repo:"jbloom/GPT2-Small-SAEs-Reformatted",path:"blocks.8.hook_resid_pre",site:"resid_pre",layer:8,
    revision:"57d08a4fd333fbf18caf3fbea63ceeb88e2f50d9",d_sae:24576} as SAEInfo;
  expect(featureURL(model,sae,11981)).toBe("https://www.neuronpedia.org/gpt2-small/8-res-jb/11981");
  expect(featureURL({...model,id:"local"},sae,2)).toBeNull();
  expect(featureURL(model,{...sae,layer:6},2)).toBeNull();
  expect(featureURL(model,{...sae,revision:null},2)).toBeNull();
  expect(featureURL(model,sae,24576)).toBeNull();
});

test("native graph metadata requires a real intervention target and finite measurements", () => {
  const intervention = { node: "2_11_0", direct_prediction: -1, observed_delta: 2, patched_logit_gap: 3 };
  const metadata = { ...graph.metadata, scan: "logogram-clt", active_nodes: 1, training_tokens: 80,
    answer: "A", distractor: "B", logit_gap: 1, max_reconstruction_error: 0, error_contribution: 2,
    reconstruction_score: -1, transcoder_sha256: "a".repeat(64), intervention };
  const read = (change: object) => parseGraph(JSON.stringify({ ...graph, metadata: { ...metadata, ...change } }));
  expect(read({}).metadata.intervention).toEqual(intervention);
  for (const change of [{ intervention: { ...intervention, node: "missing" } }, {error_contribution: null},
    { fit_dataset_sha256: {} }, { logit_gap: "1" }]) expect(() => read(change)).toThrow();
});

test("a graph says what its answer is made of, and when it doesn't explain it", () => {
  const nodes = [
    { node_id: "f", layer: "0", ctx_idx: 0, feature_type: "cross-layer transcoder" },
    { node_id: "t", layer: "input", ctx_idx: 0, feature_type: "embedding + position" },
    { node_id: "b", layer: "constant", ctx_idx: 0, feature_type: "affine biases" },
    { node_id: "e", layer: "0", ctx_idx: 0, feature_type: "MLP reconstruction error" },
    { node_id: "y", layer: "logits", ctx_idx: 1, feature_type: "logit difference", is_target_logit: true },
  ];
  const links = [["f", -3], ["t", 1], ["b", -0.25], ["e", 3.5]].map(([source, weight]) => ({ source: source as string, target: "y", weight: weight as number }));
  const metadata = { ...graph.metadata, scan: "logogram-clt", logit_gap: 1.25, error_contribution: 3.5, intervention: null };
  // A link between two other nodes is no part of the answer.
  const parts = answerParts({ metadata, nodes, links: [...links, { source: "t", target: "f", weight: 9 }] });
  expect(parts).toEqual({ features: -3, embeddings: 1, biases: -0.25, error: 3.5 });
  expect(Object.values(parts).reduce((a, b) => a + b)).toBeCloseTo(metadata.logit_gap);

  const titles = (change: object) => graphCautions({ ...metadata, ...change }).map((c) => c.title);
  expect(titles({})).toEqual(["The features do not explain this answer"]);
  expect(graphCautions(metadata)[0].detail).toContain("+3.500 logits, 2.8 times the size of the answer. The cutoff is 1.0.");
  expect(titles({ error_contribution: -1.2 })).toEqual([]);
  const check = { node: "f", direct_prediction: 0.5, observed_delta: -1.5, patched_logit_gap: 0 };
  expect(titles({ error_contribution: 0.1, intervention: check })).toEqual(["The live model moved the other way"]);
  expect(titles({ error_contribution: 0.1, intervention: { ...check, observed_delta: 0.4 } })).toEqual([]);
});
