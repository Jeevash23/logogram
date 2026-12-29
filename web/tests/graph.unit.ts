import { expect, test } from "@playwright/test";
import { parseGraph, featureURL } from "../src/lib/attributionGraph";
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
