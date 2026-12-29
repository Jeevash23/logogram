# From attribution to a circuit test

A high gradient score can point to an important connection even when the selected
edges together have no path from embeddings to logits. Separate the selection
question from the intervention and write down what would count as success.

## 1. Inspect the graph

Run edge attribution (EAP or integrated gradients) or ACDC. Results shows a
component graph and per-edge estimates. Export the listed graph as JSON from
Results to inspect it again. After verification, **Export frozen edges (JSON)** isolates just the tested connections. The interchange view includes component and input
IDs, the model and dataset references, metric and reported weights. It omits
prompt text. Run identifiers and model names may still be sensitive. The
complete edge table stays with the experiment in `edges.parquet`.

In **Evidence → Research notes → Open an attribution graph**, open a Logogram
export or Circuit Tracer graph JSON. Search by ID or description, filter by
token and follow incoming or outgoing signed links. Check the scan, token,
feature type, error nodes and supplied transcoder list. The reader accepts
schema 1 or legacy files with the same fields, up to 16 MiB, 20,000 nodes and
120,000 links. It closes when you leave the view. No imported code runs.
Imported feature graphs are read-only hypotheses. The interventions below use
a native Logogram run. Use the [native graph builder](native-graphs.md) to fit
a cross-layer transcoder and test a decoder subtraction on GPT-2.

In Features, a matching GPT-2 small residual SAE can copy a Neuronpedia URL.
Logogram checks the model and SAE revisions, hook, width, layer and feature ID.
Opening the copied URL in a browser contacts the external service.

## 2. Choose the measurement before seeing the new outcomes

* On a completed graph choose **Test frozen circuit**. On a head sweep choose
  **Test on fresh prompts** and select the joint check. Freeze 1–200 listed,
  finite candidates by absolute effect or choose specific IDs. ACDC candidates
  are restricted to retained edges. Use the entire retained set for a claim
  about that circuit. A smaller selection tests only its subset.
* Record the expected direction, threshold, sample size, control comparison and
  stopping rule before running. The baseline gate checks task performance.
  Passing the gate by itself says nothing about the circuit.
* Choose a separate dataset. Exact reuse of clean or corrupt text is rejected.
  To hold out templates require distinct `meta.template` labels on every pair
  across the two samples. Labels cannot detect paraphrases. Record prior
  exposure. Reusing selection prompts gives an exploratory result.
* For heads the joint patch, each head alone and layer-matched random sets use
  the original positions. For edges use 1–16 size-matched random sets. This
  control matches count only. It may differ in connectedness and layer mix.

From inside a project, replace RUN with a discovery run ID.

```bash
logogram verify RUN --circuit --top 32 --patch rest --draws 4 --seed 42 --dataset validation.jsonl --require-new-templates
```

To select individual sites repeat `--index`. In Python use
`lg.verify_run(run, circuit=True, indices=[8, 34], draws=4, seed=42, dataset="validation.jsonl")`.
Head circuits use the default patch mode. Spec 7 saves edge endpoints and indices.
Older curves upgrade with `frozen` set to null and still rank on their own prompts.

## 3. Interpret the result

**Chosen** injects source values only along the frozen connections. Downstream
computations can still use other edges. **Rest** injects source values on all
other in-scope edges and allows the frozen set to carry the receiver's
computation. Only a whole graph replaces every alternative route. With
corrupt-to-clean patching, chosen tests disruption and rest tests how much
clean behavior survives. The faithfulness scale runs from zero for no edges
selected to one for every edge selected. Values outside that range are possible.

Read the actual joint intervention beside the random draws, raw metrics, gap,
intervals and the all-edge reconstruction error. A disconnected frozen set on a
whole graph triggers a warning. Connectivity is necessary for carrying an input
through that set alone and does not guarantee sufficient behavior. The new
gradient colors cannot change which edges were patched. In Python,
`run.curve()["frozen_indices"]` identifies the frozen series stored under
`strongest`. Its `per_prompt` table contains raw metrics. Prompt intervals
condition on the selected edges and control draws. They omit selection uncertainty.

## 4. Share or divide the work

```bash
logogram bundle RUN --output measurements.zip
logogram bundle RUN --output replication.zip --include-inputs
logogram queue split batch --workers 2
logogram queue run --project batch/worker-01
```

The default archive contains only numerical site summaries and method metadata.
It is view-only and even numerical information can be sensitive. The input option
adds a project with the verified prompt snapshot, spec, notes, per-prompt
measurements, dependency versions and result files. Inspect before sharing.
Verify SHA256SUMS inside the extracted directory. Open its project folder to view
History. Supply the pinned weights, separate discovery runs, trained assets or
directions for reruns. In Python use `lg.bundle_run(run, "replication.zip", include_inputs=True)`.

Splitting distributes waiting experiments round-robin across new projects, leaves
the source queue unchanged and records assignments and hashes in assignment.json.
Each project contains prompt text. Copy the entire worker directory including
hidden files only to approved workers. Run each worker once and collect its
projects separately. The split command performs no transfer, remote launch,
result merge or single-model sharding. Published models and SAEs need full
commit hashes. Local models must already be available by hash on each worker.
Project SAEs, directions and trained lenses need the original project.

See the [validation record](validation.md) for a measured example and its limitations.
