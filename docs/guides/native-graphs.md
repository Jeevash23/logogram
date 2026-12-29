# Trace a cross-layer feature and check its effect

Start with a finished plain-text run, the pinned model cached as
safetensors and its original prompt file. In **Evidence → Graphs → Build a graph…**, choose the source run and a prompt. **Fit and trace** fits on other clean prompts and opens a
signed graph. It first shows what the answer adds up from, in logits, and warns
when reconstruction error is larger than the answer or the live model moved
the other way. **Inspect** takes you to the feature tested in the live model.
Follow its inputs or outputs, then use **Back one node** to return.

**Graphs** lists the saved results. Choose a **Transcoder checkpoint** to
trace another clean prompt with the same feature dictionary. The app
restores the fitting settings. Each successful job saves graph.json,
model.safetensors and description.json under a new folder in graphs/.
The JSON includes the selected prompt tokens, answer and distractor.
The checkpoint contains fitted parameters and hashes of individual fitting
texts. Treat both as sensitive when sharing private work.

## Choose a model and device

| Checkpoint family | Attention and residual structure |
|---|---|
| GPT-2 | Learned positions, scaled attention, LayerNorm and gelu_new |
| GPT-NeoX including Pythia | Partial rotary embeddings, fused per-head projections, GELU and parallel or sequential residuals |
| Llama including SmolLM2 | Rotary attention, RMSNorm and gated SiLU |
| Qwen2 including Qwen2.5 | Biased query, key and value projections with grouped keys and values |
| Qwen3 dense | Query and key normalization, including attention widths different from the residual width |

Use unquantized safetensors and the matching tokenizer.json. Scaled rotary
variants, sliding windows, mixtures of experts, chat formatting and
cross-attention are outside these kernels. Checkpoint family alone does
not establish compatibility. Use the [hardware checks](validation.md#model-family-and-device-checks)
before interpreting small effects. For Pythia-70M, compare runs made with
the same precision policy. Legacy float32 runs can differ by over 0.001 logits.

**Graph device** selects one CPU or CUDA device for fitting and tracing.
Choose the same device and seed for repeat fits. For cross-device comparisons
reload the same weights. A graph records the fitting and tracing devices
separately. The app starts at eight features per layer. Set 32 to match the
GPT-2 example below. The CLI defaults to 32 for compatibility.

## Reproduce the bundled IOI measurement

From a writable copy of the IOI example with its pinned model cached, run

```bash
spec=experiments/ioi-head-patching/spec.json
logogram cross-layer "$spec" --prompt 0 --active 2 --output graph.json --save-weights graph.safetensors
logogram cross-layer "$spec" --prompt 0 --active 2 --weights graph.safetensors --output replay.json
```

Use new filenames. Choose graph.json with **Open a graph file…** to inspect the
result locally. For the same calculation in Python call

```python
from pathlib import Path
import logogram as lg

spec = lg.load_spec(Path("experiments/ioi-head-patching/spec.json"))
project = lg.open_project(Path.cwd())
graph = lg.cross_layer_graph(
    spec, project, prompt=0, features=32, active=2, steps=100, seed=42,
    fit_pairs=31, weights=Path("graph.safetensors"),
)
print(graph["metadata"]["intervention"])
```

Prompts count from 0 in the app, the command line, Python and graph metadata.
Indices refer to file order up to the dataset limit. This is a separate
analysis of the selected clean prompt. It always scores the final answer
minus distractor logit, independently of the run's metric, intervention,
ranking or split. For a held-out study, fit on a separate dataset and use
the saved checkpoint with a different pinned spec. Check template and
semantic overlap yourself.

## How to interpret the graph

* The fit skips the chosen clean and corrupt texts and takes the first
  distinct eligible clean texts, at least two. It uses all their tokens
  including BOS when enabled. A reused checkpoint rejects exact clean
  matches by hash. Its model, revision, BOS choice and fitting settings
  must match. Training indices refer to the original fitting dataset.
* Each layer reads the original normalized MLP inputs. A linear encoder
  keeps the largest positive activations up to the chosen count. At the
  same position, each feature writes through one decoder per destination
  layer from its own layer onward. All layers train jointly with Adam,
  learning rate 0.003, up to 128 sampled tokens per update, and squared
  error after centering and rescaling each layer's MLP outputs.
* The reconstruction score is one minus the total squared MLP error divided
  by total squared deviation from the fitting means, pooled over the selected
  text. It can be negative or undefined. Inspect the error contributions
  even for a high score. The model can rely on a small omitted direction.
* For direct links we hold the observed attention patterns, normalization
  denominators and feature activations fixed. Embeddings include position.
  Separate nodes carry affine constants and each MLP reconstruction error.
  Incoming weights sum to the feature preactivation or the target logit
  difference. Failure by more than 0.002 times the larger of one and
  the absolute target stops the trace. This checks the accounting.
* The live check selects the active feature with largest absolute direct
  link to the output. It subtracts that feature's observed decoder vectors
  from the original model's MLP outputs at the selected position. Downstream
  attention, normalization and MLPs respond freely. The intervention can
  disagree in sign with the direct prediction. Neither establishes a
  semantic label or a complete circuit.

Use single-token choices. Dictionary fitting and public logits use float32.
Most forward passes also use float32. For the Pythia-70M layout (six NeoX
layers, width 512, eight heads and vocabulary 50304), stages use float64
weights, residuals, transfers and readout on CPU or CUDA. This approximately
doubles weight memory. Rotary tables and attention softmax use CPU float32
to match the reference and avoid cross-device rounding differences. Select
CPU on Apple silicon. New graph metadata records the activation precision
used during fitting and tracing separately. Older dictionaries used float32
model activations. Fitting a new dictionary can change the features.

On rotary
models the graph accumulates frozen paths and decomposes reconstruction
errors in float64 to reduce cancellation near zero residuals. For NeoX
parallel blocks the MLP reads the pre-attention residual. There is no
intermediate residual site there. Shared values expand only after per-head
intervention. Queries and keys are exposed at their linear projections,
before rotation or query and key normalization.
It is for small, exploratory dictionaries. Each fitting prompt is at most
128 tokens. Traces allow at most 32 tokens, 360 active slots across all
layers and twelve million dense decoder entries, with additional memory
and graph size checks. Reduce active features for longer prompts.
The native checkpoint format is logogram-clt-1. Imported third-party
graph JSON is view-only.

## Run one model across several workers

In **More → Distributed replay…** on a finished patching or ablation run, choose **Local stages** and a device for each
range of layers. Two CPU workers are selected initially. Use one distinct
GPU per stage when measuring GPU scaling. **Rows per microbatch** is optional.
Leave it empty for whole batches. With a batch of 32 rows and four rows
per microbatch, each stage handles eight slices. Once the first slice moves
to stage two, stage one can start on the second slice. Patches and captures
follow their original rows, including a shorter last slice. The whole graph builder loads all
model weights on one device, independently of this split. From the same
project you can also run

```bash
logogram pipeline experiments/ioi-head-patching/spec.json --devices cpu,cpu
logogram pipeline experiments/ioi-head-patching/spec.json --devices cpu,cuda:0
logogram pipeline experiments/ioi-head-patching/spec.json --devices cuda:0,cuda:1 --microbatch-size 4
logogram cross-layer experiments/ioi-head-patching/spec.json --features 8 --device cuda:0 --output gpu.json
```

Each worker loads its own contiguous range of layers. The first owns
embeddings, the last owns the readout. Tied embeddings may be present on
both. The coordinator sends activations, routes patches and collects reads
in layer order. A barrier between rounds keeps at most one request in
flight per worker. Host transfers, uneven stages and small slices may
reduce throughput. Compare the actual batch size with the microbatch size.
A single slice has no work to overlap. Smaller slices can affect rounding.

The run saves execution.microbatch_size in its spec when enabled. The
manifest records model.compute_dtype and model.pipeline, with start layer,
exclusive end and device. To reproduce a run, use the saved spec and stage
layout with the pipeline command. A pipeline always uses raw weights in float32
(Pythia-70M computes in float64), whatever the source run used, so its numbers can
differ from that run's. A replay from the app records its source run and these changes. Omitting the CLI option preserves the
saved schedule. The coordinator handles results on CPU.

In Python call

```python
result = lg.distributed_run(spec, project, devices=["cpu", "cpu"], microbatch_size=4)
```

All workers run on this machine and exchange data over pipes.
The backend supports two to sixteen workers up to the layer count, CPU,
indexed CUDA or MPS devices, plain prompts and
forward interventions. Gradients, SAE runs, auxiliary predictions, distributed
training and cross-layer fitting on multiple devices are unsupported.

See the [validation record](validation.md) for the measured errors and
[the circuit guide](frozen-circuits.md) for joint head and edge interventions.
