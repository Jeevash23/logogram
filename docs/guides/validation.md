# Validation record

All measurements here were made on local devices. A second implementation provides a
cross-check on the calculation. Repeats by independent laboratories are still needed. This table states what each check actually covers.

| Method | Small offline checks | Real weights and limitations |
|---|---|---|
| Head patching | Induction toy, all eight heads against raw Transformers hooks, effect tolerance 0.0001 and exact preference-flip counts | GPT-2 IOI, three selected heads checked by [a separate script](../../scripts/check_ioi_heads.py). See [the replication guide](replicate-ioi.md). |
| Edge attribution and joint interventions | GPT-2, NeoX, Llama and Qwen2 tiny configurations, grouped keys and values, cached and streamed masks, identity mismatches | GPT-2 IOI pilot below. Separate raw-weight replay covers the two joint interventions and all-edge endpoint. Gradient ranking and random draws have no external replication here. |
| ACDC | Pruning, retained edges, deterministic replay and consistency against equivalent edge patches | No independent full-size ACDC comparison in this pilot. |
| Graph interchange | Local import, bad input rejection, keyboard controls and component graph round trip | Imported feature graphs are read-only. No validation of a transcoder's learned function. |
| Worker projects | Local queue partition and execution with the same model revision | Independent jobs. For one model split across workers see the pipeline tests below. |
| Native graph | Triangular writes, no future positions, additive closure, exact replay and held-out text checks | GPT-2 IOI. Replayed 16 live interventions with stock hooks. One template. |
| Pipeline | Tiny GPT-2, NeoX, Llama, Qwen2 and Qwen3 logits, restoration and patching | CPU and CUDA workers on one machine. Timing across several CUDA devices is untested. |

## Pipeline precision and speed

### Pythia-70M precision

On the pinned checkpoint below, the revised CPU/CPU and CPU/CUDA pipelines
each matched stock Transformers eager CPU with float64 weights exactly
at the public float32 output on the selected pair. This covered both
full final-position vocabulary vectors, the patched vector, the held-out
graph margin and the live decoder margin. The 0.001 absolute tolerance
is unchanged. For comparison the same new CPU/CUDA outputs differed from
stock **float32** by up to 0.002930 baseline, 0.001343 patch and 0.001099
graph margin. These comparisons exceed tolerance across precision policies.
The validation script reports both and gates the matched-precision errors.
Re-fit or explicitly reuse a dictionary when comparing runs.

### One-host timing pilot

| Model and transport | Reference | Rows / slice | Reference rows/s | Serial rows/s | Overlap rows/s | Largest logit error |
|---|---|---:|---:|---:|---:|---:|
| Pythia-70M local pipes | CUDA | 9 / 4 | 180.22 | 71.53 | 94.71 | 0 |

The first stage ran on CPU and the second on CUDA. The split was slower than one
CUDA device, with or without overlapping slices. Each rate is the median of
three warmed patched forwards under varying concurrent load, including
transport. Error covers all clean, corrupt and patched final logits for
both schedules. Rows cycle through aligned name pairs and can repeat.
The short test checks scheduling and correctness. It cannot predict throughput
on other systems.

## Model family and device checks

The [native graph guide](native-graphs.md) lists supported configurations.
Run the following from the repository root in the environment with the
pinned safetensors and tokenizer cached. Each family gets a fresh project.
The script writes measurements and exits unsuccessfully on a mismatch
with the reference at the same precision. The original table below preserves
the earlier float32 results for comparison.

```bash
python scripts/check_families.py gpt2 runs --device cuda:0
python scripts/check_families.py pythia runs --device cuda:0
python scripts/check_families.py pythia cpu-runs --device cpu
python scripts/check_families.py qwen2 runs --device cuda:0
python scripts/check_families.py qwen3 runs --device cuda:0
python scripts/check_families.py llama runs --device cuda:0 --graph-device cpu
```

The original float32 checks used one clean and corrupt pair per model, selected
with that tokenizer, and seven other clean prompts for fitting. The graph
uses eight features per layer, one active, 40 updates and seed 42. Both
pipeline stages run in float32, the first on CPU and the second on CUDA.
Stock Transformers on CPU provides all final logits for the two baselines
and a single last-position MLP intervention at the first layer of stage two.
A second check recomputes the selected feature on that reference model
and subtracts its writes with MLP hooks. For this check the comparison
uses the answer margin. Errors below are absolute upper bounds rounded up.

| Model | Graph device | Baseline logits | Patched logits | Live decoder margin | Seconds |
|---|---|---:|---:|---:|---:|
| GPT-2 small | CUDA | 0.000123 | 0.000100 | 0.000023 | 14.0 |
| Pythia-70M | CUDA | **0.004029** | **0.002930** | 0.000245 | 16.0 |
| Qwen2.5-0.5B | CUDA | 0.000019 | 0.000029 | 0.000011 | 34.1 |
| Qwen3-0.6B-Base | CUDA | 0.000017 | 0.000021 | 0.000018 | 40.7 |
| SmolLM2-1.7B | CPU | 0.000021 | 0.000022 | 0.000001 | 138.2 |

The 0.001 absolute logit tolerance applies to every check. Pythia-70M
failed on the full vocabulary. A separate Pythia-70M run with both stages
on CPU passed narrowly, with 0.000977 baseline and 0.000855 patched error
in 39.2 seconds. This CPU run fitted a separate dictionary. A shared seed
does not align random draws between CPU and CUDA. Reuse a checkpoint
to compare the same features. Retain the device layout, repeat on the
same hardware and avoid conclusions based on small cross-device changes.
All four CUDA runs reproduced the same graph nodes and links when reloaded
on the GPU. One example per model tests compatibility only. A graph can
pass numerical checks and disagree with the live effect. In the SmolLM2
example, the direct prediction was +2.495 and the observed change was
−3.673 logits. Runtimes include setup and reference evaluation under
varying load. They cannot establish relative throughput.

## Native graph and interventions

Follow the [native graph guide](native-graphs.md) to fit the prompt-1 IOI
checkpoint with two active features. In a CPU float32 run the 31 other
prompts supplied 465 tokens. Reopening the checkpoint reproduced all 557
nodes and 51,274 links byte for byte. Fitting and replay together took
20.3 seconds and peaked at 1.4 GB. The largest absolute discrepancy in
summing incoming links was 0.000052.

The held-out prompt favored Kelly over Chris by 1.409 logits. The pooled
MLP reconstruction score was 0.9923, yet the error nodes contributed
+2.514 logits. Subtracting the decoder writes of L1 F19 T2 predicted a
direct change of −0.698 logits. The actual change was +2.437.

From the repository root run the following with the native checkpoint
path in place of graph.safetensors.

```bash
python scripts/check_cross_layer.py graph.safetensors
```

The first script generates 16 new IOI prompts with seed 457 on the
reached template. For each it selects a fresh strongest direct feature,
recomputes its activation on the original Transformers model, then uses
MLP hooks to subtract the decoder writes. The maximum discrepancy between
the two implementations on the clean or patched margin was 0.000031
logits against a 0.001 tolerance. The comparison loop took 79.4 seconds.
The frozen graph predicted the direction of the live change in 11 of 16
cases. This is a single-template exploratory test with no independent
laboratory replication.

## Five public task probes

Run `python scripts/benchmark_pipeline.py rows` with cached GPT-2 weights.
In rows/ supply Hugging Face datasets-server JSON responses from mib-bench
at offset 0, length 64. Use validation and default unless specified.
Save ioi as mib-validation.json, arithmetic_addition and arithmetic_subtraction
as their dataset names followed by -validation.json, copycolors_mcqa
(config 2_answer_choices) as copycolors_mcqa-validation.json and ravel
(split val) as ravel-val.json. Also supply ravel-val-N.json for offsets
64, 164, 264, 364, 464, 564, 664 and 764, length 100.

Compare the first 12 eligible pairs per task. Require distinct single-token
choices and aligned prompt lengths. Change S2 for IOI, the first operand's
ones place for arithmetic and answer position for CopyColors. RAVEL changes
the entity and template while retaining the attribute type. Its stringent
filters skipped 493 rows before reaching 12. These small selected samples
do not estimate overall model accuracy or provide official MIB scores.

| Task | Positive clean margin | Mean clean minus corrupt margin | Maximum discrepancy | MLP recovery |
|---|---:|---:|---:|---:|
| IOI | 12/12 | +6.555 | 0.000039 | −0.0122 |
| Addition | 7/12 | +0.725 | 0.000077 | withheld |
| Subtraction | 8/12 | −0.210 | 0.000046 | withheld |
| CopyColors | 5/12 | −0.045 | 0.000031 | withheld |
| RAVEL | 7/12 | +1.310 | 0.000046 | withheld |

Discrepancies are upper bounds in logits, rounded up. The two-stage
pipeline took 14.3 seconds including startup. A separate Transformers
forward pass checked clean and corrupt margins and the change after copying
the clean layer-8 MLP output at the last position into the corrupt prompt.
All 60 pairs passed the 0.001 tolerance and final-residual restoration
control. Normalized recovery requires a clean preference rate of at least
60% and a mean signed gap of at least 0.5 logits. The output retains
individual margins, filter counts and hashes even when the gate fails.

## Public IOI circuit pilot

Use the Hugging Face datasets-server rows response for dataset `mib-bench/ioi`,
config `default`, offset 0, length 64, once each for splits `train` and
`validation`. Save the JSON locally as train.json and validation.json.
The script expects GPT-2 weights at the revision in the bundled IOI example
already in the local cache. From the repository root with its environment active,

```bash
python scripts/mib_ioi.py train.json validation.json runs --compare
python scripts/check_mib_circuit.py runs/mib-ioi
python -m pytest tests/test_toys.py::test_induction_heads_against_raw_transformers
```

The pilot uses the S2 name flip. Sort the combined template IDs, reserve alternating
IDs for validation and take the first 16 eligible pairs from each split. Four
discovery templates and five validation templates share no IDs. Exact clean and
corrupt text is disjoint. These are public data and a small descriptive pilot.
No private evaluation split or official MIB ranking is involved.

Rank 32,491 edges by absolute first-order effect on discovery prompts and freeze
32. With corrupt-to-clean intervention the clean mean validation answer advantage
was 2.928 logits and the corrupt mean was −2.640. Four size-matched random sets
use seed 42. Intervals use 256 prompt bootstrap samples. That is far too few
for individual Holm-adjusted edge claims. Random sets are descriptive controls.

| Intervention | Fraction of the gap | 95% interval | Random mean |
|---|---:|---:|---:|
| Replace all other edges with corrupt values, fraction preserved | 0.0000 | approximately 0 to 0 | 0.0000 |
| Replace only the selected edges, fraction disrupted | 0.9410 | 0.8831 to 0.9939 | 0.0023 |

No frozen edge starts at the embeddings. The set cannot carry the input to the
logits on its own. Corrupting those same edges disrupted most of the measured
behavior. This second question was explored after seeing the first result, on the
same prompts. It needs a new sample for confirmation.

The initial CPU float32 run took 33.6 seconds for discovery, 46.0 seconds to
replace the other edges and 41.7 seconds to replace the chosen edges. A separate
raw PyTorch replay took 23.4 seconds with 1.7 GB peak process-group memory.
It recomputed all 16 paired outcomes under both interventions from the original
weights. The maximum joint logit-gap difference was 0.000030 against a 0.001
tolerance. Timings depend on hardware and concurrent work.

For the reasoning behind each intervention see [the circuit guide](frozen-circuits.md).

## Pythia-410M head confirmation

Run `python scripts/confirm_ioi.py --model pythia-410m --parent runs` with
the pinned snapshot cached. The initial attempt failed alignment and
single-token checks because some names split. The script now filters the
generator vocabulary using the selected tokenizer. It keeps the same gates,
seeds and templates, with different words from GPT-2. Compare each model to
its own controls.

On 32 discovery pairs Pythia preferred the answer on 31 clean prompts and
the mean clean minus corrupt gap was 8.12 logits. Its three highest absolute
gradient estimates were L19 H15, L11 H4 and L16 H0. On 32 new pairs, all three
individual patches had the predicted sign and Holm-adjusted p below 0.001
within each corruption. Patching the three together showed a different pattern.

| Corruption | Joint recovery | 95% interval | Eight layer-matched sets, mean |
|---|---:|---:|---:|
| Flip the repeated name | 0.7823 | 0.7054 to 0.8585 | 0.0118 |
| Replace all three names (ABC) | 0.0236 | −0.0637 to 0.1245 | 0.0133 |

The second test shares the clean prompts with the first. Its interval spans
zero. These results support a joint effect specific to the first corruption
and give no basis for calling the three heads a general IOI circuit. The
five CPU float32 experiments took 362 seconds in total. The complete process
peaked at 5.7 GB. This run has no independent implementation check.
