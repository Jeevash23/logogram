# Validation record

All measurements here were made on local devices. A second implementation provides a
cross-check on the calculation. Repeats by independent laboratories are still needed. This table states what each check actually covers.

| Method | Small offline checks | Real weights and limitations |
|---|---|---|
| Head patching | Induction toy, all eight heads against raw Transformers hooks, effect tolerance 0.0001 and exact preference-flip counts | GPT-2 IOI, three selected heads checked by [a separate script](../../scripts/check_ioi_heads.py). See [the replication guide](replicate-ioi.md). |
| Edge attribution and joint interventions | GPT-2, NeoX, Llama and Qwen2 tiny configurations, grouped keys and values, cached and streamed masks, identity mismatches | GPT-2 IOI pilot below. Separate raw-weight replay covers the two joint interventions and all-edge endpoint. Gradient ranking and random draws have no external replication here. |
| ACDC | Pruning, retained edges, deterministic replay and consistency against equivalent edge patches | No independent full-size ACDC comparison in this pilot. |
| Worker projects | Local queue partition and execution with the same model revision | Independent jobs. |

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
