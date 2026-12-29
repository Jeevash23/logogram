# Replicate IOI on GPT-2

In *When Mary and John went to the store, John gave a drink to*, GPT-2 small says *Mary*. Wang et
al. (2022, *Interpretability in the Wild*) traced the heads that do it: induction and
duplicate-token heads notice that *John* repeats, S-inhibition heads pass that on, and name mover
heads copy the other name, *Mary*, to the output, while negative name movers push against it.
This guide reproduces the core of their evidence with the bundled IOI example.

## 1. Run the example

Open the IOI example (the first screen, **All projects**, or `lg.open_example("ioi-gpt2")` from
Python), and run its experiment: patch each head's output from the clean prompt into the corrupt
prompt, at every position, measured by the logit difference. [Getting started](../getting-started.md)
walks through it.

**Check the baseline first.** On the example's 32 prompts, GPT-2 small's clean logit difference
is about 2.9 (Wang et al. report 3.56 on their own prompts), and 29 of the 32 clean prompts
prefer the answer.

## 2. Read the heads against the paper

On GPT-2 small at revision `607a30d`, the strongest effects are:

| Head | Effect | Role in Wang et al. |
|---|---|---|
| 5.5 | 0.33 | induction head |
| 8.6 | 0.30 | S-inhibition head |
| 8.10 | 0.25 | S-inhibition head |
| 7.9 | 0.21 | S-inhibition head |
| 9.9 | 0.17 | name mover |
| 10.0 | 0.11 | name mover |
| 10.7 | −0.45 | negative name mover |
| 11.10 | −0.21 | negative name mover |

Each effect is a share of the clean–corrupt gap restored by that head alone, with its interval,
simultaneous band and q-value in the inspector. Patching measures a head's *total* effect: an
S-inhibition head restores a lot because the name movers downstream act on what it writes.

## 3. Find the name movers by what they write

The name movers are the heads that write the answer directly. Rerun with **direct logit
attribution** of the clean prompts at the last token (in the form, choose it as the method; see
[direct logit attribution](../concepts/direct-logit-attribution.md)):

```json
"experiment": {"kind": "direct_logit_attribution", "prompts": "clean"},
"scope": {"kind": "heads", "position": {"kind": "last"}}
```

The name movers 9.9, 9.6 and 10.0 have the largest direct effects, and 10.7 and 11.10 the most
negative: the measure Wang et al. found the name movers by.

## 4. Ask where each head acts

The example's prompts name their positions (`IO`, `S1`, `S2` and `end`). Patch the heads at one
position at a time, with a position of kind `label`:

```json
"scope": {"kind": "heads", "position": {"kind": "label", "label": "end"}}
```

In Wang et al.'s account, the name movers and S-inhibition heads act at the last token (`end`),
and the induction heads at the repeated name (`S2`); a sweep at each label shows whether GPT-2
small does the same on these prompts. A `layer_position` scope with `"positions": "labels"` asks
the same of the residual stream, layer by layer.

## 5. Ask how they connect

[Path patching](../concepts/path-patching.md) into the name movers' queries shows which heads
reach the name movers, and through which input:

```json
"experiment": {
  "kind": "path_patching",
  "direction": "clean_to_corrupt",
  "receivers": [
    {"kind": "head", "layer": 9, "head": 9, "input": "q"},
    {"kind": "head", "layer": 9, "head": 6, "input": "q"},
    {"kind": "head", "layer": 10, "head": 0, "input": "q"}
  ],
  "freeze_mlps": false
}
```

Wang et al. found the S-inhibition heads acting on the name movers this way, through their
queries; senders that matter here, and not through keys or values, support that reading.

## 6. Test the circuit

On the finished head sweep, **Test the top sites as a circuit** keeps its strongest 1, 2, 4, 8 …
heads alone, with every other head replaced, for a curve of faithfulness against the number of
heads kept (see [circuits](../concepts/circuits.md)). To test the paper's circuit itself, stage its
heads on the model map and choose **Test as a circuit**.

Wang et al. mean-ablated the heads outside their circuit over prompts with three unrelated names.
Generate such prompts with the IOI task's `abc` corruption (**Prompts → Generate a task**, or
`logogram generate ioi -n 32 --seed 0 -O corruption=abc --name ioi-abc`), and use mean ablation
over their corrupt prompts as the replacement. Keeping the paper's 26 heads this way keeps all of
the behavior (faithfulness 1.02), and taking 9.9 out costs 0.10 [0.06, 0.14].

## 7. Check it holds

**Check robustness** reruns the head sweep with one choice changed: the other direction (does the
answer *need* these heads?), resample ablation instead of patching, or more donors. A head whose
conclusion changes is flagged on the map. See [check a finding's
robustness](check-robustness.md).

## 8. Test three frozen heads on new templates

With the example's pinned GPT-2 weights cached, run this from the repository root in the
Logogram environment. Omit `--parent` for a temporary project, or choose a parent where
`ioi-confirmation` does not already exist.

```bash
python scripts/confirm_ioi.py --parent experiments
```

This worked example runs locally on CPU. It writes a project and prints a JSON summary.

1. Estimate the effects of all heads with attribution patching on 32 discovery pairs from
   three sentence templates. Freeze the three largest estimates by magnitude, including
   their signs. The clean logit gap over the corrupt prompts must be at least 0.5 and
   the model must prefer the answer on at least 60% of clean prompts in each run.
2. Patch each selected head exactly on 32 new pairs from four other template IDs.
   For each head, check whether the sign agrees and the two-sided bootstrap p-value,
   Holm-adjusted over these three tests, is below 0.05. Read the raw logit changes,
   normalized estimates, intervals and the number of preferences that actually flipped.
3. Patch all three together. Compare the joint effect with eight random sets of the same
   size and layer composition. This small reference sample is descriptive.
4. Repeat the measurements after replacing the names in the corrupt prompts with three
   other names. Each pair retains its clean prompt, answer and distractor. Read this as a
   sensitivity check. The primary and secondary measurements share the same clean prompts.

The example uses 10,000 prompt resamples. The intervals describe variation across prompts
within the sample. Four template IDs give little information about the population of all
possible templates. Do not infer that a set of heads is sufficient for the whole task
from a successful patch.

### Reference result on GPT-2 small

These are CPU float32 measurements on the model revision pinned by the example.
The individual effects are normalized by the mean gap in their own condition.
The brackets give 95% prompt bootstrap intervals.

| Head | Discovery estimate | Flip patch | ABC patch | Flip counts, primary / ABC |
|---|---:|---:|---:|---:|
| L10 H7 | −0.357 | −0.442 [−0.521, −0.366] | −0.460 [−0.629, −0.341] | 0 / 7 |
| L8 H6 | +0.303 | +0.212 [+0.179, +0.244] | −0.020 [−0.052, +0.017] | 4 / 2 |
| L9 H9 | +0.268 | +0.128 [+0.086, +0.170] | +0.647 [+0.496, +0.856] | 2 / 10 |

All three met the primary criterion. L8 H6 missed it on ABC (Holm p = 0.276).
The interval there includes zero, so these data do not establish a reversal.
The three heads together recovered 0.280 of the primary gap, above all eight matched
sets (largest 0.028). Under ABC they recovered 0.154, and one matched set reached 0.354.
The conclusion depends on the corruption. These results illustrate the workflow on one
checkpoint and a small set of templates.

For a separate implementation check on the **bundled** IOI dataset, use
`python scripts/check_ioi_heads.py`. It patches three reference heads using Transformers
directly. Those reference heads differ from the candidates selected by this experiment.

## From Python

The [IOI notebook](../../notebooks/ioi-head-patching.ipynb) runs steps 1, 2 and 7 with
`import logogram as lg`.

## References

* Wang, Variengien, Conmy, Shlegeris and Steinhardt (2022). *Interpretability in the Wild: a
  Circuit for Indirect Object Identification in GPT-2 small.* ICLR 2023.
