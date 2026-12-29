<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/banner-dark.jpg">
  <img src=".github/banner-light.jpg" alt="Logogram, a local workbench for causal experiments inside language models" width="100%">
</picture>

# Logogram

Run causal experiments inside language models. Patch an attention head, trace a path,
test a circuit or steer a representation. Inspect individual prompt pairs, confidence
intervals and controls. The browser, CLI and Python API all run the same experiment spec.

![A GPT-2 head sweep and the supporting evidence for a selected head](docs/images/sweep.gif)

[Test a frozen circuit](docs/guides/frozen-circuits.md) on new prompts, compare matched
controls and export a replication project. In Evidence → Research notes, open an attribution
graph locally or [fit a cross-layer transcoder and test its strongest direct feature](docs/guides/native-graphs.md).
Fit graphs and replay patches on GPT-2, GPT-NeoX, Llama, Qwen2 and Qwen3.
A run can also be split by layer across CPU and GPU workers on one machine. See the
[validation record](docs/guides/validation.md) for measured results.

## Install

Use Python 3.11 or later with [uv](https://docs.astral.sh/uv/).

```bash
uv tool install logogram
logogram doctor
logogram
```

For the changes in this checkout, use `uv tool install .` from the repository root.
The web app comes prebuilt. [Platform-specific installation](docs/handbook.md#install)
covers CPU-only, CUDA and Apple Silicon installs.

## Quickstart

1. Choose **Open induction toy** for a tiny offline model. Load **toy-induction** from
   Local models and open **Which heads restore the answer?**.
2. In **Experiment → Configure**, choose **Guided** for a step-by-step setup.
   **Advanced** shows the same choices together. Run the supplied experiment.
3. In **Evidence → Results**, look for two heads that each recover the clean answer.
   Select a cell to inspect the interval, prompt-level changes and preference flips.
   Compare the other heads with your candidates.

## Toy models

The induction toy has a previous-token head at L0 H2 and an induction head at L1 H1.
Each should restore the gap on its own. [See how the weights produce this behavior](docs/handbook.md#toy-models)
or [try the four-layer IOI toy](docs/guides/toy-models.md).

## Examples

Open the [GPT-2 indirect object identification experiment](docs/guides/replicate-ioi.md).
On the 32 bundled prompt pairs, patching L9 H9 recovered about 17% of the mean logit
gap while changing the preferred name on **0 of 32** pairs. L5 H5 recovered about
32% and flipped **4 of 32**. The effect size and the flip count answer different questions.

![Copying a head output from the clean prompt into the corrupt prompt](docs/images/activation-patching.svg)

**Test on fresh prompts** freezes the highest-ranked heads before running exact patching on
another dataset. The check rejects reused prompt text. You can also require disjoint template
IDs. [How the samples and checks work](docs/concepts/attribution-patching.md#verification-samples).

[Run the GPT-2 example with new templates, matched controls and a second corruption](docs/guides/replicate-ioi.md#8-test-three-frozen-heads-on-new-templates).

## Limitations

A small baseline gap can make normalized effects unstable. Inspect the raw change and
the [uncertainty estimates](docs/concepts/statistics.md). Overlapping intervals alone
cannot establish equal effects. New template IDs do not guarantee independent examples.
[Model checks](docs/models.md) determine which methods each loaded model supports.

## Documentation

* [Getting started](docs/getting-started.md) · [Workbench](docs/workbench.md) · [Handbook](docs/handbook.md)
* [Methods](docs/README.md#concepts) · [Guides](docs/README.md#how-to-guides) · [Notebooks](notebooks/README.md)
* [CLI](docs/reference/cli.md) · [Python API](docs/reference/python-api.md) · [Experiment spec](docs/reference/spec.md)
* [Projects](docs/handbook.md#projects) · [Privacy](docs/handbook.md#privacy) · [Reporting a security issue](SECURITY.md)
* [Development and validation](docs/handbook.md#development) · [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md)

## Running on a remote GPU

On the remote machine, start the loopback server.

```bash
logogram --no-browser
```

On your computer, forward the printed port over SSH and open the address from the server.

```bash
ssh -N -L 8765:127.0.0.1:8765 gpu-box
```

For a different local port, start the remote server with the matching option.

```bash
logogram --no-browser --forwarded-port 9000
```

The [SSH guide](docs/handbook.md#running-on-a-remote-gpu) covers port forwarding and
copying projects back. Typical Linux paths on the remote host are `~/Documents/Logogram`
for projects, `~/.cache/huggingface/hub` for model downloads and `~/.config/logogram` for settings.

## Troubleshooting

Run `logogram doctor`, then [find your error message and its fix](docs/handbook.md#troubleshooting).
**Help → Report a problem** prepares a local report for you to review before sharing.

## License

MIT. See [LICENSE](LICENSE). To cite Logogram, see [CITATION.cff](CITATION.cff), which GitHub's
**Cite this repository** reads.
