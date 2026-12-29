"""Check a pinned real model against stock Transformers without downloads.

The selected device executes the graph and the second pipeline stage. The
first stage and independent reference use CPU. Fresh output folders only.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

import logogram as lg
from logogram.backends.base import Patch
from logogram.backends.pipeline import Pipeline, config, snapshot
from logogram.datasets import PromptRecord, file_sha256, write_dataset
from logogram.gallery import example_spec
from logogram.runner import configure_determinism

MODELS = {
    "pythia": ("EleutherAI/pythia-70m", "a39f36b100fe8a5377810d56c3f4789b9c53ac42"),
    "qwen2": ("Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987"),
    "qwen3": ("Qwen/Qwen3-0.6B-Base", "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"),
    "llama": ("HuggingFaceTB/SmolLM2-1.7B", "effd688a12921b4cc83e3312b6feb579f70f9c71"),
    "gpt2": ("openai-community/gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e"),
}


def examples(tokenizer):
    names = [
        "John",
        "Mary",
        "Chris",
        "Kelly",
        "Bob",
        "Tom",
        "James",
        "Alice",
        "Robert",
        "David",
        "Mike",
        "Sarah",
        "Joe",
        "Linda",
        "Henry",
        "Paul",
    ]
    names = [s for s in names if len(tokenizer.encode(" " + s, add_special_tokens=False).ids) == 1]
    if len(names) < 8:
        raise ValueError("Need eight single-token names.")
    pairs = []
    for i, a in enumerate(names[:8]):
        b = names[(i + 1) % 8]
        prefix = f"When {a} met {b}, "
        pairs.append(
            PromptRecord(
                clean=prefix + b + " gave a pen to",
                corrupt=prefix + a + " gave a pen to",
                answer=" " + a,
                distractor=" " + b,
            )
        )
    return pairs


@torch.no_grad()
def reference(folder, tokens, layer, graph, checkpoint, a, b, dtype=torch.float32):
    from transformers import AutoModelForCausalLM

    m = AutoModelForCausalLM.from_pretrained(
        folder,
        local_files_only=True,
        use_safetensors=True,
        dtype=dtype,
        attn_implementation="eager",
    ).eval()
    if m.config.model_type == "gpt2":
        layers = m.transformer.h
    elif m.config.model_type == "gpt_neox":
        layers = m.gpt_neox.layers
    else:
        layers = m.model.layers

    def predict():
        return m(tokens, use_cache=False).logits[:, -1].float().clone()

    probe = graph["metadata"]["intervention"]
    node = next(n for n in graph["nodes"] if n["node_id"] == probe["node"])
    source, pos, f = int(node["layer"]), node["ctx_idx"], node["feature"]
    seen = []

    def read(module, inputs):
        seen.append(inputs[0][0, pos].clone())

    handle = layers[source].mlp.register_forward_pre_hook(read)
    try:
        baseline = predict()
    finally:
        handle.remove()

    def copy(module, inputs, output):
        updated = output.clone()
        updated[1, -1] = output[0, -1]
        return updated

    handle = layers[layer].mlp.register_forward_hook(copy)
    try:
        patched = predict()[1]
    finally:
        handle.remove()
    bank = load_file(checkpoint)
    pre = (seen[0].float() - bank["mean"][source, 0]) @ bank["encoder"][source] + bank["bias"][
        source, 0
    ]
    if int(pre.argmax()) != f or pre[f] <= 0:
        raise ValueError("Selected feature disagrees with the stock model.")
    delta = pre[f] * bank["decoder"][source, f]
    hooks = []
    try:
        for j, block in enumerate(layers):

            def remove(module, inputs, out, change=delta[j]):
                result = out.clone()
                result[0, pos] -= change
                return result

            hooks.append(block.mlp.register_forward_hook(remove))
        live = predict()[0]
    finally:
        for hook in hooks:
            hook.remove()
    return baseline, patched, float(live[a] - live[b])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=sorted(MODELS))
    parser.add_argument("parent", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    parser.add_argument("--graph-device", choices=["cpu", "cuda:0"])
    args = parser.parse_args()
    device = args.graph_device or args.device
    torch.set_num_threads(1)
    configure_determinism(42)
    start = time.monotonic()
    name, revision = MODELS[args.family]
    _, base = example_spec("ioi-gpt2")
    data = base.model_dump(mode="json")
    data["model"].update(id=name, revision=revision, device="cpu", process_weights=False)
    folder = snapshot(lg.load_spec(data).model)
    cfg = config(folder)
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    pairs = examples(tokenizer)
    project = lg.create_project(args.parent, args.family)
    path = project.dataset_file("ioi.jsonl")
    write_dataset(path, pairs)
    data["dataset"]["sha256"] = file_sha256(path)
    spec = lg.load_spec(data)
    root = project.root
    (root / "spec.json").write_text(json.dumps(data, indent=2))
    pair = pairs[0]
    layer = cfg["n_layer"] // 2
    print("Starting", name, flush=True)
    with Pipeline(spec.model, ["cpu", args.device]) as pipeline:
        tokens = torch.tensor([pipeline.tokenize(t, True).ids for t in (pair.clean, pair.corrupt)])
        a, b = pipeline.single_token_id(pair.answer), pipeline.single_token_id(pair.distractor)
        predicted = pipeline.logits(tokens)[:, -1]
        value = pipeline.capture(tokens, [("mlp_out", layer)])[("mlp_out", layer)]
        edit = Patch("mlp_out", layer, value[:1, -1], positions=torch.tensor([tokens.shape[1] - 1]))
        patched = pipeline.logits(tokens[1:], edit)[0, -1]
    print("Tracing", flush=True)
    checkpoint = root / "dictionary.safetensors"
    graph = lg.cross_layer_graph(
        spec,
        project,
        prompt=0,
        features=8,
        active=1,
        steps=40,
        seed=42,
        fit_pairs=7,
        device=device,
        save_weights=checkpoint,
    )
    (root / "graph.json").write_text(json.dumps(graph, allow_nan=False))
    meta = graph["metadata"]
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    print("Independent reference", flush=True)
    dtype = torch.float64 if cfg["stable_neox"] else torch.float32
    args_ref = (folder, tokens, layer, graph, checkpoint, a, b)
    baseline, patched_ref, live = reference(*args_ref, dtype=dtype)
    legacy = None
    if cfg["stable_neox"]:
        base32, patch32, live32 = reference(*args_ref)
        legacy = dict(
            baseline=float((base32 - predicted).abs().max()),
            patch=float((patch32 - patched).abs().max()),
            graph_margin=abs(float(base32[0, a] - base32[0, b]) - meta["logit_gap"]),
            decoder_intervention=abs(live32 - meta["intervention"]["patched_logit_gap"]),
        )
    errors = dict(
        baseline=float((baseline - predicted).abs().max()),
        patch=float((patched_ref - patched).abs().max()),
        graph_margin=abs(float(baseline[0, a] - baseline[0, b]) - meta["logit_gap"]),
        decoder_intervention=abs(live - meta["intervention"]["patched_logit_gap"]),
    )
    report = dict(
        model=name,
        revision=revision,
        stages=["cpu", args.device],
        graph_device=device,
        graph_nodes=len(graph["nodes"]),
        links=len(graph["links"]),
        incoming_error=meta["max_reconstruction_error"],
        intervention=meta["intervention"],
        reference_dtype=str(dtype),
        legacy_fp32_errors=legacy,
        errors=errors,
        tolerance=0.001,
        seconds=time.monotonic() - start,
    )
    print(json.dumps(report, allow_nan=False), flush=True)
    (root / "measurement.json").write_text(json.dumps(report, allow_nan=False, indent=2))
    if max(errors.values()) > report["tolerance"]:
        raise ValueError("Exceeded the 0.001 logit tolerance.")


if __name__ == "__main__":
    main()
