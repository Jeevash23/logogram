"""Replay native decoder subtractions with stock GPT-2 hooks on a new IOI template.

Run with the checkpoint that holds out prompt 0 of the IOI example (32 features,
two active, 100 steps, seed 42, 31 fitting prompts). The 16 prompts share a template. Each
prompt selects its own highest absolute direct contribution.
"""

import argparse
import json
import tempfile
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

import logogram as lg
from logogram.datasets import file_sha256, write_dataset
from logogram.gallery import example_spec
from logogram.ioi import generate_ioi
from logogram.project import Project


@torch.no_grad()
def measure(checkpoint, parent):
    from transformers import AutoTokenizer, GPT2LMHeadModel

    torch.set_num_threads(1)
    _, base = example_spec("ioi-gpt2")
    samples = generate_ioi(16, seed=457, templates=["reached"])
    project = Project.create(parent, "evaluation")
    path = project.dataset_file("ioi.jsonl")
    write_dataset(path, samples)
    data = base.model_dump(mode="json")
    data["dataset"]["sha256"] = file_sha256(path)
    spec = lg.load_spec(data)
    kwargs = dict(revision=base.model.revision, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(base.model.id, **kwargs)
    stock = (
        GPT2LMHeadModel.from_pretrained(
            base.model.id, **kwargs, use_safetensors=True, attn_implementation="eager"
        )
        .float()
        .eval()
    )
    bank = load_file(checkpoint)
    rows = []
    start = time.monotonic()
    for i, pair in enumerate(samples):
        graph = lg.cross_layer_graph(
            spec,
            project,
            prompt=i,
            features=32,
            active=2,
            steps=100,
            seed=42,
            fit_pairs=31,
            weights=checkpoint,
        )
        meta = graph["metadata"]
        if meta["fit_dataset_sha256"] != base.dataset.sha256 or meta["fit_excluded_index"] != 0:
            raise ValueError("Use the IOI checkpoint that holds out prompt 0.")
        probe = meta["intervention"]
        chosen = next(n for n in graph["nodes"] if n["node_id"] == probe["node"])
        layer, pos, f = int(chosen["layer"]), chosen["ctx_idx"], chosen["feature"]
        tokens = torch.tensor(
            [[tok.bos_token_id, *tok.encode(pair.clean, add_special_tokens=False)]]
        )
        (a,), (b,) = [
            tok.encode(s, add_special_tokens=False) for s in (pair.answer, pair.distractor)
        ]
        seen = []

        def capture(module, inputs, seen=seen, pos=pos):
            seen.append(inputs[0][0, pos].clone())

        def margin(tokens=tokens, a=a, b=b):
            logits = stock(tokens, use_cache=False).logits[0, -1]
            return float(logits[a] - logits[b])

        hook = stock.transformer.h[layer].mlp.register_forward_pre_hook(capture)
        try:
            gap = margin()
        finally:
            hook.remove()
        pre = (seen[0] - bank["mean"][layer, 0]) @ bank["encoder"][layer] + bank["bias"][layer, 0]
        if f not in pre.argsort(descending=True, stable=True)[:2] or pre[f] <= 0:
            raise ValueError("Feature disagrees with stock GPT-2 activations.")
        edits = bank["decoder"][layer, f] * pre[f]
        handles = []
        try:
            for j, block in enumerate(stock.transformer.h):

                def subtract(module, inputs, output, change=edits[j], index=pos):
                    updated = output.clone()
                    updated[0, index] -= change
                    return updated

                handles.append(block.mlp.register_forward_hook(subtract))
            patched = margin()
        finally:
            for h in handles:
                h.remove()
        error = max(abs(gap - meta["logit_gap"]), abs(patched - probe["patched_logit_gap"]))
        if not error <= 0.001:
            raise ValueError("Stock replay exceeded the 0.001 logit tolerance.")
        rows.append(
            dict(
                prompt=i,
                **probe,
                baseline=meta["logit_gap"],
                stock_baseline=gap,
                stock_patched=patched,
                max_error=error,
                reconstruction_score=meta["reconstruction_score"],
                error_contribution=meta["error_contribution"],
            )
        )
    return dict(
        model=base.model.id,
        revision=base.model.revision,
        dataset_sha256=spec.dataset.sha256,
        transcoder_sha256=file_sha256(checkpoint),
        template="reached",
        seed=457,
        pairs=len(rows),
        seconds=time.monotonic() - start,
        tolerance=0.001,
        max_error=max(r["max_error"] for r in rows),
        same_direction=sum(r["direct_prediction"] * r["observed_delta"] > 0 for r in rows),
        rows=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        print(json.dumps(measure(args.checkpoint, Path(folder)), allow_nan=False, indent=2))
