"""Offline public MIB compatibility probes for a layer-sharded GPT-2.

Read datasets-server JSON rows from a directory. No test split or leaderboard.
Each trial compares the same clean and counterfactual answer margins and a
fixed last-position layer-8 MLP patch against a separate Transformers pass.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path

import torch

from logogram.backends.base import Patch
from logogram.backends.pipeline import Pipeline
from logogram.fileio import read_limited
from logogram.gallery import example_spec

TASKS = ["mib", "arithmetic_addition", "arithmetic_subtraction", "copycolors_mcqa", "ravel"]


def pair(task, r):
    if task == "mib":
        alt = r["s2_io_flip_counterfactual"]
        key = r["answerKey"]
        return (
            r["prompt"],
            alt["prompt"],
            " " + r["choices"][key].strip(),
            " " + r["choices"][1 - key].strip(),
        )
    if task.startswith("arithmetic_"):
        alt = r["ones_op1_counterfactual"]
        return (
            r["prompt"].rstrip(),
            alt["prompt"].rstrip(),
            " " + str(r["label"]),
            " " + str(alt["label"]),
        )
    if task == "copycolors_mcqa":
        alt = r["answerPosition_counterfactual"]
        return (
            r["prompt"],
            alt["prompt"],
            " " + r["choices"]["label"][r["answerKey"]],
            " " + alt["choices"]["label"][alt["answerKey"]],
        )
    alt = r["prompt_template_counterfactual"]
    k = r["attribute"]
    if k != alt["attribute"] or k not in ("Language", "Country", "Continent"):
        return None
    prefix = "" if r["prompt"].endswith('"') else " "
    if alt["prompt"].endswith('"') != r["prompt"].endswith('"'):
        return None
    return r["prompt"], alt["prompt"], prefix + r[k], prefix + alt[k]


def prepare(root, model, task, limit):
    name = task + ("-val.json" if task == "ravel" else "-validation.json")
    raw = read_limited(root / name, 16 * 1024**2, "Use a small validation response.")
    rows = json.loads(raw)["rows"]
    hashes = {name: hashlib.sha256(raw).hexdigest()}
    if task == "ravel":
        for offset in (64, 164, 264, 364, 464, 564, 664, 764):
            extra = root / f"ravel-val-{offset}.json"
            if not extra.exists():
                continue
            more = read_limited(extra, 16 * 1024**2, "Use a small validation response.")
            rows.extend(json.loads(more)["rows"])
            hashes[extra.name] = hashlib.sha256(more).hexdigest()
    if len({entry["row_idx"] for entry in rows}) != len(rows):
        raise ValueError("Repeated validation row.")
    cases = []
    rejected = Counter()
    for entry in rows:
        p = pair(task, entry["row"])
        if p is None:
            rejected["incompatible attribute or formatting"] += 1
            continue
        left, right, yes, no = p
        a, b = model.single_token_id(yes), model.single_token_id(no)
        if a is None or b is None or a == b:
            rejected["identical or multi-token choices"] += 1
            continue
        x, y = model.tokenize(left, True).ids, model.tokenize(right, True).ids
        if len(x) != len(y) or len(x) > 128 or x == y:
            rejected["unaligned, long or identical text"] += 1
            continue
        cases.append((entry["row_idx"], torch.tensor([x, y]), a, b))
        if len(cases) == limit:
            break
    return cases, dict(sha256=hashes, skipped=dict(rejected), pairs=len(cases))


def margins(logits, a, b):
    values = (logits[:, -1, a] - logits[:, -1, b]).tolist()
    if not all(math.isfinite(v) for v in values):
        raise ValueError("Non-finite margin.")
    return values


@torch.no_grad()
def main():
    from transformers import GPT2LMHeadModel

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows", type=Path)
    parser.add_argument("--pairs", type=int, default=12)
    args = parser.parse_args()
    if args.pairs < 2:
        raise ValueError("Choose at least two pairs.")
    torch.set_num_threads(1)
    _, spec = example_spec("ioi-gpt2")
    tasks = {}
    selected = {}
    t = time.monotonic()
    with Pipeline(spec.model, ["cpu", "cpu"]) as model:
        for task in TASKS:
            cases, info = prepare(args.rows, model, task, args.pairs)
            selected[task] = cases
            rows = []
            t0 = time.monotonic()
            for index, tokens, a, b in cases:
                logits, cache = model.logits_and_reads(
                    tokens, None, 1, [("mlp_out", 8), ("resid_post", 11)]
                )
                clean, corrupt = margins(logits, a, b)

                def patch(kind, i, tokens=tokens, cache=cache, a=a, b=b):
                    intervention = Patch(
                        kind, i, cache[kind, i][:1, -1], positions=torch.tensor([-1])
                    )
                    return margins(model.logits(tokens[1:], intervention), a, b)[0]

                restored = patch("resid_post", 11)
                if abs(restored - clean) > 0.001:
                    raise ValueError("Final residual control failed.")
                rows.append(
                    dict(
                        row=index,
                        clean=clean,
                        corrupt=corrupt,
                        mlp=patch("mlp_out", 8),
                        restored=restored,
                    )
                )
            info.update(rows=rows, seconds=time.monotonic() - t0)
            if cases:

                def avg(k, rows=rows):
                    return sum(r[k] for r in rows) / len(rows)

                gap = avg("clean") - avg("corrupt")
                accuracy = sum(r["clean"] > 0 for r in rows) / len(rows)
                passed = len(rows) == args.pairs and gap >= 0.5 and accuracy >= 0.6
                info.update(
                    clean_preference=accuracy,
                    gap=gap,
                    passed_gate=passed,
                    mlp_recovery=(avg("mlp") - avg("corrupt")) / gap if passed else None,
                )
            tasks[task] = info
    elapsed = time.monotonic() - t
    stock = (
        GPT2LMHeadModel.from_pretrained(
            spec.model.id,
            revision=spec.model.revision,
            use_safetensors=True,
            local_files_only=True,
            attn_implementation="eager",
        )
        .float()
        .eval()
    )

    def copy_last(module, inputs, out):
        result = out.clone()
        result[1, -1] = out[0, -1]
        return result

    for task, cases in selected.items():
        errors = []
        for (_, tokens, a, b), row in zip(cases, tasks[task]["rows"], strict=True):
            clean, corrupt = margins(stock(tokens, use_cache=False).logits, a, b)
            handle = stock.transformer.h[8].mlp.register_forward_hook(copy_last)
            try:
                patched = margins(stock(tokens, use_cache=False).logits, a, b)[1]
            finally:
                handle.remove()
            errors.extend(
                [
                    abs(clean - row["clean"]),
                    abs(corrupt - row["corrupt"]),
                    abs(patched - row["mlp"]),
                ]
            )
        tasks[task]["max_error"] = max(errors, default=None)
        if errors and max(errors) > 0.001:
            raise ValueError(f"{task} exceeded tolerance.")
    print(
        json.dumps(
            dict(
                model=spec.model.id,
                revision=spec.model.revision,
                pipeline_seconds=elapsed,
                devices=["cpu", "cpu"],
                target_pairs=args.pairs,
                tolerance=0.001,
                tasks=tasks,
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
