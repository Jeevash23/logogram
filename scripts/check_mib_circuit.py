"""Recompute both public IOI interventions directly in PyTorch with raw GPT-2 weights.

Supply the extracted project directory made by mib_ioi.py --compare. Read only
local inputs, use the fixed cached model and compare every prompt's logit gap.
No Logogram or TransformerLens code is used in this second implementation.
"""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoTokenizer, GPT2LMHeadModel

REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
TOLERANCE = 0.001


def replay(model, tokens, changes, donor=None):
    """Start each modified receiver from the base pass, adding selected writer deltas.

    For 'rest' the base is corrupt and the selected edges carry recomputed
    activations. For 'chosen' the base is the current pass and only the selected
    edges take donor values. Attention output bias is common to both passes.
    """
    tr = model.transformer
    n = tokens.shape[1]
    width = model.config.n_embd
    heads = model.config.n_head
    d = width // heads
    x = tr.wte(tokens) + tr.wpe(torch.arange(n))
    writes = {("embed", None, None): x}
    residuals = {}
    mask = torch.ones(n, n, dtype=torch.bool).triu(1)
    mode = changes.get("mode")
    fixed, live = (donor[0], writes) if donor else (None, None)

    def read(layer, part, head=None):
        key = (layer, part, head)
        base = (layer, "attn" if head is not None else part)
        if mode == "rest":
            y = donor[1][base]
            for sender in changes[key]:
                y = y + (live[sender] - fixed[sender])
        else:
            y = x
            for sender in changes.get(key, []):
                y = y + (fixed[sender] - live[sender])
        return y

    for i, block in enumerate(tr.h):
        residuals[i, "attn"] = x
        projection = block.attn.c_attn
        base = donor[1][i, "attn"] if mode == "rest" else x
        parts = projection(block.ln_1(base)).view(1, n, 3, heads, d)
        for j, part in enumerate("qkv"):
            for h in range(heads):
                if (i, part, h) in changes:
                    sl = slice(j * width + h * d, j * width + (h + 1) * d)
                    z = block.ln_1(read(i, part, h))
                    parts[:, :, j, h, :] = z @ projection.weight[:, sl] + projection.bias[sl]
        q, k, v = (p.transpose(1, 2) for p in parts.unbind(2))
        attention = (q @ k.transpose(-2, -1) / math.sqrt(d)).masked_fill(mask, -torch.inf)
        z = attention.softmax(-1) @ v
        out = block.attn.c_proj
        contributions = z @ out.weight.view(heads, d, width)
        for h in range(heads):
            writes["head", i, h] = contributions[:, h]
        x = x + out(z.transpose(1, 2).reshape(1, n, width))
        residuals[i, "mlp"] = x
        mlp = block.mlp(block.ln_2(read(i, "mlp")))
        writes["mlp", i, None] = mlp
        x = x + mlp
    residuals[None, "logits"] = x
    return (writes, residuals), model.lm_head(tr.ln_f(read(None, "logits")[:, -1]))[0]


def checked(root: Path, path: Path, *, directory=False) -> Path:
    """Accept only ordinary files and directories directly under the supplied project."""
    if not path.is_relative_to(root) or path.resolve() != path:
        raise ValueError("Unexpected path inside the project.")
    if directory:
        if not path.is_dir():
            raise ValueError("Expected a project directory.")
    elif not path.is_file() or path.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("Expected a regular file up to 16 MiB.")
    return path


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    root = parser.parse_args().project.resolve(strict=True)
    cases = {}
    for folder in sorted(checked(root, root / "experiments", directory=True).iterdir()):
        checked(root, folder, directory=True)
        spec = json.loads(checked(root, folder / "spec.json").read_text())
        curve = spec["experiment"].get("curve")
        if not curve or not curve.get("frozen"):
            continue
        if (
            spec["model"]["revision"] != REVISION
            or spec["experiment"]["direction"] != "corrupt_to_clean"
        ):
            raise ValueError("Expected the GPT-2 IOI comparison.")
        result = json.loads(checked(root, folder / "summary.json").read_text())["edges"]["curve"]
        if (
            result["frozen_indices"] != [e["index"] for e in curve["frozen"]]
            or result["patch"] != curve["patch"]
        ):
            raise ValueError("The summary and frozen circuit disagree.")
        mode = curve["patch"]
        if mode in cases:
            raise ValueError("Use a project with one run per intervention.")
        cases[mode] = (curve["frozen"], spec["dataset"]["sha256"], result["per_prompt"])
    if set(cases) != {"rest", "chosen"} or cases["rest"][:2] != cases["chosen"][:2]:
        raise ValueError("Use the paired runs on identical edges and prompts.")
    frozen, sha, _ = cases["rest"]
    if not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
        raise ValueError("Invalid dataset identifier.")
    data = checked(root, root / "datasets" / "snapshots" / (sha + ".jsonl")).read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError("Input checksum mismatch.")
    pairs = [json.loads(line) for line in data.splitlines()]
    if (
        len(frozen) != 32
        or not pairs
        or any(
            len(rows[key][0]) != len(pairs)
            for _, _, rows in cases.values()
            for key in ("strongest", "every")
        )
    ):
        raise ValueError("Expected 32 frozen edges and one score per prompt.")
    changes = defaultdict(list)
    for entry in frozen:
        a, b = entry["edge"]["sender"], entry["edge"]["receiver"]
        changes[b.get("layer"), b.get("input", b["kind"]), b.get("head")].append(
            (a["kind"], a.get("layer"), a.get("head"))
        )
    torch.set_num_threads(1)
    name = "openai-community/gpt2"
    opts = dict(revision=REVISION, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(name, **opts)
    model = (
        GPT2LMHeadModel.from_pretrained(
            name, use_safetensors=True, attn_implementation="eager", **opts
        )
        .float()
        .eval()
    )
    errors = defaultdict(list)
    for i, pair in enumerate(pairs):

        def encode(text):
            return tokenizer.encode(text, add_special_tokens=False)

        (a,) = encode(pair["answer"])
        (b,) = encode(pair["distractor"])
        clean, corrupt = (
            torch.tensor([[tokenizer.bos_token_id, *encode(pair[k])]]) for k in ("clean", "corrupt")
        )
        if clean.shape != corrupt.shape:
            raise ValueError("Expected aligned prompts.")
        if clean.shape[1] > model.config.n_positions:
            raise ValueError("Prompt exceeds the model context.")
        donor, logits = replay(model, corrupt, {})
        stock = model(corrupt, use_cache=False).logits[0, -1]
        errors["stock"].append(abs(float(logits[a] - logits[b] - (stock[a] - stock[b]))))
        for mode, (_, _, rows) in cases.items():
            changes["mode"] = mode
            _, patched = replay(model, clean, changes, donor)
            errors[mode].append(abs(float(patched[a] - patched[b]) - rows["strongest"][0][i]))
            errors["all_" + mode].append(abs(float(stock[a] - stock[b]) - rows["every"][0][i]))
    worst = {key: max(v) for key, v in errors.items()}
    if not worst or not all(
        math.isfinite(x) and x <= TOLERANCE for v in errors.values() for x in v
    ):
        raise ValueError(f"Per-prompt disagreement: {worst}")
    print(
        json.dumps(
            {
                "n": len(pairs),
                "edges": len(frozen),
                "tolerance": TOLERANCE,
                "max_absolute_error": worst,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
