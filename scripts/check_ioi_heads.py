"""Independent GPT-2 cross-check for the bundled Logogram IOI example.

Run from the Logogram repository root with its Python environment active:
    python scripts/check_ioi_heads.py [--summary path/to/summary.json]

Requires the pinned openai-community/gpt2 snapshot already in the local HF cache.
Only reads the example and cached weights. Uses Transformers and PyTorch directly.
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer, GPT2LMHeadModel

EXAMPLE = Path("src/logogram/examples/ioi-gpt2")
SPEC = EXAMPLE / "experiments/ioi-head-patching/spec.json"
# Mean normalized effects and preference flips measured in the review run.
EXPECTED = {(9, 9): (0.17110963, 0), (5, 5): (0.32474696, 4), (10, 7): (-0.44704350, 0)}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, help="Compare a saved IOI head sweep as well")
    args = parser.parse_args()
    actual = {}
    if args.summary:
        summary = json.loads(args.summary.read_text(encoding="utf-8"))
        actual = {
            (s["layer"], s["head"]): (s["effect"]["mean"], s["sign_flips"])
            for s in summary["sites"]
            if s["kind"] == "head"
        }
        if summary["n_prompts"] != 32 or not EXPECTED.keys() <= actual.keys():
            raise ValueError("Expected the bundled 32-pair IOI head sweep.")
    torch.set_num_threads(1)
    spec = json.loads(SPEC.read_text())
    data = (EXAMPLE / spec["dataset"]["path"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != spec["dataset"]["sha256"]:
        raise ValueError("IOI data checksum mismatch.")
    pairs = [json.loads(line) for line in data.splitlines()]
    assert len(pairs) == 32 and spec["tokenization"]["prepend_bos"]
    name = spec["model"]["id"]
    opts = dict(revision=spec["model"]["revision"], local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(name, **opts)
    model = (
        GPT2LMHeadModel.from_pretrained(
            name, use_safetensors=True, attn_implementation="eager", **opts
        )
        .float()
        .eval()
    )
    width = model.config.n_embd // model.config.n_head

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    def inputs(field):
        return [[tokenizer.bos_token_id, *encode(p[field])] for p in pairs]

    clean, corrupt = inputs("clean"), inputs("corrupt")
    assert all(len(a) == len(b) for a, b in zip(clean, corrupt, strict=True))
    answers = [encode(p["answer"]) for p in pairs]
    distractors = [encode(p["distractor"]) for p in pairs]
    assert all(len(t) == 1 for t in answers + distractors)
    scores = {key: [] for key in ["clean", "corrupt", *EXPECTED]}
    for length in sorted(set(map(len, clean))):
        rows = [i for i, tokens in enumerate(clean) if len(tokens) == length]
        a = torch.tensor([answers[i][0] for i in rows])
        b = torch.tensor([distractors[i][0] for i in rows])
        ix = torch.arange(len(rows))

        def score(ids, key, rows=rows, ix=ix, a=a, b=b):
            x = torch.tensor([ids[i] for i in rows])
            logits = model(x, use_cache=False).logits[:, -1]
            scores[key].extend((logits[ix, a] - logits[ix, b]).tolist())

        # In GPT-2 the input to c_proj concatenates all head outputs.
        # Capture each donor slice, then patch one slice per forward pass.
        donors = {}

        def make_hook(site, save, donors=donors):
            start = site[1] * width
            sl = slice(start, start + width)

            def hook(module, args):
                x = args[0]
                if save:
                    donors[site] = x[..., sl].clone()
                    return None
                y = x.clone()
                y[..., sl] = donors[site]
                return (y,)

            return hook

        handles = [
            model.transformer.h[s[0]].attn.c_proj.register_forward_pre_hook(make_hook(s, True))
            for s in EXPECTED
        ]
        try:
            score(clean, "clean")
        finally:
            for h in handles:
                h.remove()
        score(corrupt, "corrupt")
        for site in EXPECTED:
            layer = model.transformer.h[site[0]].attn.c_proj
            handle = layer.register_forward_pre_hook(make_hook(site, False))
            try:
                score(corrupt, site)
            finally:
                handle.remove()

    values = {k: torch.tensor(v, dtype=torch.float64) for k, v in scores.items()}
    base = values["corrupt"]
    gap = (values["clean"] - base).mean()
    print(f"Clean {values['clean'].mean():+.6f}   Corrupt {base.mean():+.6f}")
    for (layer, head), (expected, flips) in EXPECTED.items():
        patched = values[layer, head]
        result = ((patched - base).mean() / gap).item()
        changed = int(((patched * base) < 0).sum())
        print(
            f"L{layer} H{head}   effect {result:+.8f}   flips {changed}   "
            f"absolute difference {abs(result - expected):.2g}"
        )
        if not abs(result - expected) < 1e-4 or changed != flips:
            raise ValueError(f"L{layer} H{head} disagrees with the reference.")
        if actual:
            measured, count = actual[layer, head]
            if measured is None or not abs(result - measured) < 1e-4 or changed != count:
                raise ValueError(f"L{layer} H{head} disagrees with the saved run.")
            print(f"  Saved run matches (absolute difference {abs(result - measured):.2g}).")


if __name__ == "__main__":
    main()
