"""Small, dense cross-layer transcoders for local attribution graphs.

Features read normalized MLP inputs and can write to every MLP from that layer
onward. The teacher-forced objective fits all layers together. For attribution
we hold attention patterns, normalization denominators and observed activations
fixed. Every row propagated through the affine network is one source node.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch
from pydantic import BaseModel, ConfigDict, Field
from safetensors import SafetensorError
from safetensors.torch import load, save

from logogram.backends.base import float64
from logogram.backends.pipeline import Pipeline
from logogram.datasets import decode_dataset, parse_jsonl, read_dataset_bytes
from logogram.fileio import atomic_output, read_limited


class GraphSettings(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    prompt: int = Field(ge=0)
    features: int = Field(ge=2, le=256)
    active: int = Field(ge=1, le=8)
    steps: int = Field(ge=1, le=2000)
    seed: int = Field(ge=0, lt=2**32)
    fit_pairs: int = Field(ge=2, le=256)


def _sparse(pre, k):
    # Stable feature IDs break ties, including at zero.
    indices = pre.argsort(dim=-1, descending=True, stable=True)[..., :k]
    return torch.zeros_like(pre).scatter(-1, indices, pre.gather(-1, indices).relu())


def fit(inputs, outputs, settings, progress=None):
    """Return raw-coordinate encoder and triangular decoder with layer biases."""
    layers, _, width = inputs.shape
    gen = torch.Generator(device=inputs.device).manual_seed(settings.seed)
    n = settings.features
    mean = inputs.mean(1, keepdim=True)
    std = inputs.std(1, keepdim=True, unbiased=False).clamp_min(1e-4)
    center = outputs.mean(1, keepdim=True)
    scale = (outputs - center).square().mean((1, 2), keepdim=True).sqrt().clamp_min(1e-5)
    x = (inputs - mean) / std
    y = (outputs - center) / scale
    if not y.any():
        raise ValueError(
            "The MLPs have no variation on the fitting prompts. Choose a trained model."
        )
    enc = (
        torch.randn(layers, width, n, generator=gen, device=inputs.device) / math.sqrt(width)
    ).requires_grad_()
    bias = inputs.new_zeros((layers, 1, n), requires_grad=True)
    dec = inputs.new_zeros((layers, n, layers, width), requires_grad=True)
    mask = inputs.new_ones((layers, layers)).triu()[:, None, :, None]
    optim = torch.optim.Adam([enc, bias, dec], lr=0.003, foreach=False)
    for step in range(settings.steps):
        if progress:
            progress("Fitting", step, settings.steps)
        sample = torch.randperm(x.shape[1], generator=gen, device=inputs.device)[:128]
        z = _sparse(x[:, sample] @ enc + bias, settings.active)
        estimate = torch.einsum("ltf,lfod->otd", z, dec * mask)
        loss = (estimate - y[:, sample]).square().mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
    with torch.no_grad():
        return {
            "encoder": enc / std.transpose(1, 2),
            "bias": bias.detach(),
            "mean": mean,
            "decoder": dec * mask * scale[:, 0, :][None, None, :, :],
            "center": center,
        }


def _training(model, pairs, selected, settings, bos, progress=None):
    tokens = []
    seen = {pairs[selected].clean, pairs[selected].corrupt}
    indices = []
    for i, pair in enumerate(pairs):
        if pair.clean in seen:
            continue
        ids = model.tokenize(pair.clean, bos).ids
        if not 1 <= len(ids) <= min(128, model.info.n_ctx):
            continue
        tokens.append(ids)
        seen.add(pair.clean)
        indices.append(i)
        if len(tokens) == settings.fit_pairs:
            break
    if len(tokens) < 2:
        raise ValueError("Need at least two other distinct fitting prompts up to 128 tokens.")
    n = model.info.n_layers
    if sum(map(len, tokens)) * model.info.d_model * n > 16_000_000:
        raise ValueError("Reduce fitting pairs to keep the training pool small.")
    reads = [(kind, i) for kind in ["mlp_in", "mlp_out"] for i in range(n)]
    batches = []
    for start in range(0, len(tokens), 8):
        if progress:
            progress("Collecting prompts", start, len(tokens))
        part = tokens[start : start + 8]
        length = max(map(len, part))
        batch = torch.tensor([t + [0] * (length - len(t)) for t in part])
        mask = torch.arange(length)[None, :] < torch.tensor(list(map(len, part)))[:, None]
        found = model.capture(batch, reads)
        batches.append(torch.stack([found[key][mask] for key in reads]))
    inputs, outputs = torch.cat(batches, 1).chunk(2)
    device = model.stages[0].device
    fitted = fit(inputs.float().to(device), outputs.float().to(device), settings, progress)
    return {k: v.cpu() for k, v in fitted.items()}, indices, inputs.shape[1]


def _key(spec, digest, settings) -> dict[str, Any]:
    return dict(
        format="logogram-clt-1",
        model=spec.model.id,
        revision=spec.model.revision,
        model_sha256=spec.model.sha256,
        dataset_sha256=digest,
        prepend_bos=spec.tokenization.prepend_bos,
        settings=settings.model_dump(),
        learning_rate=0.003,
        batch_tokens=128,
        activation="relu_topk",
    )


def _check(bank, layers, d, f):
    shapes = {
        "encoder": (layers, d, f),
        "bias": (layers, 1, f),
        "mean": (layers, 1, d),
        "decoder": (layers, f, layers, d),
        "center": (layers, 1, d),
    }
    if set(bank) != set(shapes) or any(
        bank[k].shape != shape
        or bank[k].dtype != torch.float32
        or not torch.isfinite(bank[k]).all()
        for k, shape in shapes.items()
    ):
        raise ValueError("Invalid CLT tensor names, dimensions, precision or values.")
    if any(bank["decoder"][i, :, :i].any() for i in range(layers)):
        raise ValueError("A feature cannot write to an earlier layer.")


def graph(project, spec, settings, *, weights=None, save_weights=None, progress=None, device="cpu"):
    from logogram.runner import configure_determinism

    if not isinstance(device, str) or device == "mps":
        raise ValueError(
            "Cross-layer graphs require CPU or indexed CUDA for high-precision accumulation."
        )
    if spec.tokenization.chat_template is not None:
        raise ValueError("Select plain text prompts for a cross-layer graph.")
    if settings.active > settings.features:
        raise ValueError("Active features must fit in the dictionary.")
    raw = read_dataset_bytes(project.resolve_dataset(spec.dataset.path))
    digest = hashlib.sha256(raw).hexdigest()
    if digest != spec.dataset.sha256:
        raise ValueError("Use a pinned dataset with the original prompt snapshot.")
    pairs = parse_jsonl(decode_dataset(raw, spec.dataset.path))[: spec.dataset.limit]
    if settings.prompt >= len(pairs):
        raise ValueError("Choose a prompt from this run.")
    pair = pairs[settings.prompt]
    if not isinstance(pair.answer, str) or not isinstance(pair.distractor, str):
        raise ValueError("Choose a pair with a single answer and distractor.")
    configure_determinism(settings.seed)
    key = _key(spec, digest, settings)
    from logogram.backends.pipeline import config, snapshot

    folder = snapshot(spec.model)
    cfg = config(folder)
    n, d = cfg["n_layer"], cfg["n_embd"]
    if n * d > 49152 or cfg["vocab_size"] > 200000 or n * n * d * settings.features > 12_000_000:
        raise ValueError(
            "Choose a smaller model or reduce features per layer to fit the 12 million decoder entry limit."
        )
    with Pipeline(spec.model, [device], folder=folder) as model:
        layers, d = model.info.n_layers, model.info.d_model
        tokens = model.tokenize(pair.clean, spec.tokenization.prepend_bos)
        a, b = model.single_token_id(pair.answer), model.single_token_id(pair.distractor)
        if a is None or b is None or a == b:
            raise ValueError("The answer and distractor must be distinct single tokens.")
        t = len(tokens.ids)
        if (
            layers < 2
            or not 1 <= t <= 32
            or t * layers * settings.active > 360
            or t * t * layers * (settings.active + 1) * d > 20_000_000
        ):
            raise ValueError(
                "Use 2+ layers, ≤32 tokens, ≤360 active slots and ≤12 million decoder entries. Reduce features or active slots."
            )
        meta: dict[str, Any]
        if weights is None:
            bank, indices, count = _training(
                model, pairs, settings.prompt, settings, spec.tokenization.prepend_bos, progress
            )
            meta = dict(
                key={
                    **key,
                    "fit_device": device,
                    "fit_compute_dtype": model.info.extra["compute_dtype"],
                },
                training_indices=indices,
                training_tokens=count,
                training_hashes=[
                    hashlib.sha256(pairs[i].clean.encode()).hexdigest() for i in indices
                ],
            )
            _check(bank, layers, d, settings.features)
            content = save(
                {k: v.contiguous() for k, v in bank.items()},
                metadata={"logogram": json.dumps(meta, sort_keys=True)},
            )
        else:
            content = read_limited(Path(weights), 64 * 1024**2, "Use a smaller CLT.")
            try:
                bank = load(content)
                size = int.from_bytes(content[:8], "little")
                desc = json.loads(content[8 : 8 + size]).get("__metadata__", {}) or {}
                meta = json.loads(desc.get("logogram", "{}"))
            except (SafetensorError, ValueError, RecursionError) as exc:
                raise ValueError("Cannot read this Logogram CLT checkpoint.") from exc
            _check(bank, layers, d, settings.features)
            if (
                not isinstance(meta, dict)
                or set(meta) != {"key", "training_tokens", "training_indices", "training_hashes"}
                or not isinstance(meta["key"], dict)
                or not isinstance(meta["key"].get("settings"), dict)
                or not isinstance(meta["key"].get("dataset_sha256"), str)
                or type(meta["training_tokens"]) is not int
                or not isinstance(meta["training_indices"], list)
                or not isinstance(meta["training_hashes"], list)
                or not 2
                <= len(meta["training_indices"])
                == len(meta["training_hashes"])
                <= settings.fit_pairs
                or not all(type(i) is int and i >= 0 for i in meta["training_indices"])
                or not all(isinstance(h, str) and len(h) == 64 for h in meta["training_hashes"])
            ):
                raise ValueError("A Logogram CLT checkpoint is required.")
            original = meta["key"]
            fit_device = original.get("fit_device", "cpu")
            if not isinstance(fit_device, str) or len(fit_device) > 20:
                raise ValueError("Invalid fitting device.")
            GraphSettings.model_validate(original["settings"])
            comparable = {
                **key,
                "dataset_sha256": original.get("dataset_sha256"),
                "settings": {
                    **key["settings"],
                    "prompt": original.get("settings", {}).get("prompt"),
                },
            }
            if "fit_device" in original:
                comparable["fit_device"] = fit_device
            if "fit_compute_dtype" in original:
                comparable["fit_compute_dtype"] = model.info.extra["compute_dtype"]
            if original != comparable:
                raise ValueError("The CLT checkpoint and graph settings do not match.")
            if hashlib.sha256(pair.clean.encode()).hexdigest() in meta["training_hashes"]:
                raise ValueError(
                    "Choose a held-out prompt. The checkpoint was fitted on this text."
                )
        meta["fit_device"] = meta["key"].get("fit_device", "cpu")
        meta["fit_compute_dtype"] = meta["key"].get("fit_compute_dtype", "float32")
        meta["fit_dataset_sha256"] = meta["key"]["dataset_sha256"]
        meta["fit_excluded_index"] = meta["key"]["settings"]["prompt"]
        del meta["training_hashes"]
        meta.update(key)
        del meta["key"]
        meta["architecture"] = model.info.architecture
        meta["block_structure"] = model.info.extra["block_structure"]
        meta["n_key_value_heads"] = model.info.extra["n_key_value_heads"]
        meta["accumulation"] = "float32" if cfg["model_type"] == "gpt2" else "float64"
        meta["device"] = device
        meta["compute_dtype"] = model.info.extra["compute_dtype"]
        meta["transcoder_sha256"] = hashlib.sha256(content).hexdigest()
        result = trace(
            model, tokens, a, b, {k: v.to(device) for k, v in bank.items()}, meta, progress
        )
        if save_weights is not None:
            with atomic_output(Path(save_weights), replace=False) as stream:
                stream.write(content)
        return result


@torch.no_grad()
def trace(model, tokens, a, b, bank, metadata, progress=None):
    """Direct contributions to preactivations and the final answer logit difference."""
    stage = model.stages[0]
    n, d = model.info.n_layers, model.info.d_model
    t = len(tokens.ids)
    inputs = torch.tensor([tokens.ids])
    reads = [
        (kind, i)
        for i in range(n)
        for kind in ("resid_pre", "resid_mid", "resid_post", "mlp_in", "mlp_out", "pattern")
        if kind != "resid_mid" or not stage.c["parallel"]
    ]
    logits, cache = model.logits_and_reads(inputs, None, 1, reads)
    cache = {k: v.to(stage.device) for k, v in cache.items()}
    gap = float(logits[0, -1, a] - logits[0, -1, b])
    inp, y = (torch.cat([cache[k, i] for i in range(n)]) for k in ("mlp_in", "mlp_out"))
    pre = (inp.float() - bank["mean"]) @ bank["encoder"] + bank["bias"]
    z = _sparse(pre, metadata["settings"]["active"])
    prediction = torch.einsum("ltf,lfod->otd", z, bank["decoder"]) + bank["center"]
    errors = y - prediction
    nodes = []

    def node(uid, kind, layer, pos, **kwargs):
        nodes.append(dict(node_id=uid, feature_type=kind, layer=str(layer), ctx_idx=pos, **kwargs))
        return len(nodes) - 1

    node("bias", "affine biases", "constant", 0)
    for pos in range(t):
        node(f"token {pos}", "embedding + position", "input", pos)
    for i in range(n):
        for pos in range(t):
            node(
                f"error {i}.{pos}",
                "MLP reconstruction error",
                i,
                pos,
                activation=float(errors[i, pos].norm()),
            )
    features = []
    for i, pos, f in (z > 0).nonzero().tolist():
        index = node(
            f"L{i} F{f} T{pos}",
            "cross-layer transcoder",
            i,
            pos,
            activation=float(z[i, pos, f]),
            feature=f,
            preactivation=float(pre[i, pos, f]),
        )
        features.append((index, i, pos, f))
    target = node(
        "answer − distractor",
        "logit difference",
        "output",
        t - 1,
        is_target_logit=True,
        activation=gap,
    )
    links = []
    max_error = 0.0

    def connect(values, j, expected):
        nonlocal max_error
        residual = abs(float(float64(values).sum()) - expected)
        if (
            not torch.isfinite(values).all()
            or not math.isfinite(residual)
            or residual > 0.002 * max(1, abs(expected))
        ):
            raise ValueError(
                "Direct contributions do not reconstruct the target. Check the checkpoint and precision."
            )
        max_error = max(max_error, residual)
        for source, value in enumerate(values.tolist()):
            if value != 0:
                links.append(
                    dict(source=nodes[source]["node_id"], target=nodes[j]["node_id"], weight=value)
                )

    # Row zero carries affine constants once. Each other row carries one independent writer.
    # Repeated normalization of a zero embedding (e.g. a BOS that also pads)
    # can amplify cancelling writers by orders of magnitude. Sum frozen
    # paths and form the error decomposition in higher precision together.
    high_precision = stage.family != "gpt2"
    writers = {k: float64(v) if high_precision else v for k, v in bank.items()}
    values_z = float64(z) if high_precision else z
    residual = errors
    if high_precision:
        residual = (
            float64(y)
            - writers["center"]
            - torch.einsum("ltf,lfod->otd", values_z, writers["decoder"])
        )
    x = residual.new_zeros((target, t, d))
    pos_idx = torch.arange(t, device=x.device)
    x[1 + pos_idx, pos_idx] = cache["resid_pre", 0][0].to(x.dtype)

    for i in range(n):
        if progress:
            progress("Tracing layers", i, n)
        p = f"h.{i}."
        attention = stage.frozen_attention(
            stage.frozen_norm(x, cache["resid_pre", i], p + "ln_1"), cache["pattern", i], p
        )
        if stage.c["parallel"]:
            normalized = stage.frozen_norm(x, cache["resid_pre", i], p + "ln_2")
            x += attention
        else:
            x += attention
            normalized = stage.frozen_norm(x, cache["resid_mid", i], p + "ln_2")
        normalized[0] -= writers["mean"][i]
        for j, layer, pos, f in features:
            if layer == i:
                weights = normalized[:, pos] @ writers["encoder"][i, :, f]
                weights[0] += writers["bias"][i, 0, f]
                connect(weights, j, float(pre[i, pos, f]))
        x[0] += writers["center"][i]
        x[1 + t + i * t + pos_idx, pos_idx] += residual[i]
        for j, layer, pos, f in features:
            if layer <= i:
                x[j, pos] += values_z[layer, pos, f] * writers["decoder"][layer, f, i]
    read = stage.frozen_norm(x[:, -1:], cache["resid_post", n - 1][:, -1:], "ln_f")
    contrib = read[:, 0] @ (stage.w["lm_head.weight"][a] - stage.w["lm_head.weight"][b]).to(
        read.dtype
    )
    connect(contrib, target, gap)
    denom = (y - bank["center"]).square().sum()
    metadata.update(
        schema_version=1,
        scan="logogram-clt",
        slug=f"CLT · prompt {metadata['settings']['prompt'] + 1}",
        prompt_tokens=tokens.tokens,
        method="Frozen attention and normalization scales",
        logit_gap=gap,
        answer=model.token_str(a),
        distractor=model.token_str(b),
        max_reconstruction_error=max_error,
        reconstruction_score=float(1 - errors.square().sum() / denom) if denom else None,
        error_contribution=float(contrib[1 + t : 1 + t + n * t].sum()),
        active_nodes=len(features),
        intervention=None,
    )
    if features:
        j, i, pos, f = max(features, key=lambda row: abs(float(contrib[row[0]])))
        delta = torch.zeros_like(y)
        delta[:, pos] = -z[i, pos, f] * bank["decoder"][i, f]
        live = stage.call(dict(reads=[], patches=[], keep=1), {"x": inputs, "offset": delta})["x"]
        changed = float(live[0, -1, a] - live[0, -1, b])
        metadata["intervention"] = dict(
            node=nodes[j]["node_id"],
            direct_prediction=-float(contrib[j]),
            observed_delta=changed - gap,
            patched_logit_gap=changed,
        )
    output = {"metadata": metadata, "nodes": nodes, "links": links}
    if len(links) > 120_000 or len(json.dumps(output, allow_nan=False).encode()) > 16 * 1024**2:
        raise ValueError("Graph exceeds the viewer limit. Reduce active slots.")
    return output
