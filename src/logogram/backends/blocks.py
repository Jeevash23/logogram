"""Layer-local inference and frozen attention for native model stages.

A stage owns only the tensors in its layer interval. Keep this module free of
project I/O and model loaders so the same kernels can run on a second host.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

ARCHITECTURES = {
    "gpt2": "GPT2LMHeadModel",
    "gpt_neox": "GPTNeoXForCausalLM",
    "llama": "LlamaForCausalLM",
    "qwen2": "Qwen2ForCausalLM",
    "qwen3": "Qwen3ForCausalLM",
}


def layout(c):
    """Normalize model dimensions. Reject variants whose functions differ."""
    family = c.get("model_type")
    if family not in ARCHITECTURES or c.get("quantization_config") or c.get("add_cross_attention"):
        raise ValueError("Choose unquantized GPT-2, GPT-NeoX, Llama, Qwen2 or Qwen3 weights.")
    neo = family == "gpt_neox"
    rms = family in {"llama", "qwen2", "qwen3"}
    if family == "gpt2":
        if (
            c.get("activation_function", "gelu_new") != "gelu_new"
            or c.get("scale_attn_by_inverse_layer_idx")
            or not c.get("scale_attn_weights", True)
            or c.get("reorder_and_upcast_attn")
        ):
            raise ValueError("Use standard GPT-2 with gelu_new and scaled self-attention.")
    else:
        if c.get("hidden_act", "gelu" if neo else "silu") != ("gelu" if neo else "silu"):
            raise ValueError("Choose GELU for NeoX or SiLU for a gated MLP.")
        c.update(
            n_layer=c["num_hidden_layers"],
            n_head=c["num_attention_heads"],
            n_embd=c["hidden_size"],
            n_positions=c["max_position_embeddings"],
            n_inner=c["intermediate_size"],
        )
    h, d = c["n_head"], c["n_embd"]
    if min(h, d, c["n_layer"], c["vocab_size"], c["n_positions"]) < 1:
        raise ValueError("Invalid layer or vocabulary dimensions.")
    width = (c.get("head_dim") or d // h) if rms else d // h
    kv = (c.get("num_key_value_heads") or h) if rms else h
    if width < 1 or kv < 1 or h % kv or (not rms and d != h * width):
        raise ValueError("Invalid attention dimensions.")
    rope = c.get("rope_parameters") or c.get("rope_scaling") or {}
    if (
        rope.get("rope_type", rope.get("type", "default")) != "default"
        or c.get("use_sliding_window")
        or c.get("use_mrope")
        or any(k != "full_attention" for k in c.get("layer_types") or [])
        or (family == "llama" and c.get("sliding_window"))
    ):
        raise ValueError("Choose default rotary embeddings and full causal attention.")
    dim = int(width * rope.get("partial_rotary_factor", c.get("rotary_pct", 0.25 if neo else 1)))
    if family != "gpt2" and not 0 < dim <= width:
        raise ValueError("Unsupported rotary dimensions.")
    c.update(
        # Pythia-70M has large common logit offsets. Keep residuals and readout
        # in double precision, including between workers, for this layout.
        stable_neox=neo and (c["n_layer"], d, h, c["vocab_size"]) == (6, 512, 8, 50304),
        head_width=width,
        kv=kv,
        rms=rms,
        parallel=neo and c.get("use_parallel_residual", True),
        rotary_dim=dim,
        theta=rope.get("rope_theta", c.get("rope_theta", c.get("rotary_emb_base", 10000.0))),
        eps=c.get("rms_norm_eps", 1e-6)
        if rms
        else c.get("layer_norm_eps", c.get("layer_norm_epsilon", 1e-5)),
    )
    c.setdefault("tie_word_embeddings", family == "gpt2")
    return c


def parameter_name(key: str, family: str) -> str:
    if family == "gpt2":
        return key.removeprefix("transformer.")
    key = key.removeprefix("gpt_neox.").removeprefix("model.")
    if key.startswith("layers."):
        _, layer, name, part = key.split(".", 3)
        name = {
            "input_layernorm": "ln_1",
            "post_attention_layernorm": "ln_2",
            "self_attn": "attn",
            "attention": "attn",
        }.get(name, name)
        return f"h.{layer}.{name}.{part}"
    return {
        "embed_in.weight": "wte.weight",
        "embed_tokens.weight": "wte.weight",
        "embed_out.weight": "lm_head.weight",
        "norm.weight": "ln_f.weight",
        "final_layer_norm.weight": "ln_f.weight",
        "final_layer_norm.bias": "ln_f.bias",
    }.get(key, key)


class Blocks:
    def __init__(self, c, weights, start, end, device):
        self.c, self.w, self.start, self.end, self.device = c, weights, start, end, device
        self.eps = c["eps"]
        self.family = c["model_type"]

    def norm(self, x, key):
        if self.c["rms"]:
            return self.w[key + ".weight"] * (
                x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps)
            )
        return F.layer_norm(
            x, (x.shape[-1],), self.w[key + ".weight"], self.w[key + ".bias"], self.eps
        )

    def affine(self, x, key):
        w = self.w[key + ".weight"]
        if self.family == "gpt2":
            return x @ w + self.w[key + ".bias"]
        return F.linear(x, w, self.w.get(key + ".bias"))

    def rotary(self, length, device):
        target = device
        if self.c["stable_neox"]:
            device = "cpu"
        dim = self.c["rotary_dim"]
        inv = 1.0 / (self.c["theta"] ** (torch.arange(0, dim, 2, device=device).float() / dim))
        freq = torch.arange(length, device=device).float()[:, None] * inv
        angles = torch.cat([freq, freq], -1)[None, None]
        return angles.cos().to(target), angles.sin().to(target)

    @staticmethod
    def rotate(x, cos, sin):
        front = x[..., : cos.shape[-1]]
        first, second = front.chunk(2, -1)
        return torch.cat(
            (front * cos + torch.cat((-second, first), -1) * sin, x[..., cos.shape[-1] :]), -1
        )

    def projection(self, x, p):
        b, t = x.shape[:2]
        h, dim = self.c["n_head"], self.c["head_width"]
        if self.family == "gpt2":
            return self.affine(x, p + "attn.c_attn").reshape(b, t, 3, h, dim).unbind(2)
        if self.family == "gpt_neox":
            return self.affine(x, p + "attn.query_key_value").reshape(b, t, h, 3, dim).unbind(3)
        q, k, v = (
            self.affine(x, p + "attn." + kind + "_proj").reshape(b, t, -1, dim) for kind in "qkv"
        )
        return q, k, v

    def expand(self, x):
        group = self.c["n_head"] // self.c["kv"]
        return x if group == 1 else x.repeat_interleave(group, dim=1)

    def output_key(self, p):
        return p + "attn." + {"gpt2": "c_proj", "gpt_neox": "dense"}.get(self.family, "o_proj")

    def frozen_norm(self, parts, original, name):
        if self.c["rms"]:
            return (
                parts * torch.rsqrt(original.square().mean(-1, keepdim=True) + self.eps)
            ) * self.w[name + ".weight"]
        inv = torch.rsqrt(original.var(-1, keepdim=True, unbiased=False) + self.eps)
        normalized = (parts - parts.mean(-1, keepdim=True)) * inv * self.w[name + ".weight"]
        normalized[0] += self.w[name + ".bias"]
        return normalized

    def frozen_attention(self, parts, pattern, p):
        """Propagate independent writers through V and O, adding each bias only once."""
        b, t, d = parts.shape
        dim = self.c["head_width"]
        if self.family == "gpt2":
            v = parts @ self.w[p + "attn.c_attn.weight"][:, 2 * d :]
            v[0] += self.w[p + "attn.c_attn.bias"][2 * d :]
        elif self.family == "gpt_neox":
            key = p + "attn.query_key_value"
            w = self.w[key + ".weight"].view(-1, 3, dim, d)[:, 2].reshape(d, d)
            v = F.linear(parts, w.to(parts.dtype))
            if key + ".bias" in self.w:
                v[0] += self.w[key + ".bias"].view(-1, 3, dim)[:, 2].reshape(d)
        else:
            key = p + "attn.v_proj"
            v = F.linear(parts, self.w[key + ".weight"].to(parts.dtype))
            if key + ".bias" in self.w:
                v[0] += self.w[key + ".bias"]
        heads = pattern.to(parts.dtype) @ self.expand(v.reshape(b, t, -1, dim).transpose(1, 2))
        z = heads.transpose(1, 2).reshape(b, t, -1)
        key = self.output_key(p)
        w = self.w[key + ".weight"]
        out = z @ w if self.family == "gpt2" else F.linear(z, w.to(parts.dtype))
        if key + ".bias" in self.w:
            out[0] += self.w[key + ".bias"]
        return out

    @torch.no_grad()
    def forward(self, x, site, keep, offset=None):
        x = x.to(self.device)
        length = x.shape[1]
        if self.start == 0:
            x = self.w["wte.weight"][x]
            if self.family == "gpt2":
                x = x + self.w["wpe.weight"][:length]
        mask = torch.ones(length, length, dtype=torch.bool, device=x.device).triu(1)
        rotation = None if self.family == "gpt2" else self.rotary(length, x.device)
        for i in range(self.start, self.end):
            p = f"h.{i}."
            x = site("resid_pre", i, x)
            projected = self.projection(self.norm(x, p + "ln_1"), p)
            q, k, v = (site(kind, i, projected[j]).transpose(1, 2) for j, kind in enumerate("qkv"))
            if self.family == "qwen3":
                q, k = self.norm(q, p + "attn.q_norm"), self.norm(k, p + "attn.k_norm")
            if rotation is not None:
                q, k = self.rotate(q, *rotation), self.rotate(k, *rotation)
            scores = q @ self.expand(k).transpose(-1, -2)
            scale = math.sqrt(self.c["head_width"])
            scores = scores / scale if self.family == "gpt2" else scores * (1 / scale)
            masked = scores.masked_fill(mask, -torch.inf)
            if self.c["stable_neox"]:
                # Transformers eager NeoX rounds softmax to FP32 even for FP64
                # models. Use one CPU reduction order across stage placements.
                pattern = masked.float().cpu().softmax(-1).to(scores)
            else:
                pattern = masked.softmax(-1)
            prob = site("pattern", i, pattern)
            z = site("head", i, (prob @ self.expand(v)).transpose(1, 2))
            attn = site("attn_out", i, self.affine(z.flatten(2), self.output_key(p)))
            mid = x if self.c["parallel"] else site("resid_mid", i, x + attn)
            inp = site("mlp_in", i, self.norm(mid, p + "ln_2"))
            if self.c["rms"]:
                hidden = F.silu(self.affine(inp, p + "mlp.gate_proj")) * self.affine(
                    inp, p + "mlp.up_proj"
                )
                output = "down_proj"
            elif self.family == "gpt_neox":
                hidden = F.gelu(self.affine(inp, p + "mlp.dense_h_to_4h"))
                output = "dense_4h_to_h"
            else:
                hidden = F.gelu(self.affine(inp, p + "mlp.c_fc"), approximate="tanh")
                output = "c_proj"
            mlp = site("mlp_out", i, self.affine(site("neuron", i, hidden), p + "mlp." + output))
            if offset is not None:
                mlp = mlp + offset[i].to(self.device)
            x = site("resid_post", i, mlp + attn + x if self.c["parallel"] else mid + mlp)
        if self.end == self.c["n_layer"] and keep:
            x = F.linear(self.norm(x[:, -keep:], "ln_f"), self.w["lm_head.weight"])
        return x
