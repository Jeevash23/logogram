"""Layer-sharded forward passes. Workers exchange only JSON and safetensors.

The coordinator owns the tokenizer, patches and experiment. Stages own contiguous
blocks, including the embedding and readout on the first and last stages respectively.
No project controls a command, import or device.
"""

from __future__ import annotations

import json
import os
import re
import struct
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load, save
from tokenizers import Tokenizer

from logogram.backends.base import (
    ALL_KINDS,
    HEAD_INPUT_KINDS,
    BackendError,
    ModelBackend,
    ModelInfo,
    Patch,
    Tokenized,
    float64,
)
from logogram.backends.blocks import ARCHITECTURES, Blocks, layout, parameter_name

KINDS = (*ALL_KINDS, *HEAD_INPUT_KINDS, "neuron")
LIMIT = 512 * 1024**2


def snapshot(ref):
    from logogram.backends.hub import cached_snapshot, validate_local_weights
    from logogram.local_models import checked_folder

    if ref.source == "local":
        folder = checked_folder(ref.id, ref.sha256)
    else:
        if not re.fullmatch("[0-9a-f]{40}", ref.revision or ""):
            raise BackendError("Use a full cached model commit.")
        found = cached_snapshot(ref.id, ref.revision)
        if not found or found[0] != ref.revision:
            raise BackendError("Cache the pinned model in Logogram first.")
        folder = found[1]
    validate_local_weights(folder)
    return folder


def config(folder):
    try:
        return layout(json.loads((folder / "config.json").read_text()))
    except (KeyError, TypeError, AttributeError, ValueError, ZeroDivisionError) as exc:
        raise BackendError(f"Invalid or unsupported model configuration. {exc}") from exc


def check_precision(c, device):
    if c["stable_neox"] and device == "mps":
        raise BackendError("Pythia-70M needs float64. Choose CPU on Apple silicon or indexed CUDA.")


def weights(folder, start, end, c, device):
    check_precision(c, device)
    single = folder / "model.safetensors"
    names = (
        [single]
        if single.is_file()
        else [
            folder / name
            for name in sorted(
                set(
                    json.loads((folder / "model.safetensors.index.json").read_text())[
                        "weight_map"
                    ].values()
                )
            )
        ]
    )
    state = {}
    for name in names:
        with safe_open(name, framework="pt", device="cpu") as handle:
            for key in handle.keys():  # noqa: SIM118 - safetensors exposes keys()
                k = parameter_name(key, c["model_type"])
                if k.startswith("h."):
                    if not start <= int(k.split(".")[1]) < end or k.endswith(
                        (".attn.bias", ".masked_bias")
                    ):
                        continue
                elif k == "wte.weight":
                    if start and not (end == c["n_layer"] and c.get("tie_word_embeddings", True)):
                        continue
                elif k == "wpe.weight":
                    if start:
                        continue
                elif k in ("ln_f.weight", "ln_f.bias", "lm_head.weight"):
                    if end != c["n_layer"]:
                        continue
                else:
                    continue
                if k in state:
                    raise BackendError("Duplicate model parameter.")
                value = handle.get_tensor(key)
                state[k] = (
                    float64(value.to(device))
                    if c["stable_neox"]
                    else value.to(device=device, dtype=torch.float32)
                )
    if end == c["n_layer"] and "lm_head.weight" not in state and c.get("tie_word_embeddings", True):
        state["lm_head.weight"] = state["wte.weight"]
    return state


def check_device(device):
    if device.startswith("cuda:") and int(device.split(":")[1]) >= torch.cuda.device_count():
        raise BackendError(f"{device} is unavailable. Select a listed GPU or CPU.")
    if device == "mps" and not torch.backends.mps.is_available():
        raise BackendError("Metal is unavailable. Select CPU instead.")


class Stage(Blocks):
    def __init__(self, folder, start, end, device):
        check_device(device)
        c = config(folder)
        super().__init__(c, weights(folder, start, end, c, device), start, end, device)

    @torch.no_grad()
    def call(self, request, data):
        from logogram.backends.transformer_lens import _patch_hook

        x = data["x"].to(self.device)
        edits = defaultdict(list)
        for j, (kind, layer, fields) in enumerate(request["patches"]):
            edits[kind, layer].append(Patch(kind, layer, **{k: data[f"{j}.{k}"] for k in fields}))
        reads = set(request["reads"])
        result = {}

        def site(kind, layer, value):
            for patch in edits.pop((kind, layer), []):
                value = _patch_hook(patch)(value)
            key = f"{kind}.{layer}"
            if key in reads:
                result[key] = value
            return value

        x = self.forward(x, site, request["keep"], data.get("offset"))
        if edits:
            raise BackendError("A requested patch was never applied.")
        result["x"] = x.float() if self.end == self.c["n_layer"] and request["keep"] else x
        return result


def _encode(header, tensors):
    # A contiguous view may still share storage with a different requested site.
    if sum(t.numel() * t.element_size() for t in tensors.values()) > LIMIT:
        raise BackendError("Stage transfer too large. Reduce the batch or number of reads.")
    head = json.dumps(header).encode()
    return (
        struct.pack("!I", len(head))
        + head
        + save({k: v.detach().cpu().clone().contiguous() for k, v in tensors.items()})
    )


def _decode(raw):
    size = struct.unpack("!I", raw[:4])[0]
    header = json.loads(raw[4 : 4 + size])
    if "error" in header:
        raise BackendError(header["error"])
    return header, load(raw[4 + size :])


def _send(stream, header, tensors):
    raw = _encode(header, tensors)
    stream.write(struct.pack("!Q", len(raw)))
    stream.write(raw)
    stream.flush()


def _recv(stream):
    size = stream.read(8)
    if not size:
        raise EOFError("The stage closed the connection.")
    n = struct.unpack("!Q", size)[0]
    if n > LIMIT + 1024**2:
        raise BackendError("Oversized stage message.")
    return _decode(stream.read(n))


def worker():
    reader, writer = sys.stdin.buffer, sys.stdout.buffer
    try:
        setup = json.loads(reader.readline())
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        stage = Stage(Path(setup["folder"]), setup["start"], setup["end"], setup["device"])
        _send(writer, {}, {})
        while True:
            request, data = _recv(reader)
            _send(writer, {}, stage.call(request, data))
    except EOFError:
        return
    except BackendError as exc:
        _send(writer, {"error": str(exc)}, {})
    except Exception as exc:  # noqa: BLE001 - sanitize the worker boundary
        _send(
            writer,
            {
                "error": f"Model stage failed ({type(exc).__name__}). Check model files, shapes and available memory."
            },
            {},
        )


class Process:
    def __init__(self, folder, start, end, device):
        env = dict(
            os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", CUBLAS_WORKSPACE_CONFIG=":4096:8"
        )
        self.child = subprocess.Popen(
            [sys.executable, "-P", "-m", "logogram.backends.pipeline"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=env,
        )
        if self.child.stdin is None or self.child.stdout is None:
            self.child.kill()
            self.child.wait()
            raise RuntimeError("Could not open both worker pipes.")
        self.writer = self.child.stdin
        self.reader = self.child.stdout
        try:
            self.writer.write(
                json.dumps(dict(folder=str(folder), start=start, end=end, device=device)).encode()
                + b"\n"
            )
            self.writer.flush()
            _recv(self.reader)
        except BaseException:
            self.close()
            raise

    def call(self, request, data):
        _send(self.writer, request, data)
        return _recv(self.reader)[1]

    def close(self):
        p = self.child
        if p.poll() is None:
            p.terminate()
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
        self.writer.close()
        self.reader.close()


def validate_experiment(spec):
    if (
        spec.experiment.kind not in ("activation_patching", "ablation")
        or spec.sae
        or spec.predictions
        or spec.tokenization.chat_template
        or spec.metric.kind not in ("logit_diff", "prob_diff", "logprob_diff", "prob")
    ):
        raise BackendError(
            "Use plain-text activation patching or ablation, standard output metrics and no SAE or predictions."
        )


def check_microbatch(size):
    if size is not None and (type(size) is not int or not 1 <= size <= 4096):
        raise BackendError("Microbatch size must be an integer from 1 to 4096.")


def partition(n, devices):
    count = len(devices)
    if not 1 <= count <= min(n, 16) or not all(
        isinstance(dev, str) and re.fullmatch(r"cpu|mps|cuda:[0-9]{1,3}", dev) for dev in devices
    ):
        raise BackendError("Choose 1–16 CPU, MPS or indexed CUDA stages, at most one per layer.")
    return [(n * i // count, n * (i + 1) // count, dev) for i, dev in enumerate(devices)]


def check_stages(ref, devices):
    """Refuse a split that the cached model or this machine can't run, before a run is made."""
    c = config(snapshot(ref))
    n = c["n_layer"]
    if len(devices) > n:
        layers = f"{n} layer{'s' if n != 1 else ''}"
        stages = f"{n} stage{'s' if n != 1 else ''}"
        raise BackendError(f"This model has {layers}, so choose at most {stages}.")
    partition(n, devices)
    for device in devices:
        check_device(device)
        check_precision(c, device)


def run_waves(n, m, advance, pool):
    # A diagonal contains at most one request per worker and per row slice.
    # Drain it before raising so failed calls cannot desynchronize a pipe.
    for wave in range(n + m - 1):
        indices = range(max(0, wave - m + 1), min(wave + 1, n))
        if len(indices) == 1:
            advance(indices[0], wave - indices[0])
        else:
            pending = [pool.submit(advance, i, wave - i) for i in indices]
            wait(pending)
            for task in pending:
                task.result()


class Pipeline(ModelBackend):
    """One process per stage, or one in-process stage for reference checks."""

    def __init__(self, ref, devices, *, folder=None, stages=None, microbatch_size=None):
        super().__init__()
        check_microbatch(microbatch_size)
        self.microbatch_size = microbatch_size
        self.pool = None
        folder = folder or snapshot(ref)
        c = config(folder)
        n, h, d = c["n_layer"], c["n_head"], c["n_embd"]
        self.layout = partition(n, devices)
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        self.bos_token_id = c.get("bos_token_id")
        self.info = ModelInfo(
            id=ref.id,
            revision=ref.revision,
            source=ref.source,
            sha256=ref.sha256,
            architecture=ARCHITECTURES[c["model_type"]],
            n_layers=n,
            n_heads=h,
            d_model=d,
            d_head=c["head_width"],
            d_mlp=c.get("n_inner") or 4 * d,
            d_vocab=c["vocab_size"],
            n_ctx=c["n_positions"],
            n_params=None,
            dtype="float32",
            device="cpu",
            device_name="Pipeline coordinator",
            process_weights=False,
            site_kinds=tuple(k for k in KINDS if k != "resid_mid" or not c["parallel"]),
            backend="logogram_pipeline",
            backend_version="3",
            extra={
                "block_structure": "parallel" if c["parallel"] else "sequential",
                "n_key_value_heads": c["kv"],
                "normalization": "RMS" if c["rms"] else "LN",
                "microbatch_size": microbatch_size,
                "compute_dtype": "float64" if c["stable_neox"] else "float32",
                "pipeline": [list(b) for b in self.layout],
            },
        )
        self.stages = []
        try:
            if stages is not None:
                self.stages = stages
            else:
                for start, end, dev in self.layout:
                    self.stages.append(
                        (Stage if len(devices) == 1 else Process)(folder, start, end, dev)
                    )
            # Check every boundary, residual addition and final readout on actual weights.
            probe = torch.arange(min(4, self.info.n_ctx))[None, :] % self.info.d_vocab
            reads = [
                (k, i)
                for i in range(n)
                for k in ("resid_pre", "resid_mid", "resid_post", "attn_out", "mlp_out")
                if k in self.info.site_kinds
            ]
            logits, cache = self.logits_and_reads(probe, None, 1, reads)
            if not torch.isfinite(logits).all() or logits.shape != (1, 1, self.info.d_vocab):
                raise BackendError("Invalid model readout.")
            for i in range(n):
                pre, attn, mlp, post = (
                    cache[k, i] for k in ("resid_pre", "attn_out", "mlp_out", "resid_post")
                )
                if c["parallel"]:
                    valid = torch.equal(mlp + attn + pre, post)
                else:
                    valid = torch.equal(pre + attn, cache["resid_mid", i]) and torch.equal(
                        cache["resid_mid", i] + mlp, post
                    )
                if not valid or (i and not torch.equal(pre, cache["resid_post", i - 1])):
                    raise BackendError("Stage boundary check failed.")
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        with self.lock:
            if self.pool is not None:
                self.pool.shutdown(wait=True)
                self.pool = None
            for stage in self.stages:
                if isinstance(stage, Process):
                    stage.close()
            self.stages.clear()

    def tokenize(self, text, prepend_bos):
        enc = self.tokenizer.encode(text, add_special_tokens=False)
        ids, offsets = enc.ids, enc.offsets
        if prepend_bos:
            if self.bos_token_id is None:
                raise BackendError("No BOS token is configured.")
            ids = [self.bos_token_id, *ids]
            offsets = [(0, 0), *offsets]
        return Tokenized(ids, [self.token_str(i) for i in ids], offsets)

    def token_str(self, token_id):
        return self.tokenizer.decode([int(token_id)], skip_special_tokens=False)

    def single_token_id(self, text):
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        return ids[0] if len(ids) == 1 else None

    def logits(self, tokens, patch=None, keep=1, grad=False):
        if grad:
            raise BackendError("Pipeline stages support forward interventions only.")
        return self.logits_and_reads(tokens, patch, keep, [])[0]

    def capture(self, tokens, sites):
        return self.logits_and_reads(tokens, None, 0, sites)[1]

    def attention_pattern(self, tokens, layer):
        return self.capture(tokens, [("pattern", layer)])["pattern", layer]

    def logits_and_reads(self, tokens, patch, keep, reads):
        patches = patch if isinstance(patch, list) else [patch] if patch else []
        if any(
            p.kind not in self.info.site_kinds or not 0 <= p.layer < self.info.n_layers
            for p in patches
        ):
            raise BackendError("Unknown pipeline patch site.")
        if (
            tokens.ndim != 2
            or not len(tokens)
            or not 1 <= tokens.shape[1] <= self.info.n_ctx
            or tokens.min() < 0
            or tokens.max() >= self.info.d_vocab
        ):
            raise BackendError("Check token IDs and context length.")
        with self.lock:
            if not self.stages:
                raise BackendError("This pipeline is closed.")
            size = self.microbatch_size or len(tokens)
            spans = [slice(lo, lo + size) for lo in range(0, len(tokens), size)]
            states = [(tokens[span], {}) for span in spans]
            requests = []
            for start, end, _ in self.layout:
                fields = []
                tensors = {}
                for p in patches:
                    if start <= p.layer < end:
                        values = {k: v for k, v in vars(p).items() if isinstance(v, torch.Tensor)}
                        if any(v.ndim == 0 or len(v) != len(tokens) for v in values.values()):
                            raise BackendError("Each patch tensor needs one row per prompt.")
                        tensors.update({f"{len(fields)}.{k}": v for k, v in values.items()})
                        fields.append([p.kind, p.layer, list(values)])
                keys = {(kind, i): f"{kind}.{i}" for kind, i in reads if start <= i < end}
                requests.append(
                    ({"keep": keep, "reads": list(keys.values()), "patches": fields}, tensors, keys)
                )

            def advance(i, row):
                request, tensors, keys = requests[i]
                x, found = states[row]
                data = {k: v[spans[row]] for k, v in tensors.items()}
                result = self.stages[i].call(request, dict(data, x=x))
                for key, name in keys.items():
                    if name not in result:
                        raise BackendError("Missing pipeline activation.")
                    found[key] = result[name].cpu()
                states[row] = (result["x"].cpu(), found)

            n, m = len(self.stages), len(states)
            if n > 1 and m > 1 and self.pool is None:
                self.pool = ThreadPoolExecutor(max_workers=n)
            run_waves(n, m, advance, self.pool)
            if set(states[0][1]) != set(reads):
                raise BackendError("Missing pipeline activation.")
            if m == 1:
                return states[0]
            return torch.cat([x for x, _ in states]), {
                key: torch.cat([found[key] for _, found in states]) for key in states[0][1]
            }


if __name__ == "__main__":
    worker()
