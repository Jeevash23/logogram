"""Compare independent GPT-2 forwards, sharded patches and graph accounting offline."""

from __future__ import annotations

import hashlib
import json
import time

import pytest
import torch
from safetensors.torch import load_file

import logogram as lg
from logogram.backends.base import BackendError, Cancelled, Patch
from logogram.backends.pipeline import Pipeline, partition
from logogram.cross_layer import GraphSettings, graph
from logogram.datasets import file_sha256

OPTIONS = dict(prompt=0, features=8, active=2, steps=12, seed=42, fit_pairs=7)


@pytest.fixture
def pinned(monkeypatch, tiny_model_dir, project, spec_factory):
    monkeypatch.setattr("logogram.backends.pipeline.snapshot", lambda ref: tiny_model_dir)
    return spec_factory(
        dataset={
            "path": "datasets/ioi.jsonl",
            "sha256": file_sha256(project.dataset_file("ioi.jsonl")),
        }
    )


def test_raw_stages_agree_with_transformers_and_close(
    pinned, tiny_model_dir, project, spec_factory
):
    from transformers import GPT2LMHeadModel

    with Pipeline(pinned.model, ["cpu", "cpu"]) as shards:
        workers = [s.child for s in shards.stages]
        tokens = torch.tensor([[0, 4, 8, 2], [0, 4, 7, 2]])
        reference = GPT2LMHeadModel.from_pretrained(
            tiny_model_dir, local_files_only=True, use_safetensors=True, attn_implementation="eager"
        ).eval()
        with torch.no_grad():
            expected = reference(tokens).logits
        assert torch.allclose(shards.logits(tokens, keep=4), expected, atol=1e-4)
        keys = [("head", 0), ("resid_pre", 1), ("resid_post", 1)]
        acts = shards.capture(tokens, keys)
        restored = shards.logits(tokens[1:], Patch("resid_pre", 1, acts["resid_pre", 1][:1]))
        assert torch.allclose(restored, expected[:1, -1:], atol=1e-4)
        with Pipeline(pinned.model, ["cpu"]) as local:
            edit = Patch("head", 0, acts["head", 0][:1, :, 0], heads=torch.tensor([0]))
            assert torch.allclose(
                local.logits(tokens[1:], edit), shards.logits(tokens[1:], edit), atol=1e-6
            )
            ablation = spec_factory(experiment={"kind": "ablation", "baseline": {"kind": "zero"}})
            reference_run = lg.run(lg.with_model(ablation, local), project, model=local)
            sharded_run = lg.run(lg.with_model(ablation, shards), project, model=shards)
            assert sharded_run.summary["sites"] == reference_run.summary["sites"]
        result = lg.run(lg.with_model(pinned, shards), project, model=shards)
        assert result.manifest["model"]["pipeline"] == [[0, 1, "cpu"], [1, 2, "cpu"]]
        assert lg.load_run(project, result.id).status == "finished"
    assert all(p.poll() is not None for p in workers)
    with pytest.raises(BackendError, match="closed"):
        shards.logits(tokens)


def test_native_graph_reconstructs_and_replays(pinned, project, tmp_path):
    checkpoint = tmp_path / "clt.safetensors"
    data = lg.cross_layer_graph(pinned, project, **OPTIONS, save_weights=checkpoint)
    meta = data["metadata"]
    assert meta["fit_compute_dtype"] == meta["compute_dtype"] == "float32"
    assert meta["transcoder_sha256"] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert 0 not in meta["training_indices"] and len(meta["training_indices"]) == 7
    assert data == lg.cross_layer_graph(pinned, project, **OPTIONS, weights=checkpoint)
    assert meta["intervention"] and meta["max_reconstruction_error"] < 1e-4
    nodes = {n["node_id"]: n for n in data["nodes"]}
    incoming = dict.fromkeys(nodes, 0.0)
    for edge in data["links"]:
        u, v = nodes[edge["source"]], nodes[edge["target"]]
        assert u["ctx_idx"] <= v["ctx_idx"]
        incoming[v["node_id"]] += edge["weight"]
        if "feature" in u and "feature" in v:
            assert int(u["layer"]) < int(v["layer"])
    for key, node in nodes.items():
        if "feature" in node:
            assert incoming[key] == pytest.approx(node["preactivation"], abs=1e-4)
    assert incoming["answer − distractor"] == pytest.approx(meta["logit_gap"], abs=1e-4)
    bank = load_file(checkpoint)
    assert bank["decoder"][0, :, 1].abs().sum() > 0
    assert bank["decoder"][1, :, 0].count_nonzero() == 0
    assert json.dumps(data, allow_nan=False)
    with pytest.raises(ValueError, match="do not match"):
        lg.cross_layer_graph(pinned, project, **{**OPTIONS, "seed": 10}, weights=checkpoint)
    with pytest.raises(ValueError, match="held-out"):
        lg.cross_layer_graph(pinned, project, **{**OPTIONS, "prompt": 1}, weights=checkpoint)
    second = lg.cross_layer_graph(pinned, project, **{**OPTIONS, "prompt": 10}, weights=checkpoint)
    assert second["metadata"]["transcoder_sha256"] == meta["transcoder_sha256"]
    assert second["metadata"]["prompt_tokens"] != meta["prompt_tokens"]
    project.dataset_file("ioi.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="pinned dataset"):
        lg.cross_layer_graph(pinned, project, **OPTIONS)


def test_graph_cancellation_and_invalid_inputs(pinned, project, tmp_path):
    def cancel(*args):
        raise Cancelled()

    damaged = tmp_path / "damaged.safetensors"
    damaged.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="checkpoint"):
        lg.cross_layer_graph(pinned, project, **OPTIONS, weights=damaged)
    path = tmp_path / "partial.safetensors"
    with pytest.raises(Cancelled):
        graph(project, pinned, GraphSettings(**OPTIONS), progress=cancel, save_weights=path)
    assert not path.exists()
    with pytest.raises(ValueError, match="Active"):
        lg.cross_layer_graph(pinned, project, **{**OPTIONS, "features": 2, "active": 3})
    for devices in [[], ["cpu"] * 3, ["remote"]]:
        with pytest.raises(BackendError):
            partition(2, devices)


@pytest.mark.parametrize("family", ["gpt_neox", "llama", "qwen2", "qwen3"])
def test_family_pipeline_and_cross_layer(family, monkeypatch, project, spec_factory, tmp_path):
    from transformers import AutoModelForCausalLM

    from conftest import TINY_ARCHITECTURES, build_tiny_architecture

    if family == "qwen3":
        monkeypatch.setitem(
            TINY_ARCHITECTURES, family, dict(model_type=family, num_key_value_heads=2, head_dim=16)
        )
    path = tmp_path / "weights"
    build_tiny_architecture(path, family, initializer_range=0.07)
    monkeypatch.setattr("logogram.backends.pipeline.snapshot", lambda ref: path)
    spec = spec_factory(
        dataset={
            "path": "datasets/ioi.jsonl",
            "sha256": file_sha256(project.dataset_file("ioi.jsonl")),
        }
    )
    stock = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, use_safetensors=True, attn_implementation="eager"
    ).eval()
    tokens = torch.tensor([[0, 2, 7, 4], [0, 2, 8, 4]])
    with torch.no_grad(), Pipeline(spec.model, ["cpu", "cpu"]) as model:
        expected = stock(tokens, use_cache=False).logits
        torch.testing.assert_close(model.logits(tokens, keep=4), expected, atol=1e-4, rtol=1e-5)
        reads = model.capture(tokens, [("k", 0), ("head", 0), ("mlp_out", 1), ("resid_post", 0)])
        assert reads["k", 0].shape[2] == (4 if family == "gpt_neox" else 2)
        assert ("resid_mid" in model.info.site_kinds) == (family != "gpt_neox")
        restored = model.logits(tokens[1:], Patch("resid_post", 0, reads["resid_post", 0][:1]))
        torch.testing.assert_close(restored, expected[:1, -1:], atol=1e-4, rtol=1e-5)

        def patch(module, inputs, out):
            return out[:1].expand_as(out)

        layers = stock.gpt_neox.layers if family == "gpt_neox" else stock.model.layers
        handle = layers[1].mlp.register_forward_hook(patch)
        try:
            patched = stock(tokens, use_cache=False).logits[1:, -1:]
        finally:
            handle.remove()
        actual = model.logits(tokens[1:], Patch("mlp_out", 1, reads["mlp_out", 1][:1]))
        torch.testing.assert_close(actual, patched, atol=1e-4, rtol=1e-5)
    out = tmp_path / "dictionary.safetensors"
    g = lg.cross_layer_graph(spec, project, **OPTIONS, save_weights=out)
    assert g["metadata"]["max_reconstruction_error"] < 1e-4
    assert g["metadata"]["intervention"]
    assert g == lg.cross_layer_graph(spec, project, **OPTIONS, weights=out)


def test_unsupported_variants_are_rejected():
    from logogram.backends.blocks import layout

    llama = dict(
        model_type="llama",
        num_hidden_layers=2,
        hidden_size=32,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=128,
        vocab_size=1024,
    )
    for update in [
        {"model_type": "gemma2"},
        {"rope_scaling": {"rope_type": "dynamic"}},
        {"num_key_value_heads": 3},
        {"use_sliding_window": True},
        {"layer_types": ["sliding_attention"]},
        {"quantization_config": {"bits": 4}},
        {"hidden_act": "relu"},
    ]:
        with pytest.raises(ValueError):
            layout({**llama, **update})
    for bad in ["cuda", "cuda:-1", "cuda:00000", "mps:1", 0, None]:
        with pytest.raises(BackendError):
            partition(2, ["cpu", bad])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_checkpoint_crosses_devices(pinned, project, tmp_path):
    file = tmp_path / "gpu.safetensors"
    gpu = lg.cross_layer_graph(pinned, project, device="cuda:0", save_weights=file, **OPTIONS)
    cpu = lg.cross_layer_graph(pinned, project, weights=file, **OPTIONS)
    assert cpu["metadata"]["device"] == "cpu"
    assert cpu["metadata"]["fit_device"] == "cuda:0"
    assert gpu["metadata"]["transcoder_sha256"] == cpu["metadata"]["transcoder_sha256"]
    assert gpu["metadata"]["logit_gap"] == pytest.approx(cpu["metadata"]["logit_gap"], abs=0.001)


@pytest.mark.parametrize("size", [0, -1, True, 1.5, "4", 4097])
def test_bad_microbatch_size(pinned, size):
    with pytest.raises(BackendError, match="Microbatch"):
        Pipeline(pinned.model, ["cpu", "cpu"], microbatch_size=size)
    with pytest.raises(ValueError):
        lg.load_spec(
            {
                **pinned.model_dump(mode="json"),
                "execution": {"batch_size": 8, "microbatch_size": size},
            }
        )


def test_microbatch_overlap_and_order(pinned, tiny_model_dir):
    from threading import Barrier

    from logogram.backends.pipeline import Stage

    tokens = torch.tensor([[0, i, 6, i + 1] for i in range(1, 6)])
    keys = [("head", 0), ("resid_post", 1), ("neuron", 1)]
    mask = torch.zeros_like(tokens, dtype=torch.bool)
    mask[1::2, 2] = True
    with Pipeline(pinned.model, ["cpu"]) as whole:
        reads = whole.capture(tokens, keys)
        edits = [
            Patch(
                "head",
                0,
                reads["head", 0].flip(0)[:, 0, 0],
                heads=torch.tensor([0, 1, 0, 1, 0]),
                positions=torch.tensor([3, 1, 2, 1, 3]),
            ),
            Patch(
                "neuron",
                1,
                torch.arange(5).float(),
                neurons=torch.arange(5),
                positions=torch.tensor([1, 1, 1, 1, 1]),
            ),
            Patch("resid_post", 1, reads["resid_post", 1].flip(0), mask=mask),
        ]
        expected, acts = whole.logits_and_reads(tokens, edits, 4, keys)
    stages = [Stage(tiny_model_dir, i, i + 1, "cpu") for i in range(2)]
    with Pipeline(pinned.model, ["cpu", "cpu"], stages=stages, microbatch_size=2) as split:
        barrier = Barrier(2, timeout=10)
        calls = [[], []]

        def wrap(i, forward):
            def step(req, data):
                calls[i].append(len(data["x"]))
                if len(calls[i]) == 2 - i:
                    barrier.wait()
                return forward(req, data)

            return step

        for i, stage in enumerate(stages):
            stage.call = wrap(i, stage.call)
        actual, measured = split.logits_and_reads(tokens, edits, 4, keys)
        assert calls == [[2, 2, 1], [2, 2, 1]]
        torch.testing.assert_close(expected, actual)
        for key in keys:
            torch.testing.assert_close(acts[key], measured[key])
        assert torch.equal(actual, split.logits(tokens, edits, keep=4))
        with pytest.raises(BackendError, match="row"):
            split.logits(tokens, Patch("resid_post", 1, acts["resid_post", 1][:1]))
    assert split.pool is None


def test_microbatch_saved_in_run(pinned, project):
    result = lg.distributed_run(pinned, project, devices=["cpu", "cpu"], microbatch_size=3)
    assert result.manifest["model"]["microbatch_size"] == 3
    assert result.manifest["model"]["compute_dtype"] == "float32"
    spec = lg.load_spec(project.run_dir(result.id) / "spec.json")
    assert spec.execution.microbatch_size == 3
    from logogram.report import methods_text

    description = methods_text(spec, result.summary, result.manifest, result.id)
    assert "slices of up to 3 rows" in description and "layers 1–1 on cpu" in description
    assert "microbatch_size" not in pinned.model_dump()["execution"]


def test_pythia_precision_policy():
    from logogram.backends.blocks import layout
    from logogram.backends.pipeline import weights

    cfg = dict(
        model_type="gpt_neox",
        num_hidden_layers=6,
        hidden_size=512,
        num_attention_heads=8,
        intermediate_size=2048,
        max_position_embeddings=2048,
        vocab_size=50304,
    )
    assert not layout(dict(cfg, num_hidden_layers=12))["stable_neox"]
    assert layout(cfg)["stable_neox"]
    with pytest.raises(BackendError, match="float64"):
        weights(None, 0, 1, cfg, "mps")


@pytest.fixture
def served(project, tiny_backend, tmp_path, monkeypatch):
    """The app with the test project open and the tiny model loaded."""
    from fastapi.testclient import TestClient

    from logogram.server.app import create_app
    from logogram.server.security import SecurityConfig

    monkeypatch.setattr("platformdirs.user_config_path", lambda *a, **k: tmp_path / "config")
    monkeypatch.setattr("logogram.project.config_dir", lambda: tmp_path / "config")
    app = create_app(SecurityConfig(token="t" * 32, port=8765), serve_web=False)
    state = app.state.logogram
    state.backend, state.model_status = tiny_backend, {"state": "ready"}
    client = TestClient(app, base_url="http://127.0.0.1:8765")
    client.headers.update(
        {"authorization": "Bearer " + "t" * 32, "origin": "http://127.0.0.1:8765"}
    )
    assert client.post("/api/projects/open", json={"path": str(project.root)}).status_code == 200
    return client, state


def test_a_distributed_replay_records_its_source_and_what_it_changed(
    pinned, project, tiny_backend, served
):
    client, state = served
    source = lg.run(pinned, project, model=tiny_backend)
    body = {"devices": ["cpu", "cpu"], "microbatch_size": 4}
    started = client.post(f"/api/runs/{source.id}/pipeline", json=body)
    assert started.status_code == 200, started.text
    deadline = time.monotonic() + 60
    while state.job.status == "running" and time.monotonic() < deadline:
        time.sleep(0.05)
    replay = lg.load_run(project, started.json()["run_id"])
    assert replay.status == "finished", replay.manifest
    derived = replay.manifest["derived_from"]
    assert (derived["run"], derived["kind"]) == (source.id, "rerun")
    assert derived["change"] == (
        "Split over 2 layer stages (cpu, cpu), in float32 with raw weights, in slices of up to "
        "4 rows"
    )
    # The notice says what the replay changed, and doesn't send the reader to check the device.
    found = client.get(f"/api/runs/{replay.id}/reproduction").json()
    assert found["change"] == derived["change"]
    assert not found["identical"]
    assert found["text"].startswith(
        f"{derived['change']}, so its values can differ from {source.id}. The largest change"
    )
    assert "Check the device" not in found["text"]
    # What the split schedule can't run is refused before a run is made.
    runs = len(project.list_runs())
    sweep = {"run": replay.id, "field": "statistics.seed", "values": [0, 1]}
    for refused in (
        client.get(f"/api/runs/{replay.id}/sweep-fields"),
        client.post("/api/sweeps/plan", json=sweep),
        client.post("/api/sweeps", json=sweep),
    ):
        assert refused.status_code == 400, refused.text
        assert "Sweep the run it was replayed from" in refused.json()["error"]
    for route, sent, says in (
        ("robustness", {"dtype": "bfloat16"}, "pipeline microbatches"),
        ("rerun", {}, "More → Distributed replay…"),
        ("verify", {"circuit": True, "top": 1}, "pipeline microbatches"),
    ):
        refused = client.post(f"/api/runs/{replay.id}/{route}", json=sent)
        assert refused.status_code == 400 and says in refused.json()["error"], refused.text
    from logogram.robustness import RobustnessError, robustness_spec

    with pytest.raises(RobustnessError, match="pipeline microbatches"):
        robustness_spec(replay.spec, dtype="bfloat16")
    assert len(project.list_runs()) == runs


def test_a_distributed_replay_refuses_stages_that_cannot_run(
    pinned, project, tiny_backend, served, monkeypatch
):
    client, _ = served
    source = lg.run(pinned, project, model=tiny_backend)
    monkeypatch.setattr("torch.cuda.device_count", lambda: 1)
    monkeypatch.setattr("torch.backends.mps.is_available", lambda: False)
    for devices, says in (
        (["cpu"] * 3, "This model has 2 layers, so choose at most 2 stages."),
        (["cpu", "cuda:4"], "cuda:4 is unavailable"),
        (["cpu", "mps"], "Metal is unavailable"),
    ):
        refused = client.post(f"/api/runs/{source.id}/pipeline", json={"devices": devices})
        assert refused.status_code == 400 and says in refused.json()["error"], refused.text
    assert [r.id for r in project.list_runs()] == [source.id]
