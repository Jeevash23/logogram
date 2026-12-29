"""Specs state every choice; version 1 specs are read and say what they left out, and version 2
specs read as version 3 with its additions off. And runs that go wrong say so plainly, without
leaking this machine's paths."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from logogram.project import Project
from logogram.runner import run_spec, scrub_paths
from logogram.spec import SPEC_VERSION, Spec, invalid_text, upgrade_v1, upgrade_v2

MODEL = {
    "id": "tiny-gpt2",
    "source": "hub",
    "revision": "test",
    "sha256": None,
    "dtype": "float32",
    "device": "cpu",
    "process_weights": True,
}
LOCAL = {**MODEL, "id": "my fine-tune", "source": "local", "revision": None, "sha256": "ab" * 32}
HUB_SAE = {"repo": "a/b", "path": "", "revision": None, "source": "hub", "sha256": None}
PROJECT_SAE = {
    "repo": "my-sae",
    "path": "saes/my-sae",
    "revision": None,
    "source": "project",
    "sha256": None,
}

V1_MINIMAL = {
    "logogram_spec": 1,
    "name": "minimal",
    "model": {"id": "tiny-gpt2", "revision": "test", "device": "cpu"},
    "dataset": {"path": "datasets/ioi.jsonl"},
    "experiment": {"kind": "ablation", "baseline": {"kind": "resample", "donors": 2}},
    "scope": {"kind": "heads"},
    "statistics": {"bootstrap": 200},
}


def test_version_1_specs_list_what_they_left_out():
    spec = Spec.model_validate(V1_MINIMAL)
    assert spec.logogram_spec == 7
    filled = "\n".join(spec.upgraded_fields)
    for expected in (
        'model.dtype = "float32"',
        "model.process_weights = true",
        "tokenization",
        'metric = {"kind": "logit_diff", "normalization": "dataset_gap"}',
        "statistics.ci = 0.95",
        "statistics.seed = 0",
        "execution",
        'experiment.baseline.pool = "corrupt"',
        "experiment.baseline.seed = 0",
        'scope.position = {"kind": "all"}',
    ):
        assert expected in filled
    assert "donors" not in filled  # it was given
    # What a version 1 spec as written by Logogram 0.1 holds is complete: nothing is filled.
    dumped = spec.model_dump(mode="json")
    dumped["logogram_spec"] = 1
    assert Spec.model_validate(dumped).upgraded_fields == []


def test_version_2_specs_read_as_the_current_version_with_its_additions_off():
    v2 = Spec.model_validate(V1_MINIMAL).model_dump(mode="json")
    v2["logogram_spec"] = 2
    del v2["tokenization"]["chat_template"], v2["model"]["source"], v2["model"]["sha256"]
    steering = {
        "kind": "steering",
        "apply_to": "corrupt",
        "coefficients": [1.0],
        "train_fraction": 0.5,
        "seed": 0,
        "control": False,
    }
    for experiment in (v2["experiment"], steering):
        spec = Spec.model_validate({**v2, "experiment": experiment})
        assert spec.logogram_spec == 7 and spec.upgraded_fields == []
        assert spec.tokenization.chat_template is None
        assert (spec.model.source, spec.model.sha256) == ("hub", None)
    assert spec.experiment.model_dump() == {
        **steering,
        "direction": {"kind": "mean_difference"},
        "continuations": None,
    }
    before = json.loads(json.dumps(v2))
    upgrade_v2(v2)
    assert v2 == before  # the input is left as it was


def test_version_3_specs_read_with_a_published_sae_and_the_logit_lens():
    v3 = Spec.model_validate(V1_MINIMAL).model_dump(mode="json")
    v3["logogram_spec"] = 3
    v3["sae"] = {"repo": "a/b", "path": "blocks.1.hook_resid_pre", "revision": None}
    v3["predictions"] = {
        "method": "final_norm_logit_lens",
        "prompt_index": 0,
        "which": "clean",
        "position": {"kind": "last"},
        "top_k": 5,
    }
    before = json.loads(json.dumps(v3))
    spec = Spec.model_validate(v3)
    assert v3 == before  # the input is left as it was
    assert spec.logogram_spec == 7 and spec.upgraded_fields == []
    assert spec.sae is not None and (spec.sae.source, spec.sae.sha256) == ("hub", None)
    assert spec.predictions is not None and spec.predictions.lens is None
    # Version 4 states them.
    full = spec.model_dump(mode="json")
    for section, key in (("sae", "source"), ("sae", "sha256"), ("predictions", "lens")):
        data = json.loads(json.dumps(full))
        del data[section][key]
        with pytest.raises(ValidationError, match="Field required"):
            Spec.model_validate(data)


def test_specs_must_state_every_choice():
    full = Spec.model_validate(V1_MINIMAL).model_dump(mode="json")
    assert Spec.model_validate(full).upgraded_fields == []
    for path in (
        ("metric",),
        ("statistics", "seed"),
        ("statistics", "cluster"),
        ("execution",),
        ("tokenization",),
        ("tokenization", "chat_template"),
        ("model", "dtype"),
        ("model", "revision"),
        ("model", "source"),
        ("model", "sha256"),
        ("dataset", "limit"),
        ("experiment", "baseline", "donors"),
        ("scope", "position"),
    ):
        data = json.loads(json.dumps(full))
        target = data
        for key in path[:-1]:
            target = target[key]
        del target[path[-1]]
        with pytest.raises(ValidationError, match="Field required"):
            Spec.model_validate(data)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            {"dataset": {"path": "/srv/data/ioi.jsonl", "sha256": None, "limit": None}},
            "inside the project",
        ),
        (
            {"dataset": {"path": "../ioi.jsonl", "sha256": None, "limit": None}},
            "inside the project",
        ),
        (
            {"dataset": {"path": "C:/data/ioi.jsonl", "sha256": None, "limit": None}},
            "inside the project",
        ),
        ({"sae": {**HUB_SAE, "path": "../../x"}}, "inside the project"),
        ({"sae": {**HUB_SAE, "revision": "../../etc"}}, "commit, tag or branch"),
        ({"sae": {**HUB_SAE, "sha256": "0" * 64}}, "pinned by its revision"),
        ({"sae": {**PROJECT_SAE, "path": "saes/other"}}, "set sae.path to saes/my-sae"),
        ({"sae": {**PROJECT_SAE, "revision": "main"}}, "has no revisions"),
        ({"sae": {**PROJECT_SAE, "sha256": "AB" * 32}}, "64 lowercase hex digits"),
        ({"sae": {**PROJECT_SAE, "repo": "../x", "path": "saes/../x"}}, "letters, digits"),
        ({"metric": {"kind": "kl", "normalization": "dataset_gap"}}, "target"),
        (
            {
                "statistics": {
                    "bootstrap": 200,
                    "ci": 0.95,
                    "seed": -1,
                    "cluster": None,
                    "cross": None,
                }
            },
            "greater than or equal",
        ),
        (
            {
                "statistics": {
                    "bootstrap": 200,
                    "ci": 0.95,
                    "seed": 2**40,
                    "cluster": None,
                    "cross": None,
                }
            },
            "less than",
        ),
        (
            {
                "statistics": {
                    "bootstrap": 200,
                    "ci": 0.95,
                    "seed": 0,
                    "cluster": "a b",
                    "cross": None,
                }
            },
            "meta",
        ),
        ({"model": {**MODEL, "device": "cuda:x"}}, "cuda:N"),
        ({"model": {**MODEL, "device": "gpu"}}, "cuda:N"),
        ({"model": {**MODEL, "sha256": "0" * 64}}, "pinned by its revision"),
        ({"model": {**MODEL, "source": "local"}}, "hash of its files"),
        ({"model": {**MODEL, "source": "local", "sha256": "A" * 64}}, "hash of its files"),
        ({"model": {**LOCAL, "revision": "main"}}, "no revisions"),
        ({"model": {**LOCAL, "id": "runs/step-1000"}}, "without slashes"),
        (
            {
                "tokenization": {
                    "prepend_bos": True,
                    "chat_template": {"kind": "user_turn", "system": None},
                }
            },
            "the template writes the beginning",
        ),
        (
            {
                "tokenization": {
                    "prepend_bos": False,
                    "chat_template": {"kind": "assistant_prefix", "system": None, "user": ""},
                }
            },
            "at least 1 character",
        ),
        (
            {
                "experiment": {
                    "kind": "steering",
                    "apply_to": "corrupt",
                    "direction": {"kind": "sae_feature", "feature": 3},
                    "coefficients": [1.0],
                    "train_fraction": 0.5,
                    "seed": 0,
                    "control": False,
                    "continuations": None,
                }
            },
            "the SAE they belong to",
        ),
    ],
)
def test_specs_are_checked(change, message):
    data = {**Spec.model_validate(V1_MINIMAL).model_dump(mode="json"), **change}
    with pytest.raises(ValidationError, match=message):
        Spec.model_validate(data)


def test_a_local_model_on_one_of_several_gpus_is_a_valid_spec():
    data = {**Spec.model_validate(V1_MINIMAL).model_dump(mode="json"), "model": LOCAL}
    data["model"]["device"] = "cuda:1"
    spec = Spec.model_validate(data)
    assert (spec.model.source, spec.model.device) == ("local", "cuda:1")


def test_attribution_patching_states_its_method():
    base = Spec.model_validate(V1_MINIMAL).model_dump(mode="json")
    ok = {"kind": "attribution_patching", "direction": "clean_to_corrupt"}
    for experiment, error in [
        ({**ok, "method": "integrated_gradients", "steps": None}, "steps"),
        ({**ok, "method": "gradient", "steps": 8}, "no steps"),
        ({**ok, "method": "integrated_gradients", "steps": 1}, "greater than or equal"),
    ]:
        with pytest.raises(ValidationError, match=error):
            Spec.model_validate({**base, "experiment": experiment})
    # Version 1 attribution patching was the single gradient.
    old = {**V1_MINIMAL, "experiment": ok}
    assert Spec.model_validate(old).experiment.method == "gradient"


def test_a_version_1_run_says_what_it_assumed(tiny_backend, project):
    spec = Spec.model_validate(V1_MINIMAL)
    outcome = run_spec(spec, project, backend=tiny_backend)
    assert outcome.status == "finished", outcome.manifest.get("error")
    assert "This spec is version 1" in outcome.summary["warnings"][0]
    assert "statistics.seed = 0" in outcome.summary["warnings"][0]
    saved = json.loads((outcome.folder / "spec.json").read_text(encoding="utf-8"))
    assert saved["logogram_spec"] == 7 and saved["statistics"]["cluster"] is None


def test_a_spec_of_a_newer_version_says_to_update(tmp_path):
    newer = tmp_path / "spec.json"
    newer.write_text(json.dumps({"logogram_spec": SPEC_VERSION + 1, "name": "From the future"}))
    says = (
        f"This spec is version {SPEC_VERSION + 1}, made by a newer Logogram. This one reads "
        f"versions up to {SPEC_VERSION}. Update Logogram to open it."
    )
    with pytest.raises(ValueError) as refused:
        Spec.from_path(newer)
    assert str(refused.value) == says
    # So does the server, which gets a spec as data.
    with pytest.raises(ValidationError) as sent:
        Spec.model_validate(json.loads(newer.read_text()))
    assert invalid_text(sent.value) == says
    # The history says the same, and doesn't suggest deleting a run that is fine.
    project = Project.create(tmp_path / "projects", "Newer")
    folder = project.root / "experiments" / "newer"
    folder.mkdir(parents=True)
    newer.rename(folder / "spec.json")
    (listing,) = project.list_runs()
    assert listing.damaged and listing.error == says


def test_upgrading_never_changes_the_input():
    data = json.loads(json.dumps(V1_MINIMAL))
    upgrade_v1(data)
    assert data == V1_MINIMAL


# -- runs that go wrong --------------------------------------------------------------------------


def test_values_that_are_not_finite_are_refused(tiny_backend, project, spec_factory, monkeypatch):
    original = tiny_backend.logits

    def overflowing(tokens, patch=None, keep=1):
        return original(tokens, patch, keep) * float("nan")

    monkeypatch.setattr(tiny_backend, "logits", overflowing)
    outcome = run_spec(spec_factory(), project, backend=tiny_backend)
    assert outcome.status == "failed"
    assert "aren't finite numbers" in outcome.manifest["error"]


def test_patched_values_that_are_not_finite_are_reported(
    tiny_backend, project, spec_factory, monkeypatch
):
    original = tiny_backend.logits

    def overflowing(tokens, patch=None, keep=1):
        logits = original(tokens, patch, keep)
        return logits * float("nan") if patch is not None else logits

    monkeypatch.setattr(tiny_backend, "logits", overflowing)
    outcome = run_spec(spec_factory(), project, backend=tiny_backend)
    assert outcome.status == "finished"
    assert any("aren't finite numbers" in w for w in outcome.summary["warnings"])
    assert all(site["effect"]["mean"] is None for site in outcome.summary["sites"])


def test_running_out_of_memory_in_a_run_says_what_to_change(
    tiny_backend, project, spec_factory, monkeypatch
):
    import logogram.runner as runner

    def exhausted(*args, **kwargs):
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")

    monkeypatch.setattr(runner, "run_experiment", exhausted)
    outcome = run_spec(spec_factory(), project, backend=tiny_backend)
    assert outcome.status == "failed"
    assert "execution.batch_size" in outcome.manifest["error"]
    assert "Tried to allocate" not in outcome.manifest["error"]


def test_failed_runs_never_record_this_machines_paths(tiny_backend, project, spec_factory):
    home = str(Path.home())

    def broken(ref):
        raise RuntimeError(
            f"Unrecognized model in {home}/.cache/huggingface/hub/models--x/snapshots/abc "
            f"(project at {project.root})"
        )

    other = spec_factory(model={"id": "other/model", "revision": "test", "device": "cpu"})
    outcome = run_spec(other, project, provider=broken)
    assert outcome.status == "failed"
    written = "".join(
        p.read_text(encoding="utf-8") for p in outcome.folder.iterdir() if p.suffix == ".json"
    )
    assert home not in written and str(project.root) not in written
    assert "<project>" in outcome.manifest["error"]


def test_scrubbing_paths():
    home = str(Path.home())
    text = scrub_paths(f"open {home}/a and /tmp/proj/b", "/tmp/proj")
    assert text == "open ~/a and <project>/b"
    assert scrub_paths("nothing here", None) == "nothing here"


def test_reproduction_checks_skip_what_a_version_does_not_measure():
    import pyarrow as pa

    from logogram.results import largest_change

    a = pa.table(
        {
            "site": [0, 0],
            "prompt": [0, 1],
            "delta": [0.5, 0.25],
            "effect": [1.0, 0.5],
            "patched_logit_diff": [1.0, 2.0],
        }
    )
    b = pa.table(
        {
            "site": [0, 0],
            "prompt": [0, 1],
            "delta": [0.5, 0.25],
            "effect": [1.0, 0.5],
            "patched_logit_diff": [np.nan, np.nan],
            "patched_metric": [3.0, 4.0],
        }
    )
    assert largest_change(a, b) == 0.0
    c = b.set_column(2, "delta", pa.array([0.5, 0.75]))
    assert largest_change(a, c) == pytest.approx(0.5)
