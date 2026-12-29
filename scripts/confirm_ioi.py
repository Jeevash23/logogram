"""Run a small, offline GPT-2 or Pythia experiment with disjoint IOI templates.

Run from the repository root with the selected pinned model cached locally.
Choose heads by absolute gradient estimates on 32 discovery pairs. Patch them
on 32 new pairs and compare their joint intervention with eight layer-matched
sets. Repeat with a different corruption as a separate sensitivity analysis.
This is a worked example. The two tests share clean prompts and are not independent.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import logogram as lg
from logogram.datasets import file_sha256, write_dataset
from logogram.gallery import example_spec
from logogram.ioi import generate_ioi
from logogram.project import Project

# Fixed before confirmation: same sign as the screening estimate and Holm p < 0.05
# across the three individual patches, separately within each corruption.
TOP = 3
ALPHA = 0.05
CONTROLS = {"n": 8, "match": "layer", "seed": 42}


def describe(run):
    if not run.summary:
        raise ValueError(f"Missing summary for {run.id}")
    return {
        "dataset_sha256": run.spec.dataset.sha256,
        "n": run.summary["n_prompts"],
        "baseline": run.summary["baseline"],
        "warnings": run.summary["warnings"],
        "wall_time_s": run.manifest.get("wall_time_s"),
        "sites": [
            {key: site[key] for key in ("label", "effect", "delta", "sign_flips", "p_holm")}
            for site in run.summary["sites"]
        ],
    }


def confirmation_pairs(corruption, single_token=None):
    # ABC draws extra names. Reset the generator for each pair to keep the subsequent
    # clean prompts, labels and positions identical across the two corruptions.
    return [
        generate_ioi(
            1,
            seed=73 + i,
            templates=["working", "walked", "met", "reached"],
            patterns=["ABBA" if i % 2 == 0 else "BABA"],
            corruption=corruption,
            single_token=single_token,
        )[0].model_copy(update={"id": f"confirmation-{i:05d}"})
        for i in range(32)
    ]


def experiment(parent: Path, model: str = "gpt2"):
    project = Project.create(parent, "IOI confirmation")
    _, example = example_spec("ioi-gpt2")
    spec = example.model_dump(mode="json")
    spec["model"]["device"] = "cpu"
    single_token = None
    if model == "pythia-410m":
        from transformers import AutoTokenizer

        spec["model"].update(
            id="EleutherAI/pythia-410m", revision="9879c9b5f8bea9051dcb0e68dff21493d67e9d4f"
        )
        tokenizer = AutoTokenizer.from_pretrained(
            spec["model"]["id"], revision=spec["model"]["revision"], local_files_only=True
        )

        def fits(text):
            return len(tokenizer.encode(text, add_special_tokens=False)) == 1

        single_token = fits
    spec["gate"] = {"min_gap": 0.5, "min_correct": 0.6, "gap_direction": "clean_higher"}
    spec["name"] = "Discovery by gradient"
    spec["notes"] = (
        "Rank by absolute gradient estimate. For each of the three frozen heads require "
        "the same sign and Holm p < 0.05 under exact patching, within each corruption. "
        "Flip is primary. ABC is a sensitivity check on the same clean prompts."
    )
    spec["experiment"] = {
        "kind": "attribution_patching",
        "direction": "clean_to_corrupt",
        "method": "gradient",
        "steps": None,
    }
    path = project.dataset_file("discovery.jsonl")
    write_dataset(
        path,
        generate_ioi(32, seed=42, single_token=single_token, templates=["went", "got", "arrived"]),
    )
    spec["dataset"].update(path="datasets/discovery.jsonl", sha256=file_sha256(path))
    discovery = lg.run(spec, project)
    screening = describe(discovery)
    ranked = sorted(screening["sites"], key=lambda s: -abs(s["effect"]["mean"]))[:TOP]
    screening["sites"] = ranked
    for estimate in ranked:
        estimate.pop("sign_flips")  # No actual intervention during screening.
    report = {"discovery": screening, "model": spec["model"], "statistics": spec["statistics"]}
    samples = {key: confirmation_pairs(key, single_token) for key in ("flip", "abc")}
    for first, second in zip(samples["flip"], samples["abc"], strict=True):
        if (first.clean, first.answer, first.distractor) != (
            second.clean,
            second.answer,
            second.distractor,
        ):
            raise ValueError("The sensitivity check must hold the clean prompts fixed.")
    for corruption, pairs in samples.items():
        name = f"confirmation-{corruption}.jsonl"
        write_dataset(project.dataset_file(name), pairs)
        exact = lg.verify_run(discovery, top=TOP, dataset=name, require_new_templates=True)
        measured = describe(exact)
        for estimate, patch in zip(ranked, measured["sites"], strict=True):
            if estimate["label"] != patch["label"]:
                raise ValueError("Frozen head identities changed.")
            patch["same_sign_and_holm_below_005"] = (
                patch["p_holm"] is not None
                and patch["p_holm"] < ALPHA
                and estimate["effect"]["mean"] * patch["effect"]["mean"] > 0
            )
        joint = exact.spec.model_dump(mode="json")
        joint["scope"] = {
            "kind": "site_sets",
            "universe": None,
            "singles": False,
            "controls": CONTROLS,
            "sets": [
                {"label": "Frozen heads", "sites": joint["scope"]["sites"], "complement": False}
            ],
        }
        joint["name"] = f"Joint patch and matched controls ({corruption})"
        joint["notes"] = "Descriptive random controls. No significance test of the joint effect."
        controls = lg.run(joint, project, model=discovery.model)
        report[corruption] = {
            "individual": measured,
            "joint_and_controls": describe(controls),
            "selection": exact.manifest["derived_from"]["change"],
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, help="Keep a new project here, including all runs.")
    parser.add_argument("--model", choices=["gpt2", "pythia-410m"], default="gpt2")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        print(
            json.dumps(
                experiment(args.parent or Path(folder), args.model), indent=2, allow_nan=False
            )
        )


if __name__ == "__main__":
    main()
