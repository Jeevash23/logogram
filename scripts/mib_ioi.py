"""Offline public MIB IOI compatibility check. No private evaluation or leaderboard score.

Read two local JSON files in Hugging Face datasets-server rows format. Use the
S2 name-flip counterfactual, with the original answer and distractor. Assign
whole templates by sorted ID before measuring any effects.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

os.environ["HF_HUB_OFFLINE"] = "1"

import logogram as lg
from logogram.datasets import PromptRecord, file_sha256, write_dataset
from logogram.fileio import DATASET_LIMIT, read_limited
from logogram.gallery import example_spec
from logogram.project import Project


def records(path: Path) -> tuple[list[PromptRecord], str]:
    content = read_limited(path, DATASET_LIMIT, "Use a smaller public split.")
    data = json.loads(content)
    pairs = []
    for entry in data["rows"]:
        row = entry["row"]
        alt = row["s2_io_flip_counterfactual"]
        choices, key = row["choices"], row["answerKey"]
        if (
            type(key) is not int
            or key not in (0, 1)
            or len(choices) != 2
            or choices != alt["choices"]
            or alt["answerKey"] != 1 - key
            or not row["template"]
            or not isinstance(row["template"], str)
            or any(not isinstance(v, str) or not v.strip() for v in choices)
        ):
            raise ValueError("Expected two IOI choices and a flipped S2 answer.")
        pairs.append(
            PromptRecord(
                clean=row["prompt"],
                corrupt=alt["prompt"],
                answer=" " + choices[key].strip(),
                distractor=" " + choices[1 - key].strip(),
                id=str(entry["row_idx"]),
                meta={"template": row["template"]},
            )
        )
    return pairs, hashlib.sha256(content).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("validation", type=Path)
    parser.add_argument("parent", type=Path)
    parser.add_argument("--pairs", type=int, default=16)
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Also patch only the selected edges on the same sample.",
    )
    args = parser.parse_args()
    train, a = records(args.train)
    validation, b = records(args.validation)
    templates = sorted({row.meta["template"] for row in train + validation if row.meta})
    reserved = set(templates[::2])
    left = [row for row in train if row.meta and row.meta["template"] not in reserved][: args.pairs]
    right = [row for row in validation if row.meta and row.meta["template"] in reserved][
        : args.pairs
    ]
    if a == b or args.pairs < 2 or len(left) != args.pairs or len(right) != args.pairs:
        raise ValueError("Supply separate, sufficiently large training and validation samples.")
    project = Project.create(args.parent, "MIB IOI")
    discovery = project.dataset_file("train.jsonl")
    write_dataset(discovery, left)
    write_dataset(project.dataset_file("validation.jsonl"), right)
    _, example = example_spec("ioi-gpt2")
    spec = example.model_dump(mode="json")
    spec["model"]["device"] = "cpu"
    spec["name"] = "MIB IOI · training graph"
    spec["notes"] = (
        f"Public IOI, S2 flip. Input SHA-256 train {a}, validation {b}. Freeze 32 edges by magnitude. Primary test replaces the rest. Descriptive comparison against four random sets."
    )
    spec["experiment"] = {
        "kind": "edge_attribution",
        "method": "gradient",
        "steps": None,
        "direction": "corrupt_to_clean",
        "curve": None,
    }
    spec["scope"] = {"kind": "graph", "layers": None, "logits": True}
    spec["statistics"]["bootstrap"] = 256
    spec["execution"]["batch_size"] = 4
    spec["dataset"].update(path="datasets/train.jsonl", sha256=file_sha256(discovery))
    spec["gate"] = {"min_gap": 0.5, "min_correct": 0.6, "gap_direction": "clean_higher"}
    estimated = lg.run(spec, project)
    verified = lg.verify_run(
        estimated,
        top=32,
        circuit=True,
        patch="rest",
        draws=4,
        seed=42,
        dataset="validation.jsonl",
        require_new_templates=True,
    )
    report: dict[str, Any] = {"train": a, "validation": b, "runs": [estimated.id, verified.id]}
    if not verified.summary:
        raise ValueError("Missing evaluation summary.")
    curve = verified.summary["edges"]["curve"]
    report.update(
        template_count=[
            len({r.meta["template"] for r in rows if r.meta}) for rows in (left, right)
        ],
        n=verified.summary["n_prompts"],
        total_edges=verified.summary["edges"]["n_edges"],
        frozen=curve["frozen_indices"],
        joint=curve["strongest"][0],
        control=curve["random"][0],
        source_difference=curve["source_difference"],
        warnings=verified.summary["warnings"],
    )
    if args.compare:
        sensitivity = lg.verify_run(
            estimated,
            circuit=True,
            indices=curve["frozen_indices"],
            patch="chosen",
            draws=4,
            seed=42,
            dataset="validation.jsonl",
            require_new_templates=True,
            prior_exposure=True,
        )
        follow = sensitivity.curve()
        if not follow or follow["frozen_indices"] != curve["frozen_indices"]:
            raise ValueError("Expected the same frozen circuit for both patch directions.")
        report["runs"].append(sensitivity.id)
        report["exploratory_chosen"] = {
            "joint": follow["strongest"][0],
            "control": follow["random"][0],
            "source_difference": follow["source_difference"],
            "warnings": (sensitivity.summary or {})["warnings"],
        }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
