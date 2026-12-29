"""Partition independent experiments for isolated workers without changing the source queue."""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
from pathlib import Path
from typing import Any

from logogram.datasets import read_dataset_bytes
from logogram.directions import direction_refs
from logogram.fileio import atomic_output, write_text_atomic
from logogram.project import Project
from logogram.runqueue import add_to_queue, read_queue
from logogram.spec import Spec


def _pinned(revision: str | None) -> bool:
    return re.fullmatch("[0-9a-f]{40}", revision or "") is not None


def split_queue(project: Project, output: Path, workers: int) -> dict[str, Any]:
    """Make standalone worker projects. Only pinned inputs and queued specs are copied."""
    if output.exists() or output.is_symlink():
        raise ValueError("Choose a new output folder for the worker projects.")
    queue = read_queue(project)
    if not 1 <= workers <= min(64, len(queue)):
        raise ValueError("Choose 1–64 workers, no more than the number of queued experiments.")
    plan: dict[str, Any] = {"format": 1, "workers": workers, "jobs": []}
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staging = Path(tmp) / "batch"
        targets = [
            Project.create(staging, f"Worker {i + 1}", folder=f"worker-{i + 1:02d}")
            for i in range(workers)
        ]
        for index, item in enumerate(queue):
            spec = item.spec
            if spec.model.source == "hub" and not _pinned(spec.model.revision):
                raise ValueError("Pin the model to a full commit hash before splitting the queue.")
            if (
                (spec.sae and (spec.sae.source == "project" or not _pinned(spec.sae.revision)))
                or direction_refs(spec)
                or (spec.predictions and spec.predictions.lens)
            ):
                raise ValueError(
                    "Workers require pinned published SAEs and no project directions or trained lenses."
                )
            target = targets[index % workers]
            content = read_dataset_bytes(project.resolve_dataset(spec.dataset.path))
            digest = hashlib.sha256(content).hexdigest()
            if spec.dataset.sha256 and digest != spec.dataset.sha256:
                raise ValueError("A queued dataset changed since it was pinned.")
            filename = digest + ".jsonl"
            dest = target.dataset_file(filename)
            if not dest.exists():
                with atomic_output(dest, replace=False) as out:
                    out.write(content)
            data = spec.model_dump(mode="json")
            data["dataset"].update(path="datasets/" + filename, sha256=digest)
            pinned = Spec.model_validate(data)
            assigned = add_to_queue(target, pinned, derived_from=item.derived_from)
            plan["jobs"].append(
                {
                    "source": item.id,
                    "worker": target.root.name,
                    "queued": assigned.id,
                    "input_sha256": digest,
                    "spec_sha256": hashlib.sha256(pinned.to_json().encode()).hexdigest(),
                }
            )
        write_text_atomic(staging / "assignment.json", json.dumps(plan, indent=2) + "\n")
        staging.rename(output)
    return plan
