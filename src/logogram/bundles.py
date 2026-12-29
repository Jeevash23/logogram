"""Share a run as a numeric table or as a project with its immutable input snapshots."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path
from typing import Any, BinaryIO

from logogram.fileio import atomic_output
from logogram.project import Project
from logogram.robustness import require_finished
from logogram.runs import load_summary
from logogram.spec import Spec

CHUNK = 1024 * 1024


def numbers(summary: dict[str, Any]) -> bytes:
    """Use a numeric allowlist. Even a site's label or a model name may contain private text."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    columns = ("index", "layer", "head", "feature", "neuron", "n", "sign_flips", "p_holm")
    stats = ("mean", "lo", "hi")
    writer.writerow([*columns, *(f"{k}_{n}" for k in ("effect", "delta") for n in stats)])
    for site in summary["sites"]:
        values = [site.get(k) for k in columns] + [
            (site.get(k) or {}).get(n) for k in ("effect", "delta") for n in stats
        ]
        writer.writerow([v if type(v) in (int, float) else None for v in values])
    return buf.getvalue().encode()


def write_bundle(project: Project, run_id: str, stream: BinaryIO, *, inputs: bool) -> None:
    """Only files required by this measurement travel. Never walk a project folder."""
    require_finished(project, run_id, "Exporting evidence")
    folder = project.run_dir(run_id)
    summary = load_summary(project, run_id)
    spec = Spec.from_path(project.readable(folder / "spec.json"))
    digests: dict[str, str] = {}
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as archive:

        def put(name: str, data: bytes) -> None:
            archive.writestr(name, data)
            digests[name] = hashlib.sha256(data).hexdigest()

        def record(name: str, data: Any) -> None:
            put(name, (json.dumps(data, indent=2, allow_nan=False) + "\n").encode())

        def transfer(name: str, path: Path) -> str:
            digest = hashlib.sha256()
            with (
                project.readable(path).open("rb") as src,
                archive.open(name, "w", force_zip64=True) as dest,
            ):
                while chunk := src.read(CHUNK):
                    dest.write(chunk)
                    digest.update(chunk)
            digests[name] = digest.hexdigest()
            return digests[name]

        put("measurements.csv", numbers(summary))
        record(
            "evidence.json",
            {
                "format": 1,
                "includes_inputs": inputs,
                "method": spec.experiment.kind,
                "metric": spec.metric.kind if spec.metric else None,
                "ci": spec.statistics.ci,
                "bootstrap": spec.statistics.bootstrap,
                "listed_sites": len(summary["sites"]),
                "measure": summary.get("measure")
                if summary.get("measure") in ("estimate", "intervention", "attribution", "probe")
                else None,
            },
        )
        if inputs:
            if not spec.dataset.sha256:
                raise ValueError("Re-run with a pinned dataset before exporting an input bundle.")
            manifest = project.read_json(folder / "manifest.json") or {}
            if manifest.get("device"):
                manifest["device"]["name"] = "Hardware name withheld"
            ref = f"datasets/snapshots/{spec.dataset.sha256}.jsonl"
            digest = transfer("project/" + ref, project.resolve_dataset(spec.dataset.path))
            if digest != spec.dataset.sha256:
                raise ValueError("The run's prompt file has changed. Restore its snapshot first.")
            if manifest.get("dataset"):
                manifest["dataset"]["path"] = ref
            data = spec.model_dump(mode="json")
            data["dataset"]["path"] = ref
            target = f"project/experiments/{run_id}/"
            record("project/project.json", {"logogram_project": 1, "name": "Replication"})
            record(target + "manifest.json", manifest)
            record(target + "spec.json", data)
            record(target + "summary.json", summary)
            for artifact in (
                "results.parquet",
                "edges.parquet",
                "predictions.json",
                "continuations.json",
            ):
                path = folder / artifact
                if artifact == "results.parquet" or path.exists():
                    transfer(target + artifact, path)
            put(
                "README.txt",
                (
                    b"This archive contains prompt text, notes, run metadata and per-prompt evidence.\n"
                    b"Review before sharing. The device name was withheld.\n"
                    b"Extract into a new folder. Open project/ in Logogram with spec 7 support.\n"
                    b"History shows the saved run. Rerun after making the pinned model available.\n"
                    b"The manifest records the original library versions. Weights, trained project assets,\n"
                    b"directions, discovery runs and dependencies are not included. Supply them separately.\n"
                    b"For a deterministic same-environment rerun compare per-prompt values exactly.\n"
                ),
            )
        else:
            put(
                "README.txt",
                (
                    b"View-only numeric summary of listed sites. No prompts, notes, names or weights.\n"
                    b"Empty fields were unavailable. Intervals are per site. Check the original run\n"
                    b"for caveats, the full graph and experimental controls before interpreting results.\n"
                    b"Numerical measurements can still be sensitive. Review before sharing.\n"
                ),
            )
        archive.writestr("SHA256SUMS", "".join(f"{v}  {k}\n" for k, v in sorted(digests.items())))


def save_bundle(project: Project, run_id: str, output: Path, *, inputs: bool) -> None:
    with atomic_output(output, replace=False) as stream:
        write_bundle(project, run_id, stream, inputs=inputs)
