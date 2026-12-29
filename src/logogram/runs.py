"""Read finished runs: the per-prompt evidence behind one site's number."""

from __future__ import annotations

from typing import Any

import numpy as np
import pyarrow.parquet as pq

from logogram.analysis import answer_text
from logogram.datasets import DatasetError, file_sha256, load_dataset
from logogram.project import Project
from logogram.results import read_site_rows
from logogram.schema import CONTINUATIONS_FILE, ContinuationsFile
from logogram.spec import Spec
from logogram.stats import cluster_counts, mean_interval, resample_counts


class RunNotReady(ValueError):
    pass


def load_summary(project: Project, run_id: str) -> dict[str, Any]:
    path = project.run_dir(run_id) / "summary.json"
    if not path.is_file():
        raise RunNotReady("This run has no results yet.")
    return project.read_json(path) or {}


def load_continuations(project: Project, run_id: str) -> dict[str, Any] | None:
    """What a steering run's model went on to say (its continuations.json), checked against its
    schema; None for a run that recorded none."""
    data = project.read_json(project.run_dir(run_id) / CONTINUATIONS_FILE, optional=True)
    if data is None:
        return None
    return ContinuationsFile.model_validate(data).model_dump(mode="json")


def run_records(project: Project, spec: Spec) -> list[Any] | None:
    """The prompts a finished run measured, in order (its dataset snapshot, limited as it was), or
    None when the file is gone or no longer has the hash the run recorded."""
    try:
        path = project.resolve_dataset(spec.dataset.path)
        if spec.dataset.sha256 and file_sha256(path) != spec.dataset.sha256:
            return None
        records = load_dataset(path)
    except (DatasetError, ValueError, OSError):
        return None
    return records[: spec.dataset.limit] if spec.dataset.limit else records


def site_detail(
    project: Project, run_id: str, site_index: int, extremes: int = 3
) -> dict[str, Any]:
    folder = project.run_dir(run_id)
    summary = load_summary(project, run_id)
    # A run that stopped early reports the sites that finished, each by its index in the sweep.
    site = next((s for s in summary["sites"] if s.get("index") == site_index), None)
    if site is None:
        raise RunNotReady(f"Site {site_index} isn't part of this run.")
    spec = Spec.from_path(project.readable(folder / "spec.json"))
    rows = read_site_rows(project.readable(folder / "results.parquet"), site_index)

    records = None
    dataset_changed = False
    try:
        path = project.resolve_dataset(spec.dataset.path)
        records = load_dataset(path)
        if spec.dataset.limit:
            records = records[: spec.dataset.limit]
        if spec.dataset.sha256 and file_sha256(path) != spec.dataset.sha256:
            dataset_changed = True
    except (DatasetError, ValueError):
        records = None

    effects = np.asarray(rows["effect"], dtype=np.float64)
    prompts = []
    for i, prompt_index in enumerate(rows["prompt"]):
        record = records[prompt_index] if records and prompt_index < len(records) else None
        receiver = rows["receiver_logit_diff"][i]
        patched = rows["patched_logit_diff"][i]
        prompts.append(
            {
                "index": prompt_index,
                "clean": record.clean if record else None,
                "corrupt": record.corrupt if record else None,
                "answer": answer_text(record.answer) if record else None,
                "distractor": answer_text(record.distractor) if record else None,
                "effect": _f(rows["effect"][i]),
                "delta": _f(rows["delta"][i]),
                "patched_metric": _f(rows["patched_metric"][i]),
                "receiver_metric": _f(rows["receiver_metric"][i]),
                "reference_metric": _f(rows["reference_metric"][i]),
                "patched_logit_diff": _f(patched),
                "receiver_logit_diff": _f(receiver),
                "reference_logit_diff": _f(rows["reference_logit_diff"][i]),
                "patched_answer_prob": _f(rows["patched_answer_prob"][i]),
                "receiver_answer_prob": _f(rows["receiver_answer_prob"][i]),
                "flipped": _flipped(receiver, patched),
            }
        )
    mean = site["effect"]["mean"] or 0.0
    direction = 1.0 if mean >= 0 else -1.0
    finite = np.where(np.isfinite(effects), effects, 0.0)
    order = np.argsort(-direction * finite, kind="mergesort")
    k = min(extremes, len(order))
    return {
        "run_id": run_id,
        "site": site,
        "receiver": summary["receiver"],
        "reference": summary["reference"],
        "metric": summary["metric"],
        "statistics": summary["statistics"],
        "prompts": prompts,
        "strongest": [int(rows["prompt"][j]) for j in order[:k]],
        "weakest": [int(rows["prompt"][j]) for j in order[::-1][:k]],
        "dataset_changed": dataset_changed,
        "dataset_available": records is not None,
    }


# A field of the prompts' meta groups them when it has at least two values and at most this many: more
# would leave groups of a few prompts each.
GROUPS_MAX = 8


def _group_fields(records: list[Any]) -> dict[str, list[str]]:
    """The meta fields every prompt has that sort the prompts into a few groups, each with its
    prompts' values as text."""
    metas = [r.meta or {} for r in records]
    shared = [k for k in metas[0] if all(k in m for m in metas)] if metas else []
    out = {}
    for name in shared:
        if not all(isinstance(m[name], str | int | float | bool) for m in metas):
            continue
        values = [str(m[name]) for m in metas]
        if 2 <= len(set(values)) <= min(GROUPS_MAX, len(values) - 1):
            out[name] = values
    return out


def effects_by_prompt(
    project: Project, run_id: str, *, value: str = "effect", top: int = 12
) -> dict[str, Any]:
    """The per-prompt values behind a run's strongest sites, side by side: a row for each of the
    ``top`` sites with the largest mean ``value`` ("effect", or "delta" for the change in the
    metric), a column for each prompt, and each prompt's clean minus corrupt score.

    ``fields`` are the fields of the prompts' meta that sort them into a few groups, each with its
    groups' mean per site. A group's interval resamples its own prompts (its own clusters, for a run
    that resamples clusters) with the run's settings, and takes the run's normalization as given. A
    run that resamples two crossed fields gives no interval, since a group holds few of their pairs.
    The groups are read after the fact, so they describe the prompts and test nothing."""
    if value not in ("effect", "delta"):
        raise ValueError("Per-prompt values are effects or changes in the metric (delta).")
    folder = project.run_dir(run_id)
    summary = load_summary(project, run_id)
    spec = Spec.from_path(project.readable(folder / "spec.json"))
    measured = [
        s
        for s in summary["sites"]
        if s[value]["mean"] is not None and not (s.get("variant") or {}).get("control")
    ]
    sites = sorted(measured, key=lambda s: -abs(s[value]["mean"]))[: max(1, top)]
    if not sites:
        raise RunNotReady("This run has no site with a value.")

    indices = [s["index"] for s in sites]
    table = pq.read_table(
        project.readable(folder / "results.parquet"), filters=[("site", "in", indices)]
    )
    names = table.column_names
    scored = "metric" if "receiver_metric" in names else "logit_diff"
    column = {name: table.column(name).to_numpy(zero_copy_only=False) for name in names}
    prompts = sorted({int(p) for p in column["prompt"]})
    at = {p: i for i, p in enumerate(prompts)}
    row = {index: i for i, index in enumerate(indices)}
    values = np.full((len(sites), len(prompts)), np.nan)
    gaps = np.full(len(prompts), np.nan)
    toward = 1.0 if summary["receiver"] == "corrupt" else -1.0
    # A direct attribution reads one side alone, so its prompts have no gap.
    gap = (
        np.nan
        if summary.get("direct")
        else toward * (column[f"reference_{scored}"] - column[f"receiver_{scored}"])
    )
    gap = np.broadcast_to(gap, len(column["prompt"]))
    for site, prompt, v, g in zip(
        column["site"], column["prompt"], column[value], gap, strict=True
    ):
        values[row[int(site)], at[int(prompt)]] = v
        gaps[at[int(prompt)]] = g

    records = run_records(project, spec)
    if records is not None and prompts[-1] >= len(records):
        records = None
    own = [records[p] for p in prompts] if records is not None else []
    fields = [
        {"name": name, "values": each, "groups": _groups(spec, own, each, values, gaps)}
        for name, each in _group_fields(own).items()
    ]
    return {
        "run_id": run_id,
        "value": value,
        "sites": sites,
        "prompts": prompts,
        "values": [[_f(v) for v in r] for r in values],
        "gaps": [_f(g) for g in gaps],
        "fields": fields,
        "dataset_available": records is not None,
    }


def _groups(
    spec: Spec, records: list[Any], each: list[str], values: np.ndarray, gaps: np.ndarray
) -> list[dict[str, Any]]:
    """One group per value, in the order the values first occur, with its mean at every site."""
    stats = spec.statistics
    out = []
    for name in dict.fromkeys(each):
        members = [i for i, v in enumerate(each) if v == name]
        part = values[:, members]
        lo = hi = np.full(len(part), np.nan)
        counts = None
        if stats.cross is not None:
            pass
        elif stats.cluster is not None:
            clusters = [str((records[i].meta or {}).get(stats.cluster)) for i in members]
            if len(set(clusters)) > 1:  # one cluster leaves nothing to resample
                counts = cluster_counts(clusters, stats.bootstrap, stats.seed)
        elif len(members) > 1:
            counts = resample_counts(len(members), stats.bootstrap, stats.seed)
        if counts is not None:
            lo, hi = mean_interval(part, counts, stats.ci)
        means = part.mean(axis=1)
        out.append(
            {
                "name": name,
                "n": len(members),
                "gap": _f(gaps[members].mean()),
                "means": [
                    {"mean": _f(m), "lo": _f(a), "hi": _f(b)}
                    for m, a, b in zip(means, lo, hi, strict=True)
                ],
            }
        )
    return out


def _flipped(receiver: Any, patched: Any) -> bool:
    """Whether the preference changed sign (never, where it wasn't measured)."""
    r, p = _f(receiver), _f(patched)
    if r is None or p is None:
        return False
    return (r > 0 > p) or (r < 0 < p)


def _f(x: Any) -> float | None:
    try:
        value = float(x)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None
