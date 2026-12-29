"""Compare two runs: the robustness check and side-by-side comparisons share this.

Sites are matched by (kind, layer, head, position). The comparison reports Spearman's rank
correlation of mean effects, the overlap of the top-k components (ranked by |effect|), and the
components whose conclusion changed: their sign reversed (both confidence intervals exclude zero,
on opposite sides) or they entered or left the top k.

When both runs measured the same prompts, each common site's effects are also compared prompt by
prompt: the mean difference (b - a) gets a percentile interval from resamples shared by every
site, which is far narrower than two separate intervals, and a site whose difference excludes
zero is flagged.

A run that stopped early (see logogram.partial) is compared on what it kept: the sites both runs
have, paired prompt by prompt only where both measured the same prompts. The comparison says
which run is partial (``partial_a``, ``partial_b``), and how far it got.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

from logogram.schema import Manifest
from logogram.spec import Spec, describe_position
from logogram.stats import paired_difference, resample_counts, spearman


class CompareError(ValueError):
    pass


class PositionsDiffer(CompareError):
    """Two runs over the same components at different positions: no site is in both."""


def site_key(site: dict[str, Any]) -> tuple[Any, ...]:
    edge = site.get("edge")
    if edge:  # an edge of the model's graph is its sender and receiver, in any run that names it
        return ("edge", json.dumps(edge, sort_keys=True))
    key = (
        site["kind"],
        site["layer"],
        site.get("head"),
        site.get("feature"),
        site["position_key"],
        site.get("variant_key"),
    )
    # A neuron site also names its neuron (other sites' keys are as they always were).
    neuron = site.get("neuron")
    return key if neuron is None else (*key, neuron)


def _where(spec: Spec, sites: list[dict[str, Any]]) -> str:
    """What a run does and where, in words: "intervenes at all positions"."""
    kind = spec.experiment.kind
    if kind in ("direct_logit_attribution", "probe"):
        verb = "reads"
    elif kind in ("attribution_patching", "edge_attribution"):
        verb = "estimates patching at"
    else:
        verb = "intervenes at"
    position = getattr(spec.scope, "position", None)
    if position is not None:
        return f"{verb} {describe_position(position)}"
    keys = {s["position_key"] for s in sites}
    if len(keys) > 1:
        return f"{verb} several positions"
    key = keys.pop()
    return f"{verb} {dict(all='all positions', last='the last token').get(key, f'position {key}')}"


def _positions_differ(
    summary_a: dict[str, Any], summary_b: dict[str, Any], spec_a: Spec, spec_b: Spec
) -> str | None:
    """For two runs that share no site, whether that is only because of their positions, in words
    for the reader."""

    def components(summary: dict[str, Any]) -> list[tuple[tuple[Any, ...], dict[str, Any]]]:
        sites = (s for s in summary["sites"] if not s.get("edge"))
        return [(site_key({**s, "position_key": None}), s) for s in sites]

    a, b = components(summary_a), components(summary_b)
    shared = {k for k, _ in a} & {k for k, _ in b}
    if not shared:
        return None
    where_a = _where(spec_a, [s for k, s in a if k in shared])
    where_b = _where(spec_b, [s for k, s in b if k in shared])
    if where_a == where_b:
        return None
    return (
        f"Both runs cover the same components at different positions. A {where_a} and B "
        f"{where_b}, so no difference is computed."
    )


def _excludes_zero(effect: dict[str, Any]) -> bool:
    lo, hi = effect.get("lo"), effect.get("hi")
    if lo is None or hi is None or lo >= hi:
        return False  # no interval (n < 2), or a degenerate one, is never confident
    return lo > 0 or hi < 0


def _ranks_by_magnitude(values: np.ndarray) -> np.ndarray:
    order = np.argsort(-np.abs(values), kind="mergesort")
    ranks = np.empty(len(values), dtype=np.int64)
    ranks[order] = np.arange(1, len(values) + 1)
    return ranks


def default_top_k(n_sites: int) -> int:
    """About the top fifth of the sites, at most 10, so membership can actually change."""
    return max(1, min(10, math.ceil(n_sites / 5)))


def spec_differences(
    a: dict[str, Any], b: dict[str, Any], prefix: str = ""
) -> list[dict[str, Any]]:
    """Paths where two spec dicts differ, ignoring the name and notes."""
    out: list[dict[str, Any]] = []
    for key in sorted(set(a) | set(b)):
        if not prefix and key in ("name", "notes"):
            continue
        path = f"{prefix}.{key}" if prefix else key
        va, vb = a.get(key), b.get(key)
        if isinstance(va, dict) and isinstance(vb, dict):
            out.extend(spec_differences(va, vb, path))
        elif va != vb:
            out.append({"path": path, "a": va, "b": vb})
    return out


# What a run's manifest records about where it ran that can change its numbers in the last digits:
# the same spec, on the same machine with the same versions, gives bit-identical results.
ENVIRONMENT_VERSIONS = {
    "logogram": "Logogram",
    "torch": "PyTorch",
    "transformer_lens": "TransformerLens",
    "transformers": "Transformers",
    "numpy": "NumPy",
}


def environment_differences(
    manifest_a: dict[str, Any] | None, manifest_b: dict[str, Any] | None
) -> list[dict[str, Any]]:
    """What two runs' manifests record differently about where they ran: the versions above,
    the device type, and on the same type the device itself or the CUDA version. What either
    run didn't record isn't compared."""
    a, b = manifest_a or {}, manifest_b or {}
    out: list[dict[str, Any]] = []
    versions_a, versions_b = a.get("versions") or {}, b.get("versions") or {}
    for key, label in ENVIRONMENT_VERSIONS.items():
        va, vb = versions_a.get(key), versions_b.get(key)
        if va and vb and va != vb:
            out.append({"key": key, "label": label, "a": va, "b": vb})
    device_a, device_b = a.get("device") or {}, b.get("device") or {}
    for key, label in (("type", "Device"), ("name", "Device model"), ("cuda", "CUDA")):
        va, vb = device_a.get(key), device_b.get(key)
        if va and vb and va != vb:
            out.append({"key": f"device.{key}", "label": label, "a": va, "b": vb})
            if key == "type":
                break  # another kind of device: its model and CUDA version follow from that
    return out


def paired_differences(
    table_a: Any,
    table_b: Any,
    summary_a: dict[str, Any],
    summary_b: dict[str, Any],
    spec_a: Spec,
    spec_b: Spec,
) -> dict[tuple[Any, ...], dict[str, float]] | None:
    """For sites both runs measured on the same prompts, the mean of b - a in per-prompt effects
    and its interval (resamples drawn with run a's bootstrap settings). None when the runs
    measured different prompts, so their effects can't be paired."""
    if (
        spec_a.dataset.sha256 is None
        or spec_a.dataset.sha256 != spec_b.dataset.sha256
        or spec_a.dataset.limit != spec_b.dataset.limit
    ):
        return None
    index_a = {s["index"]: site_key(s) for s in summary_a["sites"]}
    index_b = {s["index"]: site_key(s) for s in summary_b["sites"]}

    def effects(table: Any, index: dict[int, tuple[Any, ...]]) -> dict[tuple[Any, ...], Any]:
        out: dict[tuple[Any, ...], dict[int, float]] = {}
        sites = table.column("site").to_numpy()
        prompts = table.column("prompt").to_numpy()
        values = table.column("effect").to_numpy(zero_copy_only=False)
        for site, prompt, value in zip(sites, prompts, values, strict=True):
            key = index.get(int(site))
            if key is not None:
                out.setdefault(key, {})[int(prompt)] = float(value)
        return out

    a, b = effects(table_a, index_a), effects(table_b, index_b)
    common = [k for k in a if k in b and a[k].keys() == b[k].keys()]
    if not common:
        return None
    prompts = sorted(a[common[0]])
    if any(sorted(a[k]) != prompts for k in common):
        return None
    ea = np.array([[a[k][p] for p in prompts] for k in common])
    eb = np.array([[b[k][p] for p in prompts] for k in common])
    finite = np.isfinite(ea).all(1) & np.isfinite(eb).all(1)
    if len(prompts) < 2 or not finite.any():
        return None
    stats = spec_a.statistics
    counts = resample_counts(len(prompts), stats.bootstrap, stats.seed)
    mean, lo, hi = paired_difference(ea[finite], eb[finite], counts, stats.ci)
    keys = [k for k, ok in zip(common, finite, strict=True) if ok]
    return {
        k: {"mean": float(m), "lo": float(lw), "hi": float(h)}
        for k, m, lw, h in zip(keys, mean, lo, hi, strict=True)
    }


def compare_summaries(
    summary_a: dict[str, Any],
    summary_b: dict[str, Any],
    spec_a: Spec | None = None,
    spec_b: Spec | None = None,
    top_k: int | None = None,
    paired: dict[tuple[Any, ...], dict[str, float]] | None = None,
) -> dict[str, Any]:
    sites_a = {site_key(s): s for s in summary_a["sites"]}
    sites_b = {site_key(s): s for s in summary_b["sites"]}
    # Sites without a value in either run (an undefined statistic) can't be ranked.
    common = [
        k
        for k in sites_a
        if k in sites_b
        and sites_a[k]["effect"]["mean"] is not None
        and sites_b[k]["effect"]["mean"] is not None
    ]
    if not common:
        if spec_a is not None and spec_b is not None and not sites_a.keys() & sites_b.keys():
            positions = _positions_differ(summary_a, summary_b, spec_a, spec_b)
            if positions is not None:
                raise PositionsDiffer(positions)
        raise CompareError(
            "These runs share no sites (for example a head sweep and a layer × position sweep), "
            "so they can't be compared."
        )
    ea = np.array([sites_a[k]["effect"]["mean"] for k in common], dtype=np.float64)
    eb = np.array([sites_b[k]["effect"]["mean"] for k in common], dtype=np.float64)
    k = top_k or default_top_k(len(common))
    rank_a, rank_b = _ranks_by_magnitude(ea), _ranks_by_magnitude(eb)
    top_a = {i for i in range(len(common)) if rank_a[i] <= k}
    top_b = {i for i in range(len(common)) if rank_b[i] <= k}

    changes = []
    flagged = []
    for i, key in enumerate(common):
        sa, sb = sites_a[key], sites_b[key]
        flags = []
        # A reversal only counts when both runs are confident about the sign.
        if (
            np.sign(ea[i]) != np.sign(eb[i])
            and _excludes_zero(sa["effect"])
            and _excludes_zero(sb["effect"])
        ):
            flags.append("sign")
        if i in top_a and i not in top_b:
            flags.append("left_top")
        if i in top_b and i not in top_a:
            flags.append("entered_top")
        difference = (paired or {}).get(key)
        if difference is not None and (difference["lo"] > 0 or difference["hi"] < 0):
            flags.append("differs")
        entry = {
            "label": sa["label"],
            "kind": sa["kind"],
            "layer": sa["layer"],
            "head": sa.get("head"),
            "feature": sa.get("feature"),
            "neuron": sa.get("neuron"),
            "position_key": sa["position_key"],
            "variant_key": sa.get("variant_key"),
            "index_a": sa["index"],
            "index_b": sb["index"],
            "row": sa["row"],
            "col": sa["col"],
            "effect_a": sa["effect"],
            "effect_b": sb["effect"],
            "rank_a": int(rank_a[i]),
            "rank_b": int(rank_b[i]),
            "flags": flags,
            "difference": difference,
        }
        if flags or i in top_a or i in top_b:
            changes.append(entry)
        if flags:
            flagged.append(sa["index"])
    changes.sort(key=lambda c: (min(c["rank_a"], c["rank_b"]), c["rank_a"]))

    same_layout = (
        summary_a["layout"]["kind"] == summary_b["layout"]["kind"]
        and len(summary_a["layout"]["rows"]) == len(summary_b["layout"]["rows"])
        and len(summary_a["layout"]["cols"]) == len(summary_b["layout"]["cols"])
    )
    diff = [
        {
            "index_a": sites_a[key]["index"],
            "row": sites_a[key]["row"],
            "col": sites_a[key]["col"],
            "value": float(eb[i] - ea[i]),
        }
        for i, key in enumerate(common)
    ]
    differences = []
    if spec_a is not None and spec_b is not None:
        differences = spec_differences(
            spec_a.model_dump(mode="json"), spec_b.model_dump(mode="json")
        )
    rho = spearman(ea, eb)
    return {
        "run_a": summary_a["run_id"],
        "run_b": summary_b["run_id"],
        "n_common": len(common),
        "n_a": len(sites_a),
        "n_b": len(sites_b),
        "spearman": rho if np.isfinite(rho) else None,
        "top_k": k,
        "top_overlap": len(top_a & top_b),
        "top_a": [sites_a[common[i]]["label"] for i in sorted(top_a, key=lambda i: rank_a[i])],
        "top_b": [sites_b[common[i]]["label"] for i in sorted(top_b, key=lambda i: rank_b[i])],
        "changes": changes,
        "flagged": flagged,
        "n_sign_changes": sum(1 for c in changes if "sign" in c["flags"]),
        "paired": paired is not None,
        "n_differs": sum(1 for c in changes if "differs" in c["flags"]),
        "diff": diff,
        "same_layout": same_layout,
        "spec_differences": differences,
    }


def compare_runs(project: Any, run_a: str, run_b: str) -> dict[str, Any]:
    """Compare two finished runs of a project, paired prompt by prompt where they can be."""
    import pyarrow.parquet as pq

    from logogram.runs import load_summary

    summaries, specs, tables, manifests = [], [], [], []
    for run_id in (run_a, run_b):
        folder = project.run_dir(run_id)
        if not folder.is_dir():
            raise CompareError(
                f"There is no run {run_id} in this project. It may have been deleted."
            )
        try:
            summary = load_summary(project, run_id)
        except ValueError as exc:
            raise CompareError(
                f"{run_id} has no results to compare: it is still running, or it stopped before "
                "anything finished. Both runs need results."
            ) from exc
        summaries.append(summary)
        specs.append(Spec.from_path(project.readable(folder / "spec.json")))
        tables.append(pq.read_table(project.readable(folder / "results.parquet")))
        try:
            manifest = project.read_json(folder / "manifest.json", optional=True)
            manifests.append(Manifest.model_validate(manifest).model_dump() if manifest else None)
        except (ValueError, OSError):  # unreadable: nothing to say about where it ran
            manifests.append(None)
    paired = paired_differences(tables[0], tables[1], *summaries, *specs)
    result = compare_summaries(summaries[0], summaries[1], specs[0], specs[1], paired=paired)
    result["environment_differences"] = environment_differences(*manifests)
    # What a run that stopped early kept: only those sites are compared.
    result["partial_a"], result["partial_b"] = (s.get("partial") for s in summaries)
    return result


# -- direct against total effect --------------------------------------------------------------------


def direct_against_total(project: Any, run_a: str, run_b: str) -> dict[str, Any]:
    """Each head's direct effect, from a direct attribution, beside its total effect, from patching
    or ablating it: ``points``, one per head both runs measured, strongest on either measure first.
    The two are different measures with different denominators, so nothing here subtracts them.

    A :class:`CompareError` says why two runs can't be read this way: they need one run of each
    kind, over heads, on the same model and the same prompts, read the same way."""
    from logogram.runs import load_summary

    direct = total = None
    for run_id in (run_a, run_b):
        spec = Spec.from_path(project.readable(project.run_dir(run_id) / "spec.json"))
        run = (run_id, spec, load_summary(project, run_id))
        if spec.experiment.kind == "direct_logit_attribution":
            direct = run
        elif spec.experiment.kind in ("activation_patching", "ablation"):
            total = run
    if (
        direct is None
        or total is None
        or any(r[2]["layout"]["kind"] != "heads" for r in (direct, total))
    ):
        raise CompareError(
            "Direct and total effects need a direct attribution of every head and a run that "
            "patches or ablates every head."
        )
    files = [(m.source, m.id, m.revision, m.sha256) for m in (direct[1].model, total[1].model)]
    if files[0] != files[1]:
        raise CompareError("The two runs used different models, so their heads aren't the same.")
    prompts = [(d.sha256, d.limit) for d in (direct[1].dataset, total[1].dataset)]
    if prompts[0] != prompts[1] or prompts[0][0] is None:
        raise CompareError(
            "The two runs used different prompts, so direct and total effects aren't drawn "
            "against each other. Run both on the same dataset."
        )
    if direct[1].tokenization != total[1].tokenization:
        raise CompareError(
            "The two runs read the prompts with different tokenization settings (the beginning token "
            "or the chat template), so direct and total effects aren't drawn against each other."
        )
    # A direct attribution that stopped early kept only the prompts it had finished.
    n_direct, n_total = direct[2]["n_prompts"], total[2]["n_prompts"]
    if n_direct != n_total:
        raise CompareError(
            f"The two runs measured different numbers of prompts ({n_direct} for the direct "
            f"attribution, {n_total} for the other), so direct and total effects aren't drawn "
            "against each other. Let both runs finish."
        )
    heads = [
        {
            (s["layer"], s["head"]): s
            for s in run[2]["sites"]
            if s["kind"] == "head" and s["effect"]["mean"] is not None
        }
        for run in (direct, total)
    ]
    points = [
        {
            "layer": key[0],
            "head": key[1],
            "label": f"L{key[0]} H{key[1]}",
            "direct": site["effect"],
            "total": heads[1][key]["effect"],
        }
        for key, site in heads[0].items()
        if key in heads[1]
    ]
    if not points:
        raise CompareError("The two runs have no head in common.")
    points.sort(key=lambda p: -max(abs(p["direct"]["mean"]), abs(p["total"]["mean"])))
    return {
        "direct": direct[0],
        "total": total[0],
        "points": points,
        "n_prompts": total[2]["n_prompts"],
        "direct_ci": direct[1].statistics.ci,
        "total_ci": total[1].statistics.ci,
    }


# -- reproduction: a rerun against the run it reran ------------------------------------------------


def reproduction_of(
    original: Any, rerun: Any, original_id: str, change: str | None = None
) -> dict[str, Any]:
    """Whether the results table ``rerun`` reproduces ``original`` (the run ``original_id``'s),
    value by value: ``identical`` when every per-prompt value matches exactly, else the largest
    change in one (``largest``; None when the tables don't hold the same rows, or values that
    aren't numbers differ), with the rows of each and ``text``, the sentence `logogram run` and the
    app say it in. ``change`` is what a replay changed on purpose, in words: a difference is then
    expected, and the text gives that as its reason."""
    from logogram.results import largest_change

    largest = largest_change(original, rerun)
    if largest is None:
        text = f"Differs from {original_id}: {original.num_rows} rows before, {rerun.num_rows} now."
    elif largest == 0.0:
        text = (
            f"Identical to {original_id}: all {original.num_rows:,} per-prompt values match "
            "exactly."
        )
    elif change is not None:
        text = (
            f"{change}, so its values can differ from {original_id}. The largest change in a "
            f"per-prompt value is {largest:.3g}."
        )
    else:
        text = (
            f"Differs from {original_id}: largest change in a per-prompt value is {largest:.3g}. "
            "Check the device, dtype and library versions in the two manifests."
        )
    return {
        "original": original_id,
        "identical": largest == 0.0,
        "rows": rerun.num_rows,
        "original_rows": original.num_rows,
        "largest": largest if largest is not None and math.isfinite(largest) else None,
        "change": change,
        "text": text,
    }


def reproduction(
    project: Any, original: str, rerun: str, change: str | None = None
) -> dict[str, Any]:
    """Whether the run ``rerun`` reproduced the run ``original`` of the project, value by value
    (see :func:`reproduction_of`). Both need results."""
    import pyarrow.parquet as pq

    tables = []
    for run_id in (original, rerun):
        path = project.run_dir(run_id) / "results.parquet"
        if not (project.inside(path) and path.is_file()):
            raise CompareError(
                f"{run_id} has no results to compare: it is still running, it stopped before "
                "anything finished, or it was deleted."
            )
        tables.append(pq.read_table(project.readable(path)))
    return reproduction_of(tables[0], tables[1], original, change)
