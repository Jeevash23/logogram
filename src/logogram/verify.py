"""Verify an estimate: patch its strongest estimated sites (or edges) for real."""

from __future__ import annotations

import hashlib
from typing import Any

from logogram.spec import (
    NAME_MAX,
    ActivationPatching,
    AttributionPatching,
    DatasetRef,
    EdgeAttribution,
    EdgesScope,
    FeaturesScope,
    HeadsScope,
    Site,
    SitesScope,
    Spec,
)


def verification_spec(spec: Spec, summary: dict[str, Any], top: int) -> Spec:
    """The same spec with activation patching in the same direction, at the ``top`` sites with the
    largest estimated effects (by magnitude), so estimate and measurement can be compared. An edge
    attribution run's strongest edges are measured one at a time by path patching instead (see
    logogram.edges.edge_verification_spec)."""
    exp = spec.experiment
    if isinstance(exp, EdgeAttribution):
        from logogram.edges import edge_verification_spec

        return edge_verification_spec(spec, summary, top)
    if not isinstance(exp, AttributionPatching):
        raise ValueError("Only attribution patching runs are verified by patching.")
    if top < 1:
        raise ValueError("Choose at least one site to verify.")
    report_on = None
    if isinstance(spec.scope, FeaturesScope) and spec.scope.choose_on is not None:
        from logogram.prompts import seeded_split

        info = summary.get("features") or {}
        chosen, reported = info.get("chosen_on"), info.get("reported_on")
        if not chosen or not reported or not spec.dataset.sha256:
            raise ValueError(
                "Verification needs a saved split and pinned dataset. Rerun the estimate."
            )
        expected = seeded_split(
            len(chosen) + len(reported), spec.scope.choose_on, spec.scope.seed or 0
        )
        if (chosen, reported) != expected or len(reported) != summary["n_prompts"]:
            raise ValueError("The saved feature split disagrees with the spec. Rerun the estimate.")
        # Feature indices were assigned by discovery rank, before seeing held-out effects.
        ranked = sorted(summary["sites"], key=lambda s: s["index"])[:top]
        report_on = reported
    else:
        ranked = sorted(
            (s for s in summary["sites"] if s["effect"]["mean"] is not None),
            key=lambda s: (-abs(s["effect"]["mean"]), s["index"]),
        )[:top]
    if not ranked:
        raise ValueError("This run has no estimated effects to verify.")
    sites = [
        Site(
            kind=s["kind"],
            layer=s["layer"],
            head=s["head"],
            feature=s.get("feature"),
            neuron=s.get("neuron"),
            position=s["position"],
        )
        for s in ranked
    ]
    suffix = " · verified"
    return spec.model_copy(
        update={
            "name": spec.name[: NAME_MAX - len(suffix)].rstrip() + suffix,
            "experiment": ActivationPatching(direction=exp.direction),
            "scope": SitesScope(sites=sites, report_on=report_on),
        }
    )


def plan_verification(
    project: Any,
    spec: Spec,
    summary: dict[str, Any],
    top: int,
    dataset: str | None = None,
    *,
    require_new_templates: bool = False,
    prior_exposure: bool | None = None,
    circuit: bool = False,
    indices: list[int] | None = None,
    draws: int = 4,
    seed: int = 0,
    patch: str = "chosen",
) -> tuple[Spec, str]:
    """Freeze selection on discovery data before opening any confirmation file."""
    from logogram.robustness import refuse_microbatches
    from logogram.spec import ACDC, GraphScope

    refuse_microbatches(spec, "Verifying by patching")

    if dataset is None and (require_new_templates or prior_exposure is not None):
        raise ValueError("Template checks and prior exposure require a confirmation dataset.")
    if not circuit and (indices is not None or draws != 4 or seed != 0 or patch != "chosen"):
        raise ValueError("Circuit controls and explicit indices require circuit verification.")
    if not circuit and dataset is None:
        variant = verification_spec(spec, summary, top)
        return variant, verification_change(variant)
    graph = isinstance(spec.scope, GraphScope) and isinstance(
        spec.experiment, (EdgeAttribution, ACDC)
    )
    heads = isinstance(spec.scope, HeadsScope) and isinstance(
        spec.experiment, (ActivationPatching, AttributionPatching)
    )
    if not (heads or (graph and circuit)):
        raise ValueError("Use a head sweep, or choose circuit verification on an edge graph.")
    if top < 1 or top > 200 or not 1 <= draws <= 16:
        raise ValueError("Choose 1–200 sites and 1–16 control draws.")
    if not spec.dataset.sha256 or (not spec.model.revision and spec.model.source == "hub"):
        raise ValueError("Use a finished run with a pinned dataset and model.")
    kept = set(summary["acdc"]["kept"]) if isinstance(spec.experiment, ACDC) else None
    candidates = {
        s["index"]: s
        for s in summary["sites"]
        if s["effect"]["mean"] is not None and (kept is None or s["index"] in kept)
    }
    if indices is not None:
        if (
            not 1 <= len(indices) <= 200
            or any(type(i) is not int or i not in candidates for i in indices)
            or len(set(indices)) != len(indices)
        ):
            raise ValueError("Choose 1–200 distinct, measured site indices from this run.")
        ranked = [candidates[i] for i in indices]
    else:
        ranked = sorted(candidates.values(), key=lambda s: (-abs(s["effect"]["mean"]), s["index"]))[
            :top
        ]
    if not ranked:
        raise ValueError("No finite candidates to test.")

    data = spec.model_dump(mode="json")
    data["predictions"] = None
    direction = data["experiment"]["direction"]
    if graph:
        frozen = [{"index": row["index"], "edge": row["edge"]} for row in ranked]
        if isinstance(spec.experiment, ACDC):
            data["experiment"] = {
                "kind": "edge_attribution",
                "direction": direction,
                "method": "gradient",
                "steps": None,
            }
        data["experiment"]["curve"] = {
            "frozen": frozen,
            "counts": [len(frozen)],
            "patch": patch,
            "control": {"draws": draws, "seed": seed},
        }
        what = f"{len(ranked)} fixed edges, patch {patch}, {draws} size-matched random sets"
    else:
        if patch != "chosen":
            raise ValueError("Patching the rest of the graph requires an edge circuit.")
        sites = [
            dict(
                kind="head",
                layer=row["layer"],
                head=row["head"],
                position=data["scope"]["position"],
            )
            for row in ranked
        ]
        data["experiment"] = {"kind": "activation_patching", "direction": direction}
        if circuit:
            data["scope"] = {
                "kind": "site_sets",
                "universe": None,
                "sets": [dict(label="Frozen heads", sites=sites, complement=False)],
                "singles": True,
                "controls": {"match": "layer", "n": draws, "seed": seed},
            }
            what = f"{len(sites)} frozen heads together, {draws} layer-matched random sets"
        else:
            data["scope"] = {"kind": "sites", "sites": sites, "report_on": None}
            what = f"{len(sites)} frozen heads"
    if dataset is not None:
        ref, sample = _confirmation_file(
            project, spec, dataset, require_new_templates, prior_exposure
        )
        data["dataset"] = ref.model_dump()
    else:
        sample = "Discovery prompts reused. Exploratory result."
    suffix = " · frozen circuit" if circuit else " · fresh prompts"
    data["name"] = spec.name[: NAME_MAX - len(suffix)].rstrip() + suffix
    return Spec.model_validate(data), f"Patched {what}. {sample}"


def _confirmation_file(
    project: Any, spec: Spec, dataset: str, require_new_templates: bool, prior_exposure: bool | None
) -> tuple[DatasetRef, str]:
    from logogram.datasets import decode_dataset, parse_jsonl, read_dataset_bytes
    from logogram.sweeps import dataset_path

    original = read_dataset_bytes(project.resolve_dataset(spec.dataset.path))
    if hashlib.sha256(original).hexdigest() != spec.dataset.sha256:
        raise ValueError("The discovery dataset has changed. Restore the saved snapshot.")
    before = parse_jsonl(decode_dataset(original, spec.dataset.path), source=spec.dataset.path)
    known = {text for r in before for text in (r.clean, r.corrupt)}
    path = dataset_path(project, dataset)
    data = read_dataset_bytes(project.resolve_dataset(path))
    fresh = parse_jsonl(decode_dataset(data, path), source=path)
    overlap = sum(r.clean in known or r.corrupt in known for r in fresh)
    if overlap:
        raise ValueError(f"{overlap} pairs reuse discovery text. Choose a disjoint dataset.")
    if len(fresh) < 2 or len({(r.clean, r.corrupt) for r in fresh}) != len(fresh):
        raise ValueError("Confirmation needs two or more pairs and no duplicate pairs.")

    def templates(records: list[Any]) -> set[str] | None:
        labels: set[str] = set()
        for row in records:
            label = (row.meta or {}).get("template")
            if not isinstance(label, str) or not label.strip():
                return None
            labels.add(label.strip())
        return labels

    discovery, confirmation = templates(before), templates(fresh)
    if discovery is None or confirmation is None:
        if require_new_templates:
            raise ValueError("Every pair in both files needs a non-empty meta.template string.")
        template_note = "Template overlap unknown (missing IDs)."
    else:
        shared = len(discovery & confirmation)
        if require_new_templates and shared:
            raise ValueError(f"{shared} template IDs overlap. Choose disjoint templates.")
        template_note = f"{shared} of {len(confirmation)} confirmation template IDs overlap."
        if require_new_templates:
            template_note += " Disjoint template IDs required."
    exposure = "unknown" if prior_exposure is None else ("yes" if prior_exposure else "no")
    return DatasetRef(path=path, sha256=hashlib.sha256(data).hexdigest(), limit=None), (
        f"{len(fresh)} new pairs. No shared clean or corrupt text. {template_note} "
        f"Prior exposure to confirmation results (self-reported) {exposure}."
    )


def verification_change(spec: Spec) -> str:
    """What a verification spec measures, in words, for the run's provenance."""
    scope = spec.scope
    if isinstance(scope, EdgesScope):
        n = len(scope.edges)
        return (
            f"the {n} strongest estimated edge{'s' if n != 1 else ''}, path-patched one at a time"
        )
    assert isinstance(scope, SitesScope)
    n = len(scope.sites)
    if scope.report_on is not None:
        return f"{n} discovery-ranked features patched on the same {len(scope.report_on)} held-out prompts"
    return f"the {n} strongest estimated site{'s' if n != 1 else ''}, patched"
