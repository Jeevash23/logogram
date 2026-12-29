"""What Results shows of a run's prompts: the strongest sites prompt by prompt, and what the
strongest heads read."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from logogram.project import Project
from logogram.runner import run_spec
from logogram.runs import effects_by_prompt

OLD_RUNS = Path(__file__).parent / "fixtures" / "old-runs"


def _run(project, backend, spec_factory, **overrides) -> str:
    outcome = run_spec(spec_factory(**overrides), project, backend=backend)
    assert outcome.status == "finished", outcome.manifest.get("error")
    return outcome.run_id


def _rewrite(project, run_id: str, effect) -> None:
    """Give a run per-prompt effects chosen here, and the means they have, so that what a view
    says of them can be checked by hand."""
    folder = project.run_dir(run_id)
    table = pq.read_table(folder / "results.parquet")
    pairs = zip(table["site"].to_pylist(), table["prompt"].to_pylist(), strict=True)
    values = [float(effect(site, prompt)) for site, prompt in pairs]
    i = table.schema.get_field_index("effect")
    table = table.set_column(i, "effect", pa.array(values, pa.float64()))
    pq.write_table(table, folder / "results.parquet")
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    n = summary["n_prompts"]
    for site in summary["sites"]:
        site["effect"]["mean"] = sum(effect(site["index"], p) for p in range(n)) / n
    (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")


def test_effects_by_prompt_are_the_saved_values_of_the_strongest_sites(
    tiny_backend, project, spec_factory
):
    run_id = _run(project, tiny_backend, spec_factory)
    out = effects_by_prompt(project, run_id, top=5)
    summary = json.loads((project.run_dir(run_id) / "summary.json").read_text(encoding="utf-8"))
    means = {s["index"]: s["effect"]["mean"] for s in summary["sites"]}
    strongest = sorted(means, key=lambda i: -abs(means[i]))[:5]
    assert [s["index"] for s in out["sites"]] == strongest
    assert out["prompts"] == list(range(12)) and out["dataset_available"] is True
    rows = pq.read_table(project.run_dir(run_id) / "results.parquet").to_pylist()
    saved = {(r["site"], r["prompt"]): r for r in rows}
    for i, site in enumerate(strongest):
        assert out["values"][i] == [saved[site, p]["effect"] for p in range(12)]
        assert np.mean(out["values"][i]) == pytest.approx(means[site])
    # Patching clean into corrupt: the source of a pair is its clean prompt.
    first = [saved[strongest[0], p] for p in range(12)]
    assert out["gaps"] == [r["reference_metric"] - r["receiver_metric"] for r in first]
    # The other way round, the gap is still clean minus corrupt.
    back = _run(
        project,
        tiny_backend,
        spec_factory,
        experiment={"kind": "activation_patching", "direction": "corrupt_to_clean"},
    )
    assert effects_by_prompt(project, back)["gaps"] == pytest.approx(out["gaps"])


def test_groups_are_the_prompts_meta_and_their_means_are_right(tiny_backend, project, spec_factory):
    run_id = _run(project, tiny_backend, spec_factory)
    # Site 3 is 1 on every even prompt and 0 on every odd one, and the others are weak.
    _rewrite(project, run_id, lambda site, p: (1 - p % 2) if site == 3 else 0.01 * site)
    out = effects_by_prompt(project, run_id, top=2)
    assert out["sites"][0]["index"] == 3 and out["values"][0] == [1, 0] * 6
    text = (project.root / "datasets" / "ioi.jsonl").read_text(encoding="utf-8")
    metas = [json.loads(line)["meta"] for line in text.splitlines()]
    fields = {f["name"]: f for f in out["fields"]}
    # Every prompt has the same corruption, so it sorts them into nothing.
    assert "corruption" not in fields and {"template", "pattern"} <= set(fields)
    for name, field in fields.items():
        assert field["values"] == [m[name] for m in metas]
        assert sum(g["n"] for g in field["groups"]) == 12
        for group in field["groups"]:
            members = [i for i, m in enumerate(metas) if m[name] == group["name"]]
            assert group["n"] == len(members)
            even = sum(1 for i in members if i % 2 == 0) / len(members)
            mean = group["means"][0]
            assert mean["mean"] == pytest.approx(even)
            assert group["gap"] == pytest.approx(np.mean([out["gaps"][i] for i in members]))
            if len(members) == 1:
                assert mean["lo"] is None and mean["hi"] is None
            else:
                assert 0 <= mean["lo"] <= mean["mean"] <= mean["hi"] <= 1
    # A site with one value everywhere has an interval of no width.
    assert out["values"][1] == [pytest.approx(0.07)] * 12
    for group in fields["pattern"]["groups"]:
        constant = group["means"][1]
        assert [constant["lo"], constant["hi"]] == pytest.approx([constant["mean"]] * 2)


def test_a_group_of_one_cluster_has_no_interval(tiny_backend, project, spec_factory):
    run_id = _run(
        project,
        tiny_backend,
        spec_factory,
        statistics={"bootstrap": 200, "seed": 0, "cluster": "template"},
    )
    fields = {f["name"]: f for f in effects_by_prompt(project, run_id)["fields"]}
    assert all(m["lo"] is None for g in fields["template"]["groups"] for m in g["means"])
    assert all(m["lo"] is not None for g in fields["pattern"]["groups"] for m in g["means"])


def test_prompts_that_are_gone_or_changed_are_not_grouped(tiny_backend, project, spec_factory):
    run_id = _run(project, tiny_backend, spec_factory)
    for snapshot in (project.datasets_dir / "snapshots").glob("*.jsonl"):
        snapshot.chmod(0o644)
        snapshot.write_text(snapshot.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    out = effects_by_prompt(project, run_id)
    assert out["dataset_available"] is False and out["fields"] == []
    assert len(out["prompts"]) == 12 and len(out["values"][0]) == 12


def test_a_direct_attribution_has_no_gap_and_an_old_run_reads_as_well(
    tiny_backend, project, spec_factory, tmp_path
):
    direct = _run(
        project,
        tiny_backend,
        spec_factory,
        experiment={"kind": "direct_logit_attribution", "prompts": "clean"},
        scope={"kind": "heads", "position": {"kind": "last"}},
    )
    assert set(effects_by_prompt(project, direct)["gaps"]) == {None}
    shutil.copytree(OLD_RUNS, tmp_path / "old")
    old = Project.open(tmp_path / "old")
    for run_id in ("made-by-0.1.0", "made-by-0.2.0"):
        out = effects_by_prompt(old, run_id, value="delta")
        assert out["sites"] and all(v is not None for v in out["values"][0])
        assert all(g is not None for g in out["gaps"])


# -- direct against total effect ---------------------------------------------------------------------


def test_direct_and_total_effects_pair_each_head_of_both_runs(tiny_backend, project, spec_factory):
    from logogram.compare import CompareError, direct_against_total

    heads = {"kind": "heads", "position": {"kind": "last"}}
    attribution = {"kind": "direct_logit_attribution", "prompts": "clean"}
    direct = _run(project, tiny_backend, spec_factory, experiment=attribution, scope=heads)
    total = _run(project, tiny_backend, spec_factory)  # at all positions, as Compare refused
    out = direct_against_total(project, total, direct)
    assert (out["direct"], out["total"], out["n_prompts"]) == (direct, total, 12)
    # The order the two runs are given in changes nothing.
    assert direct_against_total(project, direct, total) == out
    saved = {}
    for name, run_id in (("direct", direct), ("total", total)):
        rows = pq.read_table(project.run_dir(run_id) / "results.parquet").to_pylist()
        for r in rows:
            saved.setdefault((name, r["layer"], r["head"]), []).append(r["effect"])
    n = tiny_backend.info.n_layers * tiny_backend.info.n_heads
    assert len(out["points"]) == n
    for p in out["points"]:
        for name in ("direct", "total"):
            mean = np.mean(saved[name, p["layer"], p["head"]])
            assert p[name]["mean"] == pytest.approx(mean)
            assert p[name]["lo"] <= p[name]["mean"] <= p[name]["hi"]
    strength = [max(abs(p["direct"]["mean"]), abs(p["total"]["mean"])) for p in out["points"]]
    assert strength == sorted(strength, reverse=True)

    # Anything else is refused in words.
    with pytest.raises(CompareError, match="need a direct attribution of every head"):
        direct_against_total(project, total, total)
    other = _run(
        project,
        tiny_backend,
        spec_factory,
        dataset={"path": "datasets/ioi.jsonl", "limit": 6},
    )
    with pytest.raises(CompareError, match="different prompts"):
        direct_against_total(project, direct, other)
