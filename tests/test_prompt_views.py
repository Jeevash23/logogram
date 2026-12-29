"""What Results shows of a run's prompts: the strongest sites prompt by prompt, and what the
strongest heads read."""

from __future__ import annotations

import json
import shutil
import threading
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from logogram.project import Project
from logogram.runner import run_spec
from logogram.runs import effects_by_prompt
from logogram.stats import subset_counts

OLD_RUNS = Path(__file__).parent / "fixtures" / "old-runs"


def _statistics(**overrides):
    from logogram.spec import Statistics

    given = {"bootstrap": 200, "ci": 0.9, "seed": 0, "cluster": None, "cross": None}
    return Statistics.model_validate(given | overrides)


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
            if len(members) < 5:
                assert mean["lo"] is None and mean["hi"] is None
            else:
                assert 0 <= mean["lo"] <= mean["mean"] <= mean["hi"] <= 1
    # A site with one value everywhere has an interval of no width.
    assert out["values"][1] == [pytest.approx(0.07)] * 12
    for group in fields["pattern"]["groups"]:
        constant = group["means"][1]
        assert [constant["lo"], constant["hi"]] == pytest.approx([constant["mean"]] * 2)


def test_a_few_prompts_or_clusters_have_no_interval():
    metas = [{"name": f"n{i % 6}", "place": "p"} for i in range(12)]
    plain, clustered = _statistics(), _statistics(cluster="name")
    counts = subset_counts(metas, plain)
    assert counts is not None and (counts.sum(1) == 12).all()
    assert subset_counts(metas[:4], plain) is None and subset_counts(metas[:5], plain) is not None
    # Six names are resampled whole, and one place, or four of the names, are too few.
    counts = subset_counts(metas, clustered)
    assert counts is not None and np.array_equal(counts[:, :6], counts[:, 6:])
    assert subset_counts(metas, _statistics(cluster="place")) is None
    assert subset_counts([m for m in metas if m["name"] < "n4"], clustered) is None
    assert subset_counts(metas, _statistics(cluster="name", cross="place")) is None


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
    bare = _run(project, tiny_backend, spec_factory, tokenization={"prepend_bos": False})
    with pytest.raises(CompareError, match="different tokenization settings"):
        direct_against_total(project, bare, direct)


def test_a_direct_attribution_that_stopped_early_is_not_drawn_against_all_the_prompts(
    tiny_backend, project, spec_factory
):
    from logogram.compare import CompareError, direct_against_total

    stop = threading.Event()
    outcome = run_spec(
        spec_factory(
            experiment={"kind": "direct_logit_attribution", "prompts": "clean"},
            scope={"kind": "heads", "position": {"kind": "last"}},
            execution={"batch_size": 5},
        ),
        project,
        backend=tiny_backend,
        on_event=lambda kind, data: stop.set() if kind == "progress" else None,
        cancel=stop,
    )
    assert outcome.status == "cancelled" and outcome.summary is not None
    kept = outcome.summary["n_prompts"]
    assert 0 < kept < 12
    total = _run(project, tiny_backend, spec_factory)
    with pytest.raises(
        CompareError, match=rf"\({kept} for the direct attribution, 12 for the other\)"
    ):
        direct_against_total(project, outcome.run_id, total)


# -- what the strongest heads read -------------------------------------------------------------------


def test_head_reads_average_each_prompts_own_labelled_tokens(tiny_backend, project):
    """Prompts of different lengths, whose labels stand at different tokens, against the attention
    view's own pattern of each prompt."""
    from logogram.analysis import attention_report, head_reads
    from logogram.datasets import load_dataset

    records = load_dataset(project.datasets_dir / "mixed.jsonl")
    heads = [(1, 2), (0, 0)]
    out = head_reads(tiny_backend, records, heads=heads, statistics=_statistics(), batch_size=5)
    keys = [c["key"] for c in out["columns"]]
    assert keys[0] == "first" and keys[-1] == "elsewhere" and {"IO", "S1", "S2"} <= set(keys)
    assert out["n"] == out["n_total"] == 12 and all(c["n"] == 12 for c in out["columns"])
    lengths = set()
    for h, (layer, head) in enumerate(heads):
        rows = []
        for i in range(12):
            one = attention_report(tiny_backend, records, index=i, layer=layer, head=head)
            lengths.add(one["length"])
            last = one["pattern"][-1]
            read = {k: last[pos] for k, pos in one["labels"].items()}
            other = sum(v for j, v in enumerate(last) if j not in {0, *one["labels"].values()})
            rows.append({"first": last[0], **read, "elsewhere": other})
        for k, key in enumerate(keys):
            cell = out["cells"][h][k]
            assert cell["mean"] == pytest.approx(np.mean([r[key] for r in rows]), abs=1e-6)
            assert cell["lo"] <= cell["mean"] <= cell["hi"]
    assert len(lengths) > 1  # one average over prompts of several lengths


def test_head_reads_from_a_label_leaves_out_later_tokens(tiny_backend, project):
    from logogram.analysis import attention_report, head_reads
    from logogram.datasets import load_dataset

    records = load_dataset(project.datasets_dir / "ioi.jsonl")
    # The first prompt has no labels, so it has no token to read from.
    records[0] = records[0].model_copy(update={"positions": None})
    out = head_reads(
        tiny_backend, records, heads=[(1, 0)], statistics=_statistics(), query="S2", which="corrupt"
    )
    keys = [c["key"] for c in out["columns"]]
    n = {c["key"]: c["n"] for c in out["columns"]}
    assert out["n"] == 11 and n["first"] == n["S1"] == n["S2"] == 11
    assert n["end"] == 0 and out["cells"][0][keys.index("end")] is None
    values = []
    for i in range(1, 12):
        one = attention_report(tiny_backend, records, index=i, layer=1, head=0, which="corrupt")
        values.append(one["pattern"][one["labels"]["S2"]][one["labels"]["S1"]])
    assert out["cells"][0][keys.index("S1")]["mean"] == pytest.approx(np.mean(values), abs=1e-6)
    with pytest.raises(ValueError, match="No prompt has a position labelled 'verb'"):
        head_reads(tiny_backend, records, heads=[(1, 0)], statistics=_statistics(), query="verb")
    with pytest.raises(ValueError, match="L9 H0 doesn't exist"):
        head_reads(tiny_backend, records, heads=[(9, 0)], statistics=_statistics())


def test_labels_named_like_a_column_stay_labels(tiny_backend, project):
    """A dataset may call its positions "first" and "elsewhere": they are read as any label."""
    from logogram.analysis import head_reads
    from logogram.datasets import load_dataset

    records = load_dataset(project.datasets_dir / "ioi.jsonl")
    named = [
        r.model_copy(
            update={"positions": {"first": r.positions["S2"], "elsewhere": r.positions["IO"]}}
        )
        for r in records
        if r.positions
    ]
    given = {"heads": [(1, 2)], "statistics": _statistics()}
    out = head_reads(tiny_backend, named, **given)
    plain = head_reads(tiny_backend, records, **given)
    assert [(c["key"], c["label"]) for c in out["columns"]] == [
        ("first", False), ("elsewhere", True), ("first", True), ("elsewhere", False)
    ]  # fmt: skip
    at = {c["key"]: k for k, c in enumerate(plain["columns"])}
    assert out["cells"][0][:3] == [plain["cells"][0][at[k]] for k in ("first", "IO", "S2")]
