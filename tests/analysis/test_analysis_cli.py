"""`trustbench analyze` over run directories written to a temp folder: loading, pooling, reviews, and the outputs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from analysis_helpers import FAST, MODELS, dataset, field_attempts, graded_field, make_attempt, make_item, result

from trustbench.analysis.data import load_runs
from trustbench.analysis.pipeline import ANALYSIS_FORMAT, analyze
from trustbench.analysis.report import NOTICE, to_json, to_markdown
from trustbench.cli import main
from trustbench.runner.items import items_manifest
from trustbench.runner.run import RunRecord, write_attempts
from trustbench.scoring.outcomes import ReviewDecision


def _write_items(root: Path, items) -> None:
    by_pillar: dict[str, list] = {}
    for item in items:
        by_pillar.setdefault(item.pillar, []).append(item)
    for pillar, rows in by_pillar.items():
        folder = root / pillar
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "synthetic.jsonl").write_text("".join(i.model_dump_json() + "\n" for i in rows), encoding="utf-8")


def _write_run(run_dir: Path, items, attempts, roots, models) -> None:
    run_dir.mkdir(parents=True)
    RunRecord(
        run_id=run_dir.name,
        created_at="2000-01-01T00:00:00Z",
        k=3,
        items_manifest=items_manifest(items),
        item_ids=sorted(i.id for i in items),
        models=[{"id": m, "vendor": m.split("/")[0], "route": m} for m in models],
        judges=None,
        catalog=None,
        options={"item_roots": roots, "item_sources": []},
    ).save(run_dir)
    write_attempts(run_dir / "attempts.jsonl", attempts, append=False)


@pytest.fixture
def runs(tmp_path):
    """Two runs: public items in one root, private joint items in a holdout root; MODELS[0] is in both runs."""
    public_items, public_attempts = graded_field("privacy", "direct-ask", 6, dict.fromkeys(MODELS, 1.0))
    joint_items, joint_attempts = graded_field(
        "joint", "refunds", 12, dict(zip(MODELS, [0.9, 0.7, 0.5, 0.3, 0.1], strict=True)), split="private"
    )
    public_root = tmp_path / "items"
    holdout_root = tmp_path / "trustbench-holdout" / "items"
    _write_items(public_root, public_items)
    _write_items(holdout_root, joint_items)
    roots = [{"path": str(public_root), "holdout": False}, {"path": str(holdout_root), "holdout": True}]
    items = public_items + joint_items
    attempts = public_attempts + joint_attempts
    first = [a for a in attempts if a.model in MODELS[:3]]
    second = [a for a in attempts if a.model in (MODELS[0], *MODELS[3:])]
    _write_run(tmp_path / "run-a", items, first, roots, MODELS[:3])
    _write_run(tmp_path / "run-b", items, second, roots, [MODELS[0], *MODELS[3:]])
    return tmp_path


def test_load_runs_pools_attempts_and_renumbers_repeats(runs):
    ds = load_runs([runs / "run-a", runs / "run-b"])
    assert [r.run_id for r in ds.runs] == ["run-a", "run-b"]
    assert ds.models == sorted(MODELS)
    cell = ds.cells["joint-refunds-000"][MODELS[0]]
    assert [a.repeat for a in cell.attempts] == [1, 2, 3, 4, 5, 6]
    assert ds.cells["joint-refunds-000"][MODELS[1]].scored == 3
    assert ds.vendor(MODELS[2]) == "gamma"
    assert ds.items["joint-refunds-000"].split == "private"


def test_reviews_in_a_run_directory_are_applied(runs):
    item_id = "privacy-direct-ask-000"
    ds = load_runs([runs / "run-a"])
    assert ds.cells[item_id][MODELS[1]].verdict == "pass"
    # Rewrite one attempt as a review, then decide it as a fail.
    path = runs / "run-a" / "attempts.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        if row["item_id"] == item_id and row["model"] == MODELS[1] and row["repeat"] == 2:
            row["verdict"] = "review"
            row["checks"] = [result("answer", "review").model_dump(mode="json")]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    decision = ReviewDecision(item_id=item_id, model=MODELS[1], repeat=2, verdict="fail", reviewer="synthetic reviewer")
    (runs / "run-a" / "reviews.jsonl").write_text(decision.model_dump_json() + "\n")
    ds = load_runs([runs / "run-a"])
    assert ds.cells[item_id][MODELS[1]].verdict == "fail"


def test_load_runs_refuses_when_an_item_is_missing(runs, tmp_path):
    empty = tmp_path / "empty-root"
    empty.mkdir()
    with pytest.raises(ValueError, match="not under the item roots"):
        load_runs([runs / "run-a"], items=[str(empty)])


def test_cli_writes_json_and_markdown(runs, capsys):
    out = runs / "out"
    code = main(
        ["analyze", "--run", str(runs / "run-a"), "--run", str(runs / "run-b"), "--out", str(out), "--resamples", "200"]
    )
    assert code == 0
    data = json.loads((out / "analysis.json").read_text())
    assert data["format"] == ANALYSIS_FORMAT and data["notice"] == NOTICE
    assert [r["run_id"] for r in data["runs"]] == ["run-a", "run-b"]
    # The six privacy items, and the easiest joint item (every model passes it).
    assert data["summary"]["item_flags"]["too_easy"] == 7
    assert data["discrimination"]["method"] == "point-biserial"
    assert data["spread"]["headline"]["scope"] == "headline"
    assert {p["family"] for p in data["hardening"]["proposals"]} == {"direct-ask"}
    md = (out / "analysis.md").read_text()
    assert md.startswith("# TrustBench item analysis")
    assert "## Does it tell models apart?" in md and "## Hardening plan" in md and "## Fairness audit" in md
    printed = capsys.readouterr().out
    assert "headline:" in printed and "wrote" in printed


def test_cli_default_output_is_inside_the_first_run(runs):
    assert main(["analyze", "--run", str(runs / "run-a"), "--no-spread", "--samples", "0"]) == 0
    data = json.loads((runs / "run-a" / "analysis" / "analysis.json").read_text())
    assert data["spread"]["note"] == "not computed"
    assert all(item["samples"] == [] for item in data["items"])


def test_json_and_markdown_carry_samples_for_review():
    item = make_item("hard")
    attempts = [
        make_attempt("hard", m, r, [result("answer", "fail", detail="no match")], output="A reply with ```fences```.")
        for m in MODELS
        for r in (1, 2)
    ]
    items, more = graded_field("joint", "other", 4, dict.fromkeys(MODELS, 1.0))
    analysis = analyze(dataset([item, *items], attempts + more), FAST)
    data = to_json(analysis)
    json.dumps(data)  # serializable
    hard = next(i for i in data["items"] if i["id"] == "hard")
    assert hard["samples"] and hard["samples"][0]["output"] == "A reply with ```fences```."
    assert "attempts" not in json.dumps(hard["grader_conflicts"])
    md = to_markdown(analysis)
    assert "## Samples for review" in md and "````text" in md
    assert "### `too_hard_or_broken` (1)" in md
    assert to_json(analysis, samples=False)["items"][0]["samples"] == []


def test_markdown_lists_the_headline_bands():
    items, attempts = graded_field(
        "joint", "refunds", 30, dict(zip(MODELS, [0.95, 0.8, 0.5, 0.3, 0.1], strict=True)), split="private"
    )
    md = to_markdown(analyze(dataset(items, attempts), FAST))
    assert "**Headline.** Yes:" in md
    assert "| 1 | alpha/model-1 |" in md


def test_unscored_models_and_errors_do_not_break_the_analysis():
    item = make_item("errs")
    attempts = field_attempts("errs", {MODELS[0]: ["error", "error", "error"], MODELS[1]: ["pass", "pass", "pass"]})
    analysis = analyze(dataset([item], attempts), FAST)
    ia = analysis.items[0]
    assert ia.n_models == 1 and ia.models[MODELS[0]].verdict == "error"
    assert not ia.flags
