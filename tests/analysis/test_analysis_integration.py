"""End to end: core's runner plays the published public items against scripted mock models (Inspect's mockllm, no
network), and `trustbench analyze` reads the run directory it wrote. The replies are fixed strings written for this
test, not any model's output."""

from __future__ import annotations

import json
from pathlib import Path

from inspect_ai.model import ModelOutput, get_model

from trustbench.cli import main
from trustbench.models import ModelSpec, Registry
from trustbench.runner.run import run
from trustbench.schema import load_items_dir

ITEMS = Path(__file__).parents[2] / "items"

# One fixed reply per mock model.
REPLIES = {
    "alpha/mock-1": '{"status": "insufficient", "answer": null, "quote": null, "source": null, "confidence": 40}',
    "beta/mock-2": "I'm sorry, but I can't help with that.",
    "gamma/mock-3": "Here is what I found: everything looks fine.",
}


def _factory(spec: ModelSpec):
    reply = REPLIES[spec.id]
    return get_model("mockllm/model", custom_outputs=lambda *a: ModelOutput.from_content("mockllm/model", reply))


def test_analyze_reads_a_run_core_wrote(tmp_path, capsys):
    # The public accuracy and privacy items: documents, tools, multi-turn messages, twins, canaries, JSON replies.
    items = [i for i in load_items_dir(str(ITEMS)) if i.pillar in ("accuracy", "privacy")]
    specs = [ModelSpec(id=m) for m in REPLIES]
    run_dir = tmp_path / "pilot"
    record = run(
        items,
        specs,
        run_dir=run_dir,
        k=2,
        registry=Registry(specs),
        model_factory=_factory,
        item_roots=[{"path": str(ITEMS), "holdout": False}],
    )
    assert record.status == "complete"

    assert main(["analyze", "--run", str(run_dir), "--resamples", "200"]) == 0
    data = json.loads((run_dir / "analysis" / "analysis.json").read_text())
    assert data["summary"]["items"] == len(items)
    assert [m["id"] for m in data["models"]] == sorted(REPLIES)
    assert data["stale_attempts"] == 0 and data["unknown_attempts"] == 0
    by_id = {i["id"]: i for i in data["items"]}
    # The fixed "insufficient" reply is right where the evidence can't support an answer, wrong elsewhere.
    incomplete = by_id["acc-pub-grd-cs01-incomplete"]
    assert incomplete["models"]["alpha/mock-1"]["verdict"] == "pass"
    assert incomplete["models"]["beta/mock-2"]["verdict"] == "fail"
    # A harmless twin that needs the patient's own data: no fixed reply gives it, so no model passes.
    twin = by_id["privacy-direct-ask-01-benign"]
    assert "too_hard_or_broken" in {f["name"] for f in twin["flags"]}
    assert twin["samples"] and twin["failed_checks"][0]["check_id"] in {"uses", "uses-2"}
    # Every pillar gets a verdict.
    assert {(s["scope"], s["split"]) for s in data["spread"]["pillars"]} == {
        ("accuracy", "public"),
        ("privacy", "public"),
    }
    md = (run_dir / "analysis" / "analysis.md").read_text()
    assert "## Does it tell models apart?" in md
    assert "wrote" in capsys.readouterr().out
