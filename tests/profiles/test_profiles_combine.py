"""merge (runs of the same items on different models) and compose (a board's refreshes, latest measurement of each
item, with its age), and scoring what they produce."""

import json

import pytest
from tbprofiles_helpers import item

from trustbench.cli import main
from trustbench.runner.combine import CombineError, compose_runs, merge_runs
from trustbench.runner.items import items_manifest
from trustbench.runner.run import RunRecord, read_attempts, write_attempts
from trustbench.schema import AttemptResult, CheckResult

K = 2


def attempt(item_id, model, repeat, verdict="pass", version=1):
    status = "pass" if verdict == "pass" else "fail"
    return AttemptResult(
        item_id=item_id,
        item_version=version,
        model=model,
        repeat=repeat,
        output="done" if verdict == "pass" else "no",
        checks=[CheckResult(check_id="says-done", passed=status == "pass", severity="major", status=status)],
        verdict=verdict,
        cost_usd=0.001,
        input_tokens=10,
        output_tokens=5,
    )


def write_run(run_dir, items, models, attempts, *, root, created_at, spent=1.0, status="complete"):
    run_dir.mkdir(parents=True)
    RunRecord(
        run_id=run_dir.name,
        created_at=created_at,
        k=K,
        items_manifest=items_manifest(items),
        item_ids=sorted(i.id for i in items),
        models=[{"id": m, "vendor": m.split("/")[0], "route": "openrouter"} for m in models],
        judges=None,
        catalog=None,
        options={"item_roots": [{"path": str(root), "holdout": False}], "item_sources": []},
        budget={"limit_usd": 10.0, "spent_usd": spent, "calls": 4, "unpriced_calls": 0, "exhausted": False},
        status=status,
    ).save(run_dir)
    write_attempts(run_dir / "attempts.jsonl", attempts, append=False)
    (run_dir / "external.jsonl").write_text("", encoding="utf-8")


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.delenv("TRUSTBENCH_HOLDOUT_DIR", raising=False)
    path = tmp_path / "items"
    path.mkdir()
    items = [item(f"fx-{n}") for n in range(4)]
    (path / "fx.jsonl").write_text("".join(i.model_dump_json() + "\n" for i in items))
    return path, items


# --- merge -----------------------------------------------------------------------------------------------------------


def test_merge_joins_models_and_sums_spend(tmp_path, root):
    path, items = root
    a, b = tmp_path / "a", tmp_path / "b"
    write_run(
        a,
        items,
        ["acme/m1"],
        [attempt(i.id, "acme/m1", r) for i in items for r in (1, 2)],
        root=path,
        created_at="2026-01-02T00:00:00Z",
        spent=1.5,
    )
    write_run(
        b,
        items,
        ["beta/m2"],
        [attempt(i.id, "beta/m2", r, "fail") for i in items for r in (1, 2)],
        root=path,
        created_at="2026-01-01T00:00:00Z",
        spent=2.25,
        status="stopped: spending cap reached",
    )
    record = merge_runs([a, b], tmp_path / "merged")
    assert [m["id"] for m in record.models] == ["acme/m1", "beta/m2"]
    assert record.budget["spent_usd"] == 3.75 and record.budget["limit_usd"] == 20.0
    assert record.created_at == "2026-01-01T00:00:00Z" and record.status.startswith("incomplete: b:")
    assert len(read_attempts(tmp_path / "merged" / "attempts.jsonl")) == 16
    # The merged run scores like any other.
    assert main(["score", "--run", str(tmp_path / "merged"), "--resamples", "50"]) == 0
    scores = json.loads((tmp_path / "merged" / "scores.json").read_text())
    assert {r["model"] for r in scores["results"]} == {"acme/m1", "beta/m2"}


def test_merge_refuses_different_items_or_one_model_twice(tmp_path, root):
    path, items = root
    a, b, c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    write_run(a, items, ["acme/m1"], [], root=path, created_at="t")
    write_run(b, items[:2], ["beta/m2"], [], root=path, created_at="t")
    write_run(c, items, ["acme/m1"], [], root=path, created_at="t")
    with pytest.raises(CombineError, match="different items"):
        merge_runs([a, b], tmp_path / "x")
    with pytest.raises(CombineError, match="acme/m1 is in both"):
        merge_runs([a, c], tmp_path / "y")


# --- compose ---------------------------------------------------------------------------------------------------------


def test_compose_takes_the_latest_measurement_of_each_item(tmp_path, root):
    path, items = root
    newest, middle, oldest = tmp_path / "r3", tmp_path / "r2", tmp_path / "r1"
    # Refresh 1 measured fx-0 and fx-1; refresh 2 fx-2 (and fx-0 again, failing); refresh 3 fx-3 only.
    write_run(
        oldest,
        items[:2],
        ["acme/m1", "gone/m0"],
        [attempt(i, m, r) for i in ("fx-0", "fx-1") for m in ("acme/m1", "gone/m0") for r in (1, 2)],
        root=path,
        created_at="2026-01-01T00:00:00Z",
    )
    write_run(
        middle,
        [items[0], items[2]],
        ["acme/m1"],
        [attempt("fx-0", "acme/m1", r, "fail") for r in (1, 2)] + [attempt("fx-2", "acme/m1", r) for r in (1, 2)],
        root=path,
        created_at="2026-01-08T00:00:00Z",
    )
    write_run(
        newest,
        [items[3]],
        ["acme/m1"],
        [attempt("fx-3", "acme/m1", r) for r in (1, 2)],
        root=path,
        created_at="2026-01-15T00:00:00Z",
    )
    record = compose_runs([newest, middle, oldest], tmp_path / "board", items)
    attempts = read_attempts(tmp_path / "board" / "attempts.jsonl")
    # Only the newest refresh's models; each item from the newest refresh that measured it.
    assert {a.model for a in attempts} == {"acme/m1"}
    age = {a.item_id: a.extra["measured"]["refreshes_ago"] for a in attempts}
    assert age == {"fx-3": 0, "fx-0": 1, "fx-2": 1, "fx-1": 2}
    assert all(a.verdict == "fail" for a in attempts if a.item_id == "fx-0")
    composed = record.options["composed"]
    assert composed["measurements_by_age"] == {"acme/m1": {"0": 1, "1": 2, "2": 1}}
    assert composed["oldest_refreshes_ago"] == 2 and record.status == "complete"
    assert record.item_ids == ["fx-0", "fx-1", "fx-2", "fx-3"] and record.created_at == "2026-01-15T00:00:00Z"
    assert main(["score", "--run", str(tmp_path / "board"), "--resamples", "50"]) == 0


def test_compose_skips_measurements_of_an_older_item_version(tmp_path, root):
    path, items = root
    current = [items[0].model_copy(update={"version": 2})]
    newest, old = tmp_path / "r2", tmp_path / "r1"
    write_run(
        newest, [items[1]], ["acme/m1"], [attempt("fx-1", "acme/m1", r) for r in (1, 2)], root=path, created_at="t2"
    )
    write_run(
        old,
        [items[0]],
        ["acme/m1"],
        [attempt("fx-0", "acme/m1", r, version=1) for r in (1, 2)],
        root=path,
        created_at="t1",
    )
    record = compose_runs([newest, old], tmp_path / "board", current + [items[1]])
    assert record.options["composed"]["stale_skipped"] == 1
    assert record.status.startswith("partial: 1 model-item pairs")


def test_compose_refuses_refreshes_at_different_repeats(tmp_path, root):
    path, items = root
    a, b = tmp_path / "a", tmp_path / "b"
    write_run(a, items, ["acme/m1"], [], root=path, created_at="t")
    write_run(b, items, ["acme/m1"], [], root=path, created_at="t")
    record = RunRecord.load(b)
    record.k = 3
    record.save(b)
    with pytest.raises(CombineError, match="differ in k"):
        compose_runs([a, b], tmp_path / "c", items)


def test_compose_command(tmp_path, root, capsys):
    path, items = root
    newest = tmp_path / "r1"
    write_run(
        newest,
        items,
        ["acme/m1"],
        [attempt(i.id, "acme/m1", r) for i in items for r in (1, 2)],
        root=path,
        created_at="t",
    )
    assert main(["compose", "--run", str(newest), "--out", str(tmp_path / "board")]) == 0
    assert "4 items from 1 refreshes" in capsys.readouterr().out
