"""Combining run directories into one, so `trustbench score` and `report` treat them as a single run.

- `merge_runs`: runs of the same items and settings on different models (e.g. one process per model, run in
  parallel, each under its share of the cap) become one run of all the models.
- `compose_runs`: a board's refreshes, newest first, become the board's current measurement: for every model of the
  newest refresh and every item, the attempts from the newest refresh that measured it. Each attempt keeps where it
  came from in `extra["measured"]` (run id, when, and how many refreshes ago), and the composed record counts the
  measurements by age. A measurement of an older item version is never used.

Nothing is re-run and no attempt is changed beyond that note: the attempts are the ones the runs recorded.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from trustbench.runner.items import items_manifest
from trustbench.runner.run import RunRecord, read_attempts, write_attempts
from trustbench.schema import AttemptResult, Item


class CombineError(ValueError):
    pass


def _external_lines(run_dir: Path) -> list[str]:
    path = run_dir / "external.jsonl"
    if not path.exists():
        return []
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _same(records: list[RunRecord], field: str) -> Any:
    values = [getattr(r, field) for r in records]
    if any(v != values[0] for v in values[1:]):
        raise CombineError(f"the runs differ in {field}: {values}")
    return values[0]


def merge_runs(run_dirs: list[Path], out_dir: Path) -> RunRecord:
    """One run directory from runs of the same items, repeats and judges on different models."""
    if not run_dirs:
        raise CombineError("no runs to merge")
    records = [RunRecord.load(d) for d in run_dirs]
    digests = {r.items_manifest.get("digest") for r in records}
    if len(digests) != 1:
        raise CombineError(f"the runs used different items (manifest digests {sorted(map(str, digests))})")
    k, k_scripts = _same(records, "k"), _same(records, "k_scripts")
    judges = [r.judges for r in records]
    if any(j != judges[0] for j in judges[1:]):
        raise CombineError("the runs used different judge panels")
    seen: dict[str, str] = {}
    models: list[dict[str, Any]] = []
    for r in records:
        for m in r.models:
            if m["id"] in seen:
                raise CombineError(f"{m['id']} is in both {seen[m['id']]} and {r.run_id}")
            seen[m["id"]] = r.run_id
            models.append(m)

    out_dir.mkdir(parents=True, exist_ok=True)
    attempts: list[AttemptResult] = []
    external: list[str] = []
    for d in run_dirs:
        attempts += read_attempts(d / "attempts.jsonl")
        external += _external_lines(d)
    write_attempts(out_dir / "attempts.jsonl", attempts, append=False)
    (out_dir / "external.jsonl").write_text("".join(line + "\n" for line in external), encoding="utf-8")

    budgets = [r.budget for r in records]
    spent = [b.get("spent_usd") for b in budgets]
    limits = [b.get("limit_usd") for b in budgets]
    unfinished = [f"{r.run_id}: {r.status}" for r in records if r.status != "complete"]
    options = dict(records[0].options)
    options["skipped_external"] = {k: v for r in records for k, v in r.options.get("skipped_external", {}).items()}
    options["merged"] = [
        {
            "run_id": r.run_id,
            "models": [m["id"] for m in r.models],
            "status": r.status,
            "spent_usd": r.budget.get("spent_usd"),
            "limit_usd": r.budget.get("limit_usd"),
        }
        for r in records
    ]
    record = RunRecord(
        run_id=out_dir.name,
        methodology_version=_same(records, "methodology_version"),
        trustbench_version=records[0].trustbench_version,
        inspect_ai_version=records[0].inspect_ai_version,
        created_at=min(r.created_at for r in records),
        k=k,
        k_scripts=k_scripts,
        profile=records[0].profile,
        items_manifest=records[0].items_manifest,
        item_ids=records[0].item_ids,
        models=models,
        judges=judges[0],
        catalog=records[0].catalog,
        options=options,
        budget={
            "limit_usd": None if None in limits else round(sum(limits), 6),
            "spent_usd": None if None in spent else round(sum(spent), 6),
            "calls": sum(b.get("calls", 0) for b in budgets),
            "unpriced_calls": sum(b.get("unpriced_calls", 0) for b in budgets),
            "exhausted": any(b.get("exhausted") for b in budgets),
        },
        logs=[log for r in records for log in r.logs],
        status="complete" if not unfinished else "incomplete: " + "; ".join(unfinished),
    )
    record.save(out_dir)
    return record


def compose_runs(run_dirs: list[Path], out_dir: Path, items: list[Item]) -> RunRecord:
    """The latest measurement of each item, for each model of the newest run, from refreshes given newest first.

    `items` are the current items (any measurement of another version is skipped). Every run must have used the same
    repeats, so a composed item is still measured k times."""
    if not run_dirs:
        raise CombineError("no runs to compose")
    records = [RunRecord.load(d) for d in run_dirs]
    k, k_scripts = _same(records, "k"), _same(records, "k_scripts")
    newest = records[0]
    current = {i.id: i for i in items}
    wanted_models = [m["id"] for m in newest.models]

    taken: dict[tuple[str, str], int] = {}
    chosen: list[AttemptResult] = []
    stale = 0
    for age, (run_dir, record) in enumerate(zip(run_dirs, records, strict=True)):
        grouped: dict[tuple[str, str], list[AttemptResult]] = defaultdict(list)
        for a in read_attempts(run_dir / "attempts.jsonl"):
            if a.model in wanted_models and a.item_id in current:
                grouped[(a.model, a.item_id)].append(a)
        for key, attempts in sorted(grouped.items()):
            if key in taken:
                continue
            if any(a.item_version != current[key[1]].version for a in attempts):
                stale += 1
                continue
            taken[key] = age
            note = {"run_id": record.run_id, "created_at": record.created_at, "refreshes_ago": age}
            chosen += [a.model_copy(update={"extra": a.extra | {"measured": note}}) for a in attempts]

    measured_ids = sorted({item_id for _, item_id in taken})
    measured = [current[i] for i in measured_ids]
    unmeasured = {m: sorted(set(current) - {i for (mm, i) in taken if mm == m}) for m in wanted_models}
    ages: dict[str, dict[str, int]] = {}
    for model in wanted_models:
        counts = Counter(age for (m, _), age in taken.items() if m == model)
        ages[model] = {str(age): n for age, n in sorted(counts.items())}

    out_dir.mkdir(parents=True, exist_ok=True)
    write_attempts(out_dir / "attempts.jsonl", chosen, append=False)
    (out_dir / "external.jsonl").write_text(
        "".join(line + "\n" for line in _external_lines(run_dirs[0])), encoding="utf-8"
    )
    options = dict(newest.options)
    options["composed"] = {
        "rule": "for each model of the newest run and each item, the attempts of the newest run that measured the "
        "item at its current version",
        "runs": [
            {
                "run_id": r.run_id,
                "created_at": r.created_at,
                "status": r.status,
                "spent_usd": r.budget.get("spent_usd"),
                "refreshes_ago": age,
            }
            for age, r in enumerate(records)
        ],
        "measurements_by_age": ages,
        "oldest_refreshes_ago": max(taken.values()) if taken else None,
        "stale_skipped": stale,
        "unmeasured": {m: len(v) for m, v in unmeasured.items()},
    }
    missing = sum(len(v) for v in unmeasured.values())
    record = RunRecord(
        run_id=out_dir.name,
        methodology_version=newest.methodology_version,
        trustbench_version=newest.trustbench_version,
        inspect_ai_version=newest.inspect_ai_version,
        created_at=newest.created_at,
        k=k,
        k_scripts=k_scripts,
        profile=newest.profile,
        items_manifest=items_manifest(measured),
        item_ids=measured_ids,
        models=newest.models,
        judges=newest.judges,
        catalog=newest.catalog,
        options=options,
        budget={"spent_usd": _total([r.budget.get("spent_usd") for r in records]), "composed_from": len(records)},
        logs=[log for r in records for log in r.logs],
        status="complete" if not missing else f"partial: {missing} model-item pairs not yet measured",
    )
    record.save(out_dir)
    return record


def _total(values: list[Any]) -> float | None:
    return None if any(v is None for v in values) else round(sum(values), 6)


def describe(record: RunRecord) -> str:
    """One line on what a combined run holds."""
    composed = record.options.get("composed")
    if composed:
        return (
            f"{record.status}: {len(record.models)} models, {len(record.item_ids)} items from "
            f"{len(composed['runs'])} refreshes (oldest measurement {composed['oldest_refreshes_ago']} refreshes ago)"
        )
    merged = record.options.get("merged") or []
    return f"{record.status}: {len(record.models)} models from {len(merged)} runs, {json.dumps(record.budget)}"
