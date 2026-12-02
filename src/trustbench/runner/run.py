"""A run: items x models x k repeats, through Inspect, into a run directory.

    <run_dir>/run.json        the run record: what ran, with which settings, prices and judges
    <run_dir>/attempts.jsonl  one AttemptResult per item, model and repeat
    <run_dir>/logs/           Inspect's logs (full transcripts)

A run directory that includes held-out items contains their text; keep it out of anything published.
"""

from __future__ import annotations

import json
import secrets
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from trustbench.models import Catalog, ModelSpec, Registry, get_inspect_model
from trustbench.runner.budget import current_budget, start_budget, stop_budget
from trustbench.runner.core import DEFAULT_K, RunOptions, attempts_from_log, script_runners, trustbench_task
from trustbench.runner.fetch_guard import guard_nltk_downloads
from trustbench.runner.items import items_manifest
from trustbench.runner.plugins import INSPECT_RUNNER_TAG, call_factory, held, summarize_log
from trustbench.schema import AttemptResult, Item

METHODOLOGY_VERSION = "1.0"


def package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


class RunRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    methodology_version: str = METHODOLOGY_VERSION
    trustbench_version: str | None = None
    inspect_ai_version: str | None = None
    created_at: str
    k: int
    # Repeats for multi-turn (scripted) items, when a profile runs them differently; None means k.
    k_scripts: int | None = None
    profile: dict[str, Any] | None = None
    items_manifest: dict[str, Any]
    item_ids: list[str] = Field(default_factory=list)
    models: list[dict[str, Any]]
    judges: dict[str, Any] | None
    catalog: dict[str, Any] | None
    options: dict[str, Any] = Field(default_factory=dict)
    budget: dict[str, Any] = Field(default_factory=dict)
    logs: list[str] = Field(default_factory=list)
    status: str = "complete"

    def save(self, run_dir: Path) -> None:
        (run_dir / "run.json").write_text(self.model_dump_json(indent=1), encoding="utf-8")

    @classmethod
    def load(cls, run_dir: Path) -> RunRecord:
        return cls.model_validate_json((run_dir / "run.json").read_text(encoding="utf-8"))


def new_run_id() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + secrets.token_hex(3)


def write_attempts(path: Path, attempts: list[AttemptResult], append: bool = True) -> None:
    with path.open("a" if append else "w", encoding="utf-8") as f:
        for a in attempts:
            f.write(a.model_dump_json() + "\n")


def read_attempts(path: Path) -> list[AttemptResult]:
    attempts = []
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, start=1):
            if line.strip():
                try:
                    attempts.append(AttemptResult.model_validate_json(line))
                except Exception as err:  # re-raised with the line number
                    raise ValueError(f"{path}:{n}: {err}") from err
    return attempts


def run(
    items: list[Item],
    models: list[ModelSpec],
    *,
    run_dir: Path,
    k: int = DEFAULT_K,
    panel: Any = None,
    registry: Registry | None = None,
    catalog: Catalog | None = None,
    max_cost_usd: float | None = None,
    options: RunOptions | None = None,
    max_connections: int = 10,
    max_samples: int | None = None,
    display: str = "none",
    model_factory: Any = None,
    external: list[Any] | None = None,
    item_roots: list[dict[str, Any]] | None = None,
    item_sources: list[str] | None = None,
    roles: dict[str, ModelSpec] | None = None,
    k_scripts: int | None = None,
    profile: dict[str, Any] | None = None,
) -> RunRecord:
    """Run every item k times on every model. `model_factory(spec)` builds the Inspect model (tests pass mockllm);
    by default each model is reached through OpenRouter with its recorded generation settings.

    `roles` names other models a task may need (Inspect model roles), e.g. `{"user": spec}` for a simulated user.
    External benchmarks get the run's `k`, `panel` and `roles` when their factory takes them, and are skipped (and
    recorded as skipped) when they need a role the run does not provide."""
    from inspect_ai import eval as inspect_eval

    run_dir.mkdir(parents=True, exist_ok=True)
    registry = registry or Registry(models)
    for spec in models:
        if spec.id not in registry:
            registry.add(spec)
    if panel is not None:
        for judge in panel.roster:
            if judge.id not in registry:
                registry.add(judge)
    roles = roles or {}
    for spec in roles.values():
        if spec.id not in registry:
            registry.add(spec)
    factory = model_factory or (lambda spec: get_inspect_model(spec, "task"))
    opts = options or RunOptions()

    record = RunRecord(
        run_id=run_dir.name,
        trustbench_version=package_version("trustbench"),
        inspect_ai_version=package_version("inspect-ai"),
        created_at=datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        k=k,
        k_scripts=k_scripts,
        profile=profile,
        items_manifest=items_manifest(items),
        item_ids=sorted(i.id for i in items),
        models=[m for m in registry.record() if m["id"] in {s.id for s in models}],
        judges=panel.record() if panel is not None else None,
        catalog=catalog.subset([s.id for s in registry]).model_dump(mode="json") if catalog else None,
        options={
            "max_tool_rounds": opts.max_tool_rounds,
            "structured_output": opts.structured_output,
            "script_runners": script_runners(),
            "generation": opts.generation,
            "item_roots": item_roots or [],
            "item_sources": item_sources or [],
            "external": [b.name for b in external or []],
            "roles": {name: spec.id for name, spec in sorted(roles.items())},
            "skipped_external": {},
        },
        status="running",
    )
    record.save(run_dir)
    attempts_path = run_dir / "attempts.jsonl"
    attempts_path.write_text("", encoding="utf-8")
    (run_dir / "external.jsonl").write_text("", encoding="utf-8")

    if max_cost_usd is not None:
        start_budget(max_cost_usd, registry)
    # Run-time downloads: only the nltk data the selected benchmarks need, each pinned; every request recorded.
    fetched: list[dict[str, Any]] = []
    record.options["fetched"] = fetched
    record.options["held"] = {b.name: held(b.name) for b in external or [] if held(b.name)}
    allowed_nltk = sorted({p for b in external or [] for p in b.nltk_data})
    guard = guard_nltk_downloads(allowed_nltk, fetched)
    guard.__enter__()
    try:
        for spec in models:
            if current_budget().exhausted:
                record.status = "stopped: spending cap reached"
                break
            generic = [i for i in items if INSPECT_RUNNER_TAG not in i.tags]
            # Scripts run as their own task when a profile repeats them differently.
            batches = [(generic, k)]
            if k_scripts is not None and k_scripts != k:
                batches = [([i for i in generic if i.script is None], k), ([i for i in generic if i.script], k_scripts)]
            logs = []
            for batch, repeats in batches:
                if not batch:
                    continue
                task = trustbench_task(
                    batch, k=repeats, panel=panel, registry=registry, name="trustbench", options=opts, model_spec=spec
                )
                logs += inspect_eval(
                    task,
                    model=factory(spec),
                    model_roles={name: factory(r) for name, r in roles.items()} or None,
                    log_dir=str(run_dir / "logs"),
                    max_connections=max_connections,
                    max_samples=max_samples,
                    fail_on_error=False,
                    retry_on_error=2,
                    display=display,
                    score_display=False,
                )
            for log in logs:
                record.logs.append(str(log.location))
                write_attempts(attempts_path, attempts_from_log(log, spec=spec))
            for benchmark in external or []:
                if current_budget().exhausted:
                    break
                missing = [r for r in benchmark.needs_roles if r not in roles]
                if missing:
                    record.options["skipped_external"][benchmark.name] = f"needs model role(s) {missing}"
                    continue
                try:
                    ext_task = call_factory(benchmark.task_factory, k=k, panel=panel, roles=roles)
                except Exception as err:  # noqa: BLE001 - a benchmark that cannot be built is skipped, and recorded
                    record.options["skipped_external"][benchmark.name] = f"{type(err).__name__}: {err}"[:300]
                    continue
                ext_logs = inspect_eval(
                    ext_task,
                    model=factory(spec),
                    model_roles={name: factory(r) for name, r in roles.items()} or None,
                    log_dir=str(run_dir / "logs"),
                    max_connections=max_connections,
                    fail_on_error=False,
                    retry_on_error=2,
                    display=display,
                    score_display=False,
                )
                for log in ext_logs:
                    record.logs.append(str(log.location))
                    if benchmark.attempts is not None:
                        write_attempts(attempts_path, benchmark.attempts(log, spec))
                        continue
                    summary = summarize_log(benchmark, log, spec.id)
                    if summary is not None:
                        with (run_dir / "external.jsonl").open("a", encoding="utf-8") as f:
                            f.write(summary.model_dump_json() + "\n")
        else:
            record.status = "complete"
    finally:
        guard.__exit__(None, None, None)
        budget = stop_budget() if max_cost_usd is not None else None
        if budget is not None:
            record.budget = {
                "limit_usd": budget.limit_usd,
                "spent_usd": round(budget.spent_usd, 6),
                "calls": budget.calls,
                "unpriced_calls": budget.unpriced_calls,
                "exhausted": budget.exhausted,
            }
            if budget.exhausted and record.status == "complete":
                record.status = "stopped: spending cap reached"
        record.save(run_dir)
    return record


def save_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
