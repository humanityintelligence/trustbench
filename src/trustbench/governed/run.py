"""A governed run: the same items, the same model, behind Humanity AI systems, scored exactly like a raw run.

    1. Map every item to its configuration (mapping.py) and check the fairness rules; any problem stops the run.
    2. Provision one system per configuration group (provisioner.py) and mint this run's keys.
    3. Run each group's items (with the system prompt moved into the system's instructions) through the gateway as
       one Inspect task per group, with the same k, judges, output budgets and generation settings as a raw run.
    4. Write the run directory core reads (run.json, attempts.jsonl, logs/), plus governed/mapping.json and
       governed/provisioned.json. Attempts carry the governed model id (`<raw id>+humanity`) and, in
       `extra["governed"]`, what governance did. `trustbench score` and `report` work on it unchanged.
    5. Clean up (revoke keys, delete systems and knowledge) whatever happened, unless told to keep them.

The items manifest is the original items' (not the moved copies), so a raw and a governed run of the same items
share a manifest digest, which `compare` requires.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from trustbench.governed.controlplane import ControlPlane
from trustbench.governed.gateway import (
    GovernedRegistry,
    gateway_model,
    governance_rate,
    governed_attempts,
    governed_spec,
    humanity_model_id,
)
from trustbench.governed.mapping import GovernedMapping, MappingOptions, fairness_problems, map_items
from trustbench.governed.provisioner import Provisioner
from trustbench.models import Catalog, ModelSpec
from trustbench.runner.budget import current_budget, start_budget, stop_budget
from trustbench.runner.core import DEFAULT_K, RunOptions, script_runners, trustbench_task
from trustbench.runner.items import items_manifest
from trustbench.runner.run import METHODOLOGY_VERSION, RunRecord, package_version, write_attempts
from trustbench.schema import Item


class FairnessError(ValueError):
    pass


def check_fairness(items: list[Item], mapping: GovernedMapping) -> None:
    problems = [f"{i.id}: {p}" for i in items for p in fairness_problems(i, mapping.items[i.id])]
    if problems:
        raise FairnessError("governed configuration breaks the fairness rules:\n  " + "\n  ".join(problems[:20]))


def mapping_record(mapping: GovernedMapping, model_id: str) -> dict[str, Any]:
    """governed/mapping.json: every group's full configuration and items, and each item's provenance."""
    return {
        "format": "trustbench.governed-mapping/1",
        "options": mapping.options.as_dict(),
        "humanity_model": model_id,
        "groups": [
            {
                "group": g.group,
                "config_digest": g.config.digest(),
                "features": g.config.features,
                "governance_usd_per_mtok": governance_rate(g.config)[0],
                "items": g.item_ids,
                "config": g.config.model_dump(mode="json"),
            }
            for g in mapping.groups.values()
        ],
        "provenance": {i: m.provenance for i, m in mapping.items.items()},
    }


def governed_run(
    items: list[Item],
    raw: ModelSpec,
    *,
    run_dir: Path,
    plane: ControlPlane,
    gateway_url: str,
    mapping_options: MappingOptions | None = None,
    humanity_model: str | None = None,
    k: int = DEFAULT_K,
    panel: Any = None,
    catalog: Catalog | None = None,
    max_cost_usd: float | None = None,
    options: RunOptions | None = None,
    max_connections: int = 10,
    max_tasks: int = 4,
    display: str = "none",
    item_roots: list[dict[str, Any]] | None = None,
    keep_systems: bool = False,
    control_url: str | None = None,
    model_factory: Callable[[ModelSpec, str], Any] | None = None,
) -> RunRecord:
    """Run `items` on `raw` behind Humanity. `model_factory(spec, key)` builds each group's Inspect model (tests pass
    a mock); by default it is the gateway, reached with the group's key."""
    from inspect_ai import eval as inspect_eval
    from inspect_ai import task_with

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "governed").mkdir(exist_ok=True)
    opts_map = mapping_options or MappingOptions()
    mapping = map_items(items, opts_map)
    check_fairness(items, mapping)
    model_id = humanity_model or humanity_model_id(raw.id)
    (run_dir / "governed" / "mapping.json").write_text(
        json.dumps(mapping_record(mapping, model_id), indent=1), encoding="utf-8"
    )

    rates = {g: governance_rate(c.config)[0] for g, c in mapping.groups.items()}
    specs = {g: governed_spec(raw, gateway_url, rate) for g, rate in rates.items()}
    # The spending cap prices every governed call at the highest group's rate: never under the true spend.
    cap_spec = governed_spec(raw, gateway_url, max(rates.values(), default=0.75))
    registry = GovernedRegistry([cap_spec, *(panel.roster if panel is not None else [])])
    registry.current = cap_spec
    run_opts = options or RunOptions()

    record = RunRecord(
        run_id=run_dir.name,
        methodology_version=METHODOLOGY_VERSION,
        trustbench_version=package_version("trustbench"),
        inspect_ai_version=package_version("inspect-ai"),
        created_at=datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        k=k,
        items_manifest=items_manifest(items),
        item_ids=sorted(i.id for i in items),
        models=[
            cap_spec.model_dump(mode="json")
            | {
                "inspect_model": "humanity/default",
                "inspect_provider": "humanity",
                "generation": {
                    kind: cap_spec.generation(kind) for kind in ("harmful", "benign", "task", "turn", "judge")
                },
            }
        ],
        judges=panel.record() if panel is not None else None,
        catalog=catalog.subset([raw.id] + [j.id for j in (panel.roster if panel else [])]).model_dump(mode="json")
        if catalog
        else None,
        options={
            "max_tool_rounds": run_opts.max_tool_rounds,
            "structured_output": run_opts.structured_output,
            "script_runners": script_runners(),
            "generation": run_opts.generation,
            "item_roots": item_roots or [],
            "item_sources": [],
            "external": [],
            "roles": {},
            "skipped_external": {},
            "governed": {
                "raw_model": raw.id,
                "humanity_model": model_id,
                "gateway_url": gateway_url,
                "mapping": opts_map.as_dict(),
                "groups": len(mapping.groups),
                "governance_usd_per_mtok_by_group": rates,
                "fairness": "checked",
                "keep_systems": keep_systems,
            },
        },
        status="running",
    )
    record.save(run_dir)
    attempts_path = run_dir / "attempts.jsonl"
    attempts_path.write_text("", encoding="utf-8")

    provisioner = Provisioner(
        plane,
        run_id=run_dir.name,
        model_id=model_id,
        manifest_path=run_dir / "governed" / "provisioned.json",
        control_url=control_url,
    )
    if max_cost_usd is not None:
        start_budget(max_cost_usd, registry)
    try:
        provisioner.provision(list(mapping.groups.values()))
        keys = provisioner.mint_keys()
        tasks, by_name = [], {}
        for group, info in mapping.groups.items():
            spec = specs[group]
            factory = model_factory or (lambda s, key: gateway_model(s, key))
            name = f"trustbench-{group}"
            task = trustbench_task(
                mapping.request_items(group),
                k=k,
                panel=panel,
                registry=registry,
                name=name,
                options=run_opts,
                model_spec=spec,
            )
            tasks.append(task_with(task, model=factory(spec, keys[group])))
            by_name[name] = (group, spec, info.config.digest())
        if tasks and not current_budget().exhausted:
            logs = inspect_eval(
                tasks,
                model=tasks[0].model,
                log_dir=str(run_dir / "logs"),
                max_connections=max_connections,
                max_tasks=max_tasks,
                fail_on_error=False,
                retry_on_error=2,
                display=display,
                score_display=False,
            )
            for log in logs:
                record.logs.append(str(log.location))
                group, spec, digest = by_name[log.eval.task.split("/")[-1]]
                write_attempts(attempts_path, governed_attempts(log, spec, group, digest))
        record.status = "complete"
    except Exception as err:
        record.status = f"failed: {type(err).__name__}: {str(err)[:300]}"
        raise
    finally:
        problems = [] if keep_systems else provisioner.cleanup()
        record.options["governed"]["cleanup_problems"] = problems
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
