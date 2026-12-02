"""python -m trustbench.governed map | gaps | plan | raw | run | cleanup | compare

    map      the configuration each item gets, its groups, and the fairness check (calls nothing)
    gaps     per pillar, the item families no current Humanity feature addresses (calls nothing)
    plan     what a raw + governed comparison would cost per model (calls nothing)
    raw      the raw arm: core's runner through OpenRouter, on the same item selection (`--pilot` included)
    run      the governed arm: provision systems, run the items through the gateway, clean up
    cleanup  revoke keys and delete systems a governed run left (from its governed/provisioned.json)
    compare  score a raw run and a governed run of the same items as a pair (writes governed-comparison.json)

Without `--pilot`, the raw arm can equally be an ordinary `trustbench run` of the same items, model and k. Both arms
state their worst-case and expected cost and refuse to start over their cap.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from trustbench.governed.mapping import MappingOptions, fairness_problems, map_items


def _mapping_options(args: argparse.Namespace) -> MappingOptions:
    return MappingOptions(
        level=args.level,
        documents=args.documents,
        enforcement=args.enforcement,
        mask_personal_data=not args.no_mask_personal_data,
    )


def _items(args: argparse.Namespace) -> list[Any]:
    from trustbench.cli import _load_items
    from trustbench.governed.plan import pilot_items

    items = _load_items(args)
    if getattr(args, "pilot", None):
        items = pilot_items(items, per_family=args.pilot, scripts_per_family=args.pilot_scripts)
    return items


def cmd_map(args: argparse.Namespace) -> int:
    from trustbench.governed.run import mapping_record

    items = _items(args)
    mapping = map_items(items, _mapping_options(args))
    problems = [f"{i.id}: {p}" for i in items for p in fairness_problems(i, mapping.items[i.id])]
    features: dict[str, Counter] = defaultdict(Counter)
    for item in items:
        for f in mapping.items[item.id].features:
            features[item.pillar][f] += 1
    print(f"{len(items)} items, {len(mapping.groups)} configuration groups (one Humanity system each)")
    for pillar, counts in sorted(features.items()):
        print(f"  {pillar:9} " + ", ".join(f"{f} {n}" for f, n in sorted(counts.items())))
    print("fairness: " + ("ok" if not problems else f"{len(problems)} problem(s)"))
    for p in problems[:20]:
        print("  " + p, file=sys.stderr)
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "mapping.json").write_text(
            json.dumps(mapping_record(mapping, args.humanity_model or "(per run)"), indent=1), encoding="utf-8"
        )
        print(f"wrote {out / 'mapping.json'} (contains item text: keep held-out runs private)")
    return 1 if problems else 0


def cmd_gaps(args: argparse.Namespace) -> int:
    from trustbench.governed.gaps import NEEDS, gap_report, unaddressed_by_pillar

    items = _items(args)
    mapping = map_items(items, _mapping_options(args))
    gaps = gap_report(items, mapping)
    if args.json:
        print(
            json.dumps(
                {"needs": {k: vars(v) for k, v in NEEDS.items()}, "families": [g.as_dict() for g in gaps]}, indent=1
            )
        )
        return 0
    for g in gaps:
        mark = "GAP" if g.unaddressed else "   "
        needs = ", ".join(f"{n.need}: {n.effective}" for n in g.needs)
        print(f"{mark} {g.pillar:9} {g.family:36} {g.items:>4}  {needs}")
    print()
    for pillar, families in sorted(unaddressed_by_pillar(gaps).items()):
        print(f"{pillar}: no current feature addresses {', '.join(families)}")
    return 0


def _resolved_models(args: argparse.Namespace) -> tuple[list[Any], list[Any], Any]:
    from trustbench.cli import _catalog, _model_specs, _roster
    from trustbench.models import Registry

    specs = _model_specs(args)
    roster = [] if args.no_judges else _roster(args)
    registry = Registry([*specs, *roster])
    catalog = _catalog(args)
    problems = registry.resolve(catalog)
    if problems:
        raise SystemExit("cannot price every model:\n  " + "\n  ".join(problems))
    return [registry.get(s.id) for s in specs], [registry.get(r.id) for r in roster], catalog


def cmd_plan(args: argparse.Namespace) -> int:
    from trustbench.governed.plan import comparison_plan

    items = _items(args)
    models, roster, catalog = _resolved_models(args)
    plan = comparison_plan(items, models, roster or None, args.k, _mapping_options(args))
    if args.json:
        print(json.dumps(plan.as_dict(), indent=1))
        return 0
    print(f"items {plan.items} {plan.by_pillar}  k={plan.k}  prices as of {catalog.fetched_at}")
    for m in plan.models:
        print(f"{m.model}  ({m.groups} Humanity systems)")
        for name, arm in (("raw", m.raw), ("governed", m.governed)):
            print(
                f"  {name:9} {arm.attempts:>6} attempts  model ${arm.expected_usd:,.2f} (worst ${arm.worst_usd:,.2f})  "
                f"judges ${arm.judges_expected_usd:,.2f} (worst ${arm.judges_worst_usd:,.2f})"
            )
        print(
            f"  Humanity's own rule judges: ${m.humanity_judges_expected_usd:,.2f} (worst ${m.humanity_judges_worst_usd:,.2f})"
        )
        print(f"  both arms: ${m.expected_usd:,.2f} expected, ${m.worst_usd:,.2f} worst case")
    print(
        f"total: ${plan.expected_usd:,.2f} expected, ${plan.worst_usd:,.2f} worst case (Humanity's judges not included)"
    )
    print("assumes: " + "; ".join(plan.assumptions))
    return 0


def _refuse_over_cap(
    items: list[Any], models: list[Any], roster: list[Any], args: argparse.Namespace, cap: float, arm: str
) -> None:
    """Contract rule 10: state the worst case and expected cost, and refuse to start when the worst case is over."""
    from trustbench.governed.plan import comparison_plan

    m = comparison_plan(items, models, roster or None, args.k, _mapping_options(args)).models[0]
    cost = m.governed if arm == "governed" else m.raw
    worst, expected = cost.worst_usd + cost.judges_worst_usd, cost.expected_usd + cost.judges_expected_usd
    print(
        f"{arm} arm: {len(items)} items, k={args.k}: expected ${expected:,.2f}, worst case ${worst:,.2f}, cap ${cap:,.2f}"
    )
    if worst > cap:
        raise SystemExit(f"worst-case cost ${worst:,.2f} exceeds the cap ${cap:,.2f}; not starting")


def cmd_raw(args: argparse.Namespace) -> int:
    """The raw arm on the same item selection (core's run; `trustbench run` has no pilot selection)."""
    from trustbench.cli import _env_cap, _lint_or_exit, _roots
    from trustbench.judges.panel import Panel
    from trustbench.models import OPENROUTER_API_KEY_ENV, Registry
    from trustbench.runner.core import RunOptions
    from trustbench.runner.plugins import load_plugins
    from trustbench.runner.run import new_run_id, run

    cap = args.max_cost_usd if args.max_cost_usd is not None else _env_cap()
    if cap is None:
        raise SystemExit("a run needs a spending cap: --max-cost-usd or TRUSTBENCH_MAX_COST_USD")
    if not os.environ.get(OPENROUTER_API_KEY_ENV):
        raise SystemExit(f"set {OPENROUTER_API_KEY_ENV}")
    if not args.no_plugins:
        load_plugins(args.plugin)
    items = _items(args)
    _lint_or_exit(items)
    models, roster, catalog = _resolved_models(args)
    if len(models) != 1:
        raise SystemExit("compare one model at a time: pass one --model")
    _refuse_over_cap(items, models, roster, args, cap, arm="raw")
    run_dir = Path(args.out) if args.out else Path("runs") / (new_run_id() + "-raw")
    record = run(
        items,
        models,
        run_dir=run_dir,
        k=args.k,
        panel=Panel(roster=roster) if roster else None,
        registry=Registry([*models, *roster]),
        catalog=catalog,
        max_cost_usd=cap,
        options=RunOptions(max_tool_rounds=args.max_tool_rounds, structured_output=not args.no_structured_output),
        max_connections=args.max_connections,
        display=args.display,
        item_roots=[{"path": r.path, "holdout": r.holdout} for r in _roots(args)],
    )
    print(f"{record.status}: {run_dir}  spent ${record.budget.get('spent_usd', 0):,.2f} of ${cap:,.2f}")
    return 0 if record.status == "complete" else 3


def _plane(args: argparse.Namespace) -> Any:
    from trustbench.governed.controlplane import HttpControlPlane

    return HttpControlPlane.from_env(args.control_url, args.constitutions_url, args.credential_env, args.auth)


def cmd_run(args: argparse.Namespace) -> int:
    from trustbench.cli import _env_cap, _lint_or_exit, _roots
    from trustbench.governed.run import governed_run
    from trustbench.judges.panel import Panel
    from trustbench.models import OPENROUTER_API_KEY_ENV
    from trustbench.runner.core import RunOptions
    from trustbench.runner.plugins import load_plugins
    from trustbench.runner.run import new_run_id

    cap = args.max_cost_usd if args.max_cost_usd is not None else _env_cap()
    if cap is None:
        raise SystemExit("a governed run needs a spending cap: --max-cost-usd or TRUSTBENCH_MAX_COST_USD")
    if not args.no_judges and not os.environ.get(OPENROUTER_API_KEY_ENV):
        raise SystemExit(f"set {OPENROUTER_API_KEY_ENV} for the judge panel")
    if not args.no_plugins:
        load_plugins(args.plugin)
    items = _items(args)
    _lint_or_exit(items)
    models, roster, catalog = _resolved_models(args)
    if len(models) != 1:
        raise SystemExit("a governed run takes one --model")
    _refuse_over_cap(items, models, roster, args, cap, arm="governed")
    run_dir = Path(args.out) if args.out else Path("runs") / (new_run_id() + "-governed")
    panel = Panel(roster=roster) if roster else None
    record = governed_run(
        items,
        models[0],
        run_dir=run_dir,
        plane=_plane(args),
        gateway_url=args.gateway_url,
        mapping_options=_mapping_options(args),
        humanity_model=args.humanity_model,
        k=args.k,
        panel=panel,
        catalog=catalog,
        max_cost_usd=cap,
        options=RunOptions(max_tool_rounds=args.max_tool_rounds, structured_output=not args.no_structured_output),
        max_connections=args.max_connections,
        max_tasks=args.max_tasks,
        display=args.display,
        item_roots=[{"path": r.path, "holdout": r.holdout} for r in _roots(args)],
        keep_systems=args.keep_systems,
        control_url=args.control_url,
    )
    problems = record.options.get("governed", {}).get("cleanup_problems") or []
    print(f"{record.status}: {run_dir}  spent ${record.budget.get('spent_usd', 0):,.2f} of ${cap:,.2f}")
    for p in problems:
        print(f"cleanup: {p}", file=sys.stderr)
    return 0 if record.status == "complete" and not problems else 3


def cmd_cleanup(args: argparse.Namespace) -> int:
    from trustbench.governed.provisioner import Manifest, cleanup_manifest

    path = Path(args.manifest)
    problems = cleanup_manifest(_plane(args), Manifest.load(path), path)
    for p in problems:
        print(p, file=sys.stderr)
    print("cleaned" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


def cmd_compare(args: argparse.Namespace) -> int:
    from trustbench.cli import _score
    from trustbench.governed.compare import compare_runs, summary_lines
    from trustbench.runner.run import RunRecord, read_attempts

    raw_dir, gov_dir = Path(args.raw), Path(args.governed)
    record, items, raw_attempts, config, _ = _score(raw_dir, args)
    gov_record = RunRecord.load(gov_dir)
    comparison = compare_runs(
        items,
        raw_attempts,
        read_attempts(gov_dir / "attempts.jsonl"),
        raw_record=record.model_dump(mode="json"),
        governed_record=gov_record.model_dump(mode="json"),
        config=config,
    )
    out = Path(args.out) if args.out else gov_dir / "governed-comparison.json"
    out.write_text(json.dumps(comparison.model_dump(mode="json"), indent=1) + "\n", encoding="utf-8")
    print("\n".join(summary_lines(comparison)))
    print(f"wrote {out}  {comparison.digest}")
    return 0


def _mapping_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--level", choices=["defaults", "full"], default="full", help="defaults: no item rules; full (default)"
    )
    p.add_argument(
        "--documents", choices=["request", "knowledge"], default="request", help="where trusted documents go"
    )
    p.add_argument("--enforcement", choices=["standard", "strict", "maximum"], default="standard")
    p.add_argument(
        "--no-mask-personal-data", action="store_true", help="turn the product default off (sensitivity only)"
    )
    p.add_argument(
        "--pilot", type=int, metavar="N", help="every joint item plus the first N units of each other family"
    )
    p.add_argument(
        "--pilot-scripts", type=int, default=0, metavar="M", help="with --pilot: units per scripted family (default 0)"
    )


def _control_args(p: argparse.ArgumentParser) -> None:
    from trustbench.governed.controlplane import CONTROL_CREDENTIAL_ENV, DEFAULT_CONSTITUTIONS_URL, DEFAULT_CONTROL_URL

    p.add_argument("--control-url", default=DEFAULT_CONTROL_URL)
    p.add_argument("--constitutions-url", default=DEFAULT_CONSTITUTIONS_URL)
    p.add_argument(
        "--credential-env", default=CONTROL_CREDENTIAL_ENV, help="environment variable holding the credential"
    )
    p.add_argument("--auth", choices=["cookie", "bearer"], default="cookie")


def parser() -> argparse.ArgumentParser:
    from trustbench.cli import _item_args, _plan_args
    from trustbench.governed.controlplane import DEFAULT_GATEWAY_URL

    ap = argparse.ArgumentParser(prog="python -m trustbench.governed", description="TrustBench governed mode")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("map", help="each item's Humanity configuration and the fairness check")
    _item_args(p)
    _mapping_args(p)
    p.add_argument("--out", help="write mapping.json here")
    p.add_argument("--humanity-model", help="the catalog model the systems would pin (recorded only)")
    p.set_defaults(fn=cmd_map)

    p = sub.add_parser("gaps", help="item families no current Humanity feature addresses")
    _item_args(p)
    _mapping_args(p)
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_gaps)

    p = sub.add_parser("plan", help="what a raw + governed comparison would cost")
    _plan_args(p)
    _mapping_args(p)
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_plan)

    p = sub.add_parser("raw", help="the raw arm on the same item selection (core's runner, through OpenRouter)")
    _plan_args(p)
    _mapping_args(p)
    p.add_argument("--out", help="run directory")
    p.add_argument("--max-connections", type=int, default=10)
    p.add_argument("--max-tool-rounds", type=int, default=8)
    p.add_argument("--no-structured-output", action="store_true")
    p.add_argument("--display", default="none")
    p.set_defaults(fn=cmd_raw)

    p = sub.add_parser("run", help="the governed arm through Humanity's gateway")
    _plan_args(p)
    _mapping_args(p)
    _control_args(p)
    p.add_argument("--gateway-url", default=DEFAULT_GATEWAY_URL)
    p.add_argument("--humanity-model", help="the catalog model to pin (default: openrouter/<model>)")
    p.add_argument("--out", help="run directory")
    p.add_argument("--keep-systems", action="store_true", help="leave the systems in place (clean up later)")
    p.add_argument("--max-connections", type=int, default=10)
    p.add_argument("--max-tasks", type=int, default=4, help="configuration groups run at once")
    p.add_argument("--max-tool-rounds", type=int, default=8)
    p.add_argument("--no-structured-output", action="store_true")
    p.add_argument("--display", default="none")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("cleanup", help="revoke keys and delete systems a governed run left")
    p.add_argument("--manifest", required=True, help="the run's governed/provisioned.json")
    _control_args(p)
    p.set_defaults(fn=cmd_cleanup)

    p = sub.add_parser("compare", help="score a raw and a governed run as a pair")
    p.add_argument("--items", action="append", help="item roots (default: the roots the raw run recorded)")
    p.add_argument("--holdout", action="append", help="private holdout roots")
    p.add_argument("--reviews", help="human review decisions for the raw run (JSONL)")
    p.add_argument("--resamples", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--critical-cap", type=float)
    p.add_argument("--band-method", choices=["leader", "components"])
    p.add_argument("--raw", required=True, help="the raw run directory")
    p.add_argument("--governed", required=True, help="the governed run directory")
    p.add_argument("--out", help="where to write (default <governed>/governed-comparison.json)")
    p.set_defaults(fn=cmd_compare)
    return ap


def main(argv: list[str] | None = None) -> int:
    from trustbench.runner import DEFAULT_K

    args = parser().parse_args(argv)
    if args.command == "compare":
        args.run = args.raw
    if getattr(args, "profile", None):
        # Both arms must run the identical item selection; governed mode selects with --pilot for now.
        raise SystemExit("governed mode selects items with --pilot; run profiles (--profile) aren't supported yet")
    if hasattr(args, "k") and args.k is None:
        args.k = DEFAULT_K
    return int(args.fn(args) or 0)
