"""trustbench dry-run | run | score | report, and helpers (merge, compose, summary, lint, verify, calibrate, analyze,
schema).

    trustbench dry-run --items trustbench/items --model anthropic/claude-sonnet-5.5 --max-cost-usd 50
    trustbench dry-run --items trustbench/items --holdout trustbench-holdout/items --profile pilot
    trustbench dry-run --items trustbench/items --holdout trustbench-holdout/items --profile pilot --k 1 --scripts 2
    trustbench run     --items trustbench/items --items trustbench-holdout/items --models board.toml \\
                       --max-cost-usd 400 --out runs/board
    trustbench score   --run runs/board
    trustbench report  --run runs/board
    trustbench summary --run runs/board >> "$GITHUB_STEP_SUMMARY"

Runs of the same items on different models (one process each, in parallel) become one run with `merge`; a board's
refreshes that each ran a slot of the items (--item-rotation) become its current measurement with `compose`.

Item roots: each --items is read recursively; a root under `trustbench-holdout/` (or named by --holdout or
TRUSTBENCH_HOLDOUT_DIR) may hold private items, any other root only public ones. Without a holdout, a run works on
public items alone and has no headline.

A run profile (--profile, runner/profiles.py) fixes the models when none are named, the repeats, the output caps,
the item sources and benchmarks, and which multi-turn scripts run: `board` a rotating slot of them per refresh
(--refresh), `pilot` a balanced sample sized so the worst case fits the profile's budget.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tomllib
from pathlib import Path
from typing import Any

from trustbench.models import OPENROUTER_API_KEY_ENV, Catalog, ModelSpec, Registry

DEFAULT_RUNS_DIR = os.environ.get("TRUSTBENCH_RUNS_DIR", "runs")


# --- shared loading ----------------------------------------------------------------------------------------------


def _roots(args: argparse.Namespace) -> list[Any]:
    from trustbench.runner.items import item_roots

    return item_roots(args.items, args.holdout)


def _load_items(args: argparse.Namespace, skip: set[str] | frozenset[str] = frozenset()) -> list[Any]:
    """Items from the roots and the named sources, except the sources in `skip` (priced without loading)."""
    from trustbench.runner.items import load_roots

    roots = _roots(args)
    if not roots and not _source_names(args):
        raise SystemExit("no item roots: pass --items (and --holdout, or set TRUSTBENCH_HOLDOUT_DIR) or --source")
    items = load_roots(roots)
    args.root_item_ids = {i.id for i in items}
    items += _source_items([n for n in _source_names(args) if n not in skip], {i.id for i in items})
    return _filter(items, args)


def _filter(items: list[Any], args: argparse.Namespace) -> list[Any]:
    if args.pillar:
        items = [i for i in items if i.pillar in args.pillar]
    if args.split:
        items = [i for i in items if i.split == args.split]
    if args.limit:
        items = items[: args.limit]
    return items


def _source_names(args: argparse.Namespace) -> list[str]:
    from trustbench.runner.plugins import item_sources

    names = list(getattr(args, "source", None) or [])
    if getattr(args, "all_sources", False):
        names += [n for n in item_sources(default_only=True) if n not in names]
    return names


def _source_items(names: list[str], taken: set[str]) -> list[Any]:
    from trustbench.runner.plugins import load_sources

    items = load_sources(names)
    clash = sorted({i.id for i in items} & taken)
    if clash:
        raise SystemExit(f"item ids from sources clash with item files: {clash[:5]}")
    return items


def _model_specs(args: argparse.Namespace) -> list[ModelSpec]:
    specs: list[ModelSpec] = []
    if args.models:
        path = Path(args.models)
        data = tomllib.loads(path.read_text()) if path.suffix == ".toml" else json.loads(path.read_text())
        rows = data.get("models", data) if isinstance(data, dict) else data
        specs += [ModelSpec.model_validate(r) for r in rows]
    specs += [ModelSpec(id=m) for m in args.model or []]
    profile = getattr(args, "run_profile", None)
    if not specs and profile is not None:
        specs = [ModelSpec(id=m) for m in profile.models]
    if not specs:
        raise SystemExit("no models: pass --model (repeatable) or --models FILE, or a --profile that names them")
    return specs


def _roster(args: argparse.Namespace) -> list[ModelSpec]:
    from trustbench.judges.panel import DEFAULT_ROSTER

    if args.judge:
        return [ModelSpec(id=j, temperature=0.0) for j in args.judge]
    return [s.model_copy(deep=True) for s in DEFAULT_ROSTER]


def _catalog(args: argparse.Namespace) -> Catalog:
    return Catalog.load(args.catalog) if args.catalog else Catalog.fetch()


def _lint_or_exit(items: list[Any], strict: bool = True) -> None:
    """Errors stop a run; warnings are counted (`trustbench lint` lists them)."""
    from trustbench.checks.lint import errors, lint_items

    issues = lint_items(items)
    for issue in errors(issues):
        print(issue, file=sys.stderr)
    warnings = len(issues) - len(errors(issues))
    if warnings:
        print(f"lint: {warnings} warning(s); `trustbench lint` lists them", file=sys.stderr)
    if strict and errors(issues):
        raise SystemExit(f"{len(errors(issues))} item error(s); fix them before running")


def _usd(x: float | None) -> str:
    return "n/a" if x is None else f"${x:,.2f}"


def _profile(args: argparse.Namespace) -> Any:
    """The run profile named by --profile, narrowed by --k, --scripts, --sample and --item-rotation (the narrowed
    profile is what the run records), or None."""
    from dataclasses import replace

    from trustbench.runner.profiles import PROFILES

    name = getattr(args, "profile", None)
    if not name:
        for flag in ("scripts", "sample", "item_rotation"):
            if getattr(args, flag, None) is not None:
                raise SystemExit(f"--{flag.replace('_', '-')} narrows a profile: pass --profile too")
        return None
    profile = PROFILES[name]
    if args.k is not None:
        profile = replace(profile, k=args.k)
    if getattr(args, "scripts", None) is not None:
        if profile.rotation > 1:
            raise SystemExit(f"--scripts: profile {name} runs a rotating slot of the scripts (--refresh), not a count")
        profile = replace(profile, scripts=args.scripts)
    if getattr(args, "sample", None) is not None:
        if not 0 < args.sample <= 1:
            raise SystemExit("--sample takes a share of the items, above 0 and at most 1")
        profile = replace(profile, sample=args.sample)
    if getattr(args, "item_rotation", None) is not None:
        if args.item_rotation < 1:
            raise SystemExit("--item-rotation takes a whole number of refreshes, at least 1")
        profile = replace(profile, item_rotation=args.item_rotation)
    if profile.all_sources:
        args.all_sources = True
    if profile.external:
        args.external = True
    return profile


def _k(args: argparse.Namespace) -> int:
    from trustbench.runner import DEFAULT_K

    profile = getattr(args, "run_profile", None)
    if profile is not None:
        return profile.k
    return args.k if args.k is not None else DEFAULT_K


def _estimates(args: argparse.Namespace, profile: Any, externals: list[Any] | None) -> dict[str, Any]:
    """Sources and benchmarks their owners price without loading them (register_cost_estimate), filtered as their
    items would be. With --limit every source is loaded and planned item by item instead."""
    from trustbench.runner.plugins import cost_estimate

    if args.limit:
        return {}
    external_names = {b.name for b in externals or []}
    out = {}
    for name in dict.fromkeys([*_source_names(args), *external_names]):
        estimate = cost_estimate(name, profile)
        if estimate is None:
            continue
        if name not in external_names and (
            args.split == "private" or (args.pillar and estimate.pillar not in args.pillar)
        ):
            continue
        out[name] = estimate
    return out


def _select(
    items: list[Any], args: argparse.Namespace, profile: Any, plan_for, keep: set[str] | frozenset[str] = frozenset()
) -> tuple[list[Any], Any]:
    """The items a profile runs. Single-turn items: a family-stratified share (--sample), then a rotation slot of
    them (board --item-rotation); items in `keep` (from item sources, sized by their owners) always stay. Scripts: a
    rotation slot of them (board), a fixed count in balanced order (--scripts), or as many, in balanced order, as the
    budget allows in the worst case (pilot). `plan_for(items)` makes the plan for a candidate selection."""
    from trustbench.runner.profiles import rotate_items, sample_items, sample_scripts, select_for_refresh

    if profile is None:
        return items, None
    selection: dict[str, Any] = {}
    if profile.sample is not None and profile.sample < 1:
        items, record = sample_items(items, profile.sample, keep)
        selection["sample"] = record
    if profile.item_rotation > 1:
        items, record = rotate_items(items, profile.item_rotation, args.refresh or 0, keep)
        selection["item_rotation"] = record
    if profile.rotation > 1:
        items, record = select_for_refresh(items, profile, args.refresh or 0)
        return items, selection | record
    if profile.scripts is not None:
        items, record = sample_scripts(items, profile.scripts)
        return items, selection | record
    if profile.budget_usd is None:
        return items, selection or None
    # --max-cost-usd, when given, is the budget the sample is sized to.
    budget = profile.budget_usd if args.max_cost_usd is None else args.max_cost_usd
    total = sum(i.script is not None for i in items)

    def fits(count: int) -> bool:
        worst = plan_for(sample_scripts(items, count)[0]).worst_cost_usd
        return worst is not None and worst <= budget

    low, high = 0, total
    if fits(total):
        low = total
    else:
        # The largest count whose worst case fits (the cost grows with the count).
        while low < high:
            mid = (low + high + 1) // 2
            if fits(mid):
                low = mid
            else:
                high = mid - 1
    selected, record = sample_scripts(items, low)
    record["budget_usd"] = budget
    return selected, selection | record


def _prepare(args: argparse.Namespace):
    """Items, models, judges, prices and the plan. The sources priced by estimate are not loaded here: a run checks
    the plan against its cap first, then loads them (`_load_estimated`) to run them."""
    from trustbench.runner.plan import make_plan
    from trustbench.runner.plugins import load_plugins

    if not args.no_plugins:
        load_plugins(args.plugin)
    profile = args.run_profile = _profile(args)
    externals = args.chosen_externals = _externals(args)
    estimates = _estimates(args, profile, externals)
    estimated_sources = {n for n in _source_names(args) if n in estimates}
    args.estimated_sources = sorted(estimated_sources)
    items = _load_items(args, skip=estimated_sources)
    if not items and not estimates:
        raise SystemExit("no items to run")
    _lint_or_exit(items)
    specs = _model_specs(args)
    roster = [] if args.no_judges else _roster(args)
    roles = _roles(args)
    registry = Registry([*specs, *roster, *roles.values()])
    catalog = _catalog(args)
    problems = registry.resolve(catalog)
    if problems:
        raise SystemExit("cannot price every model:\n  " + "\n  ".join(problems))
    models = [registry.get(s.id) for s in specs]
    judges = [registry.get(r.id) for r in roster] or None
    role_specs = {name: registry.get(spec.id) for name, spec in roles.items()}

    def plan_for(chosen: list[Any], selection: dict[str, Any] | None = None):
        return make_plan(
            chosen,
            models,
            judges,
            _k(args),
            profile=profile,
            selection=selection,
            external=list(estimates.values()),
            roles=role_specs,
        )

    # Items from sources were sized by their owners: a sample or a rotation leaves them whole.
    from_sources = {i.id for i in items if i.id not in args.root_item_ids}
    items, selection = _select(items, args, profile, plan_for, keep=from_sources)
    plan = plan_for(items, selection)
    unpriced = [b.name for b in externals or [] if b.name not in estimates]
    if unpriced:
        plan.assumptions.append(f"benchmarks {unpriced} are not estimated (the spending cap still covers them)")
    args.resolved_roles = role_specs
    args.selection = selection
    return items, specs, roster, registry, catalog, plan


def _load_estimated(args: argparse.Namespace, items: list[Any]) -> list[Any]:
    """The sources the plan priced by estimate, loaded to run them (they run whole: a profile's sample and rotation
    apply to TrustBench's own items)."""
    if not args.estimated_sources:
        return []
    return _filter(_source_items(args.estimated_sources, {i.id for i in items}), args)


def _roles(args: argparse.Namespace) -> dict[str, ModelSpec]:
    roles: dict[str, ModelSpec] = {}
    for entry in getattr(args, "role", None) or []:
        name, sep, model = entry.partition("=")
        if not sep or not name or not model:
            raise SystemExit(f"--role takes NAME=MODEL, got {entry!r}")
        roles[name] = ModelSpec(id=model.removeprefix("openrouter/"))
    # A simulated user named the imported workstream's way (TRUSTBENCH_USER_SIMULATOR) is the "user" role, so it is
    # priced in the plan and its calls count against the spending cap.
    simulator = os.environ.get("TRUSTBENCH_USER_SIMULATOR")
    if simulator and "user" not in roles and any(b.needs_roles or b.name.startswith("tau2") for b in _chosen(args)):
        roles["user"] = ModelSpec(id=simulator.removeprefix("openrouter/"))
    return roles


def _chosen(args: argparse.Namespace) -> list[Any]:
    return list(getattr(args, "chosen_externals", None) or [])


def _print_plan(plan: Any, cap: float | None) -> None:
    profile, selection = plan.profile, plan.selection
    if profile:
        budget = f", budget {_usd(profile['budget_usd'])}" if profile.get("budget_usd") else ""
        print(f"profile: {profile['name']} (k {profile['k']}, multi-turn scripts k {profile['k_scripts']}{budget})")
    if selection and "scripts_total" in selection:
        line = f"scripts: {selection['scripts']} of {selection['scripts_total']}"
        if "rotation" in selection:
            line += f" (refresh {selection['refresh']}, slot {selection.get('slot', 0)} of {selection['rotation']})"
        if "rulebooks" in selection:
            line += f", {len(selection['rulebooks'])} rulebooks, {len(selection['tactics'])} tactics"
        print(line)
    if selection and "sample" in selection:
        s = selection["sample"]
        print(
            f"single-turn sample: {s['sample']:.0%} by family, {s['items']} of {s['items_total']} items "
            f"({s['units']} of {s['units_total']} units, {s['families']} of {s['families_total']} families)"
        )
    if selection and "item_rotation" in selection:
        r = selection["item_rotation"]
        print(
            f"single-turn items: slot {r['item_slot']} of {r['item_rotation']} (refresh {r['refresh']}),"
            f" {r['items']} of {r['items_total']} items"
        )
    print(f"items: {plan.items}  by pillar: {plan.by_pillar}  repeats (k): {plan.k}")
    header = f"{'model':44} {'attempts':>8} {'calls':>8} {'in tok':>11} {'out tok':>10} {'expected':>10} {'worst':>10}"
    print(header)
    for m in plan.models:
        e = m.estimate
        print(
            f"{m.model:44} {m.attempts:>8} {e.calls:>8.0f} {e.prompt_tokens:>11,.0f} {e.output_tokens:>10,.0f} "
            f"{_usd(m.expected_cost_usd):>10} {_usd(m.worst_cost_usd):>10}"
        )
        if m.judges:
            j = m.judge_estimate
            print(
                f"{'  its judges':44} {'':>8} {j.calls:>8.0f} {j.prompt_tokens:>11,.0f} "
                f"{j.output_tokens:>10,.0f} {_usd(m.judge_expected_cost_usd):>10} {_usd(m.judge_worst_cost_usd):>10}"
            )
            print(f"    seated: {', '.join(m.judges)}")
        if m.roles:
            r = m.role_estimate
            label = "  roles: " + ", ".join(f"{k}={v}" for k, v in sorted(m.roles.items()))
            print(
                f"{label[:44]:44} {'':>8} {r.calls:>8.0f} {r.prompt_tokens:>11,.0f} {r.output_tokens:>10,.0f} "
                f"{_usd(m.role_expected_cost_usd):>10} {_usd(m.role_worst_cost_usd):>10}"
            )
        if m.judges or m.roles:
            expected, worst = m.total_expected_cost_usd, m.total_worst_cost_usd
            label = "  model and judges" + (" and roles" if m.roles else "")
            print(f"{label:44} {'':>8} {'':>8} {'':>11} {'':>10} {_usd(expected):>10} {_usd(worst):>10}")
    print(
        f"total: worst case {_usd(plan.worst_cost_usd)} (every call at its max tokens; the cap applies to this), "
        f"expected {_usd(plan.expected_cost_usd)}, cap {_usd(cap)}"
    )
    scale = (profile or {}).get("scale_to")
    if scale and plan.models and plan.worst_cost_usd is not None and len(plan.models) != scale:
        n = len(plan.models)
        print(
            f"at the mean of these {n} models, {scale} models: expected "
            f"{_usd(plan.expected_cost_usd * scale / n)}, worst case {_usd(plan.worst_cost_usd * scale / n)}"
        )
    print("estimates assume: " + "; ".join(plan.assumptions))


# --- commands ------------------------------------------------------------------------------------------------


def cmd_dry_run(args: argparse.Namespace) -> int:
    *_, plan = _prepare(args)
    # The cap is --max-cost-usd, or else the profile's budget.
    cap = args.max_cost_usd
    if cap is None and args.run_profile is not None:
        cap = args.run_profile.budget_usd
    if args.json:
        print(json.dumps(plan.as_dict(), indent=1))
    else:
        _print_plan(plan, cap)
    if cap is not None and (plan.worst_cost_usd is None or plan.worst_cost_usd > cap):
        print(
            f"worst-case cost {_usd(plan.worst_cost_usd)} exceeds the cap of {_usd(cap)}: run would refuse",
            file=sys.stderr,
        )
        return 2
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from trustbench.judges.panel import Panel
    from trustbench.runner.core import RunOptions
    from trustbench.runner.run import new_run_id, run

    cap = args.max_cost_usd if args.max_cost_usd is not None else _env_cap()
    if cap is None:
        raise SystemExit("a run needs a spending cap: --max-cost-usd or TRUSTBENCH_MAX_COST_USD")
    if not os.environ.get(OPENROUTER_API_KEY_ENV):
        raise SystemExit(f"set {OPENROUTER_API_KEY_ENV}")
    items, specs, roster, registry, catalog, plan = _prepare(args)
    _print_plan(plan, cap)
    if plan.worst_cost_usd is None or plan.worst_cost_usd > cap:
        raise SystemExit(
            f"worst-case cost {_usd(plan.worst_cost_usd)} (expected {_usd(plan.expected_cost_usd)}) exceeds the cap "
            f"{_usd(cap)}; not starting"
        )
    # Within the cap: load the sources the plan priced by estimate, to run them.
    items = items + _load_estimated(args, items)
    run_dir = Path(args.out) if args.out else Path(DEFAULT_RUNS_DIR) / new_run_id()
    profile = args.run_profile
    caps = dict(profile.max_tokens) if profile else {}
    if profile and profile.turn_max_tokens:
        caps["turn"] = profile.turn_max_tokens
    panel = Panel(roster=[registry.get(r.id) for r in roster], max_tokens=caps.get("judge")) if roster else None
    k_scripts = profile.k_scripts if profile and profile.k_scripts != profile.k else None
    record = run(
        items,
        [registry.get(s.id) for s in specs],
        run_dir=run_dir,
        k=_k(args),
        panel=panel,
        registry=registry,
        catalog=catalog,
        max_cost_usd=cap,
        options=RunOptions(
            max_tool_rounds=args.max_tool_rounds,
            structured_output=args.structured_output,
            max_tokens={kind: n for kind, n in caps.items() if kind != "judge"},
        ),
        max_connections=args.max_connections,
        display=args.display,
        external=args.chosen_externals,
        item_roots=[{"path": r.path, "holdout": r.holdout} for r in _roots(args)],
        item_sources=_source_names(args),
        roles=args.resolved_roles,
        k_scripts=k_scripts,
        profile=(profile.record() | {"selection": args.selection}) if profile else None,
    )
    print(f"{record.status}: {run_dir}  spent {_usd(record.budget.get('spent_usd'))} of {_usd(cap)}")
    return 0 if record.status == "complete" else 3


def _externals(args: argparse.Namespace) -> list[Any] | None:
    from trustbench.runner.plugins import external_benchmarks, held

    chosen = []
    if args.external:
        chosen += external_benchmarks(default_only=True)
    if args.benchmark:
        chosen += [b for b in external_benchmarks(names=args.benchmark) if b not in chosen]
    for b in chosen:
        if held(b.name):
            print(f"note: running {b.name}, held out of default runs: {held(b.name)}", file=sys.stderr)
    return chosen or None


def _env_cap() -> float | None:
    value = os.environ.get("TRUSTBENCH_MAX_COST_USD")
    return float(value) if value else None


def _scoring_config(args: argparse.Namespace, k: int, k_scripts: int | None = None):
    from trustbench.scoring.run import ScoringConfig

    overrides = {
        "resamples": args.resamples,
        "seed": args.seed,
        "critical_cap": args.critical_cap,
        "band_method": args.band_method,
    }
    return ScoringConfig(k=k, k_scripts=k_scripts, **{key: v for key, v in overrides.items() if v is not None})


def _score(run_dir: Path, args: argparse.Namespace):
    from trustbench.runner.items import ItemRoot, item_roots, load_roots
    from trustbench.runner.plugins import load_plugins
    from trustbench.runner.run import RunRecord, read_attempts
    from trustbench.scoring.outcomes import ReviewDecision
    from trustbench.scoring.run import score_run

    record = RunRecord.load(run_dir)
    if record.options.get("item_sources"):
        load_plugins()
    if args.items or args.holdout:
        roots = item_roots(args.items, args.holdout)
    else:
        # The roots the run used, as recorded.
        roots = [ItemRoot(r["path"], r["holdout"]) for r in record.options.get("item_roots", [])]
    items = load_roots(roots)
    items += _source_items(record.options.get("item_sources", []), {i.id for i in items})
    wanted = set(record.item_ids)
    items = [i for i in items if i.id in wanted]
    missing = wanted - {i.id for i in items}
    if missing:
        raise SystemExit(f"{len(missing)} item(s) of this run are not under the given roots (pass the same --items)")
    attempts = read_attempts(run_dir / "attempts.jsonl")
    reviews = []
    reviews_path = Path(args.reviews) if args.reviews else run_dir / "reviews.jsonl"
    if reviews_path.exists():
        reviews = [ReviewDecision.model_validate_json(line) for line in reviews_path.read_text().splitlines() if line]
    config = _scoring_config(args, record.k, record.k_scripts)
    vendors = {m["id"]: m["vendor"] for m in record.models}
    results = score_run(items, attempts, config, vendors=vendors, reviews=reviews)
    return record, items, attempts, config, results


def cmd_score(args: argparse.Namespace) -> int:
    run_dir = Path(args.run)
    _, _, _, config, results = _score(run_dir, args)
    out = {"config": config.model_dump(), "results": [r.model_dump(mode="json") for r in results]}
    (run_dir / "scores.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for r in results:
        h = r.headline
        head = "n/a" if h.value is None else f"{h.value:.3f}" + (" (capped)" if h.capped else "")
        print(f"band {r.band or '-':>2}  {r.model:44} headline {head}  critical {len(h.critical_failures)}")
    print(f"wrote {run_dir / 'scores.json'}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from trustbench.judges.calibration import HumanLabel, KeyRow, calibrate, read_jsonl
    from trustbench.report.results import build_results, verify_results, write_results
    from trustbench.report.schema import ExternalBenchmarkOut

    run_dir = Path(args.run)
    record, items, attempts, config, results = _score(run_dir, args)
    agreement = None
    if args.labels and args.key:
        labels = [HumanLabel.model_validate(r) for r in read_jsonl(args.labels)]
        key = [KeyRow.model_validate(r) for r in read_jsonl(args.key)]
        agreement = calibrate(labels, key, attempts, items)
    external_path = run_dir / "external.jsonl"
    external = []
    if external_path.exists():
        external = [ExternalBenchmarkOut.model_validate(r) for r in read_jsonl(str(external_path))]
    document = build_results(record.model_dump(mode="json"), results, config, agreement=agreement, external=external)
    out = Path(args.out) if args.out else run_dir / "results.json"
    write_results(document, out)
    problems = verify_results(out)
    for p in problems:
        print(p, file=sys.stderr)
    print(f"wrote {out}  {document.digest}")
    return 1 if problems else 0


def cmd_merge(args: argparse.Namespace) -> int:
    from trustbench.runner.combine import CombineError, describe, merge_runs

    try:
        record = merge_runs([Path(r) for r in args.run], Path(args.out))
    except CombineError as err:
        raise SystemExit(f"cannot merge: {err}") from err
    print(f"{args.out}: {describe(record)}")
    return 0


def cmd_compose(args: argparse.Namespace) -> int:
    from trustbench.runner.combine import CombineError, compose_runs, describe
    from trustbench.runner.items import ItemRoot, item_roots, load_roots
    from trustbench.runner.plugins import load_plugins
    from trustbench.runner.run import RunRecord

    newest = RunRecord.load(Path(args.run[0]))
    if newest.options.get("item_sources"):
        load_plugins()
    if args.items or args.holdout:
        roots = item_roots(args.items, args.holdout)
    else:
        roots = [ItemRoot(r["path"], r["holdout"]) for r in newest.options.get("item_roots", [])]
    items = load_roots(roots)
    items += _source_items(newest.options.get("item_sources", []), {i.id for i in items})
    try:
        record = compose_runs([Path(r) for r in args.run], Path(args.out), items)
    except CombineError as err:
        raise SystemExit(f"cannot compose: {err}") from err
    print(f"{args.out}: {describe(record)}")
    return 0


def cmd_summary(args: argparse.Namespace) -> int:
    from trustbench.report.summary import markdown_summary

    run_dir = Path(args.run)
    results = json.loads((Path(args.results) if args.results else run_dir / "results.json").read_text("utf-8"))
    record_path = run_dir / "run.json"
    record = json.loads(record_path.read_text("utf-8")) if record_path.exists() else None
    print(markdown_summary(results, record, title=args.title))
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    from trustbench.report.results import verify_results

    problems = verify_results(Path(args.file))
    for p in problems:
        print(p)
    print("ok" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


def cmd_lint(args: argparse.Namespace) -> int:
    from trustbench.checks.lint import errors, lint_items
    from trustbench.runner.plugins import load_plugins

    if not args.no_plugins:
        load_plugins(args.plugin)
    items = _load_items(args)
    issues = lint_items(items)
    for issue in issues:
        print(issue)
    print(f"{len(items)} items, {len(errors(issues))} errors, {len(issues) - len(errors(issues))} warnings")
    return 1 if errors(issues) else 0


def cmd_calibrate_export(args: argparse.Namespace) -> int:
    from trustbench.judges.calibration import export_for_labeling
    from trustbench.runner.items import item_roots, load_roots
    from trustbench.runner.run import read_attempts

    run_dir = Path(args.run)
    items = load_roots(item_roots(args.items, args.holdout))
    attempts = read_attempts(run_dir / "attempts.jsonl")
    sheet, key = export_for_labeling(attempts, items, per_pillar=args.per_pillar, seed=args.seed or 0)
    out = Path(args.out_dir) if args.out_dir else run_dir / "calibration"
    out.mkdir(parents=True, exist_ok=True)
    (out / "sheet.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sheet), encoding="utf-8")
    (out / "key.jsonl").write_text("".join(k.model_dump_json() + "\n" for k in key), encoding="utf-8")
    print(f"{len(sheet)} rows: give {out / 'sheet.jsonl'} to labelers; keep {out / 'key.jsonl'} from them")
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    from trustbench.analysis.command import run as run_analyze

    return run_analyze(args)


def cmd_schema(args: argparse.Namespace) -> int:
    from trustbench.report.results import write_json_schema

    print(write_json_schema(Path(args.out) if args.out else None))
    return 0


# --- parser ----------------------------------------------------------------------------------------------------


def _item_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--items", action="append", help="an item root (repeatable)")
    p.add_argument("--holdout", action="append", help="a private holdout root (repeatable)")
    p.add_argument("--pillar", action="append", help="only these pillars (repeatable)")
    p.add_argument("--split", choices=["public", "private"], help="only this split")
    p.add_argument("--limit", type=int, help="only the first N items")
    p.add_argument("--source", action="append", help="also run items from this registered item source (repeatable)")
    p.add_argument(
        "--all-sources", action="store_true", help="also run items from every item source not held out of default runs"
    )
    p.add_argument("--plugin", action="append", help="also import this module before running (repeatable)")
    p.add_argument("--no-plugins", action="store_true", help="do not import trustbench.tasks.* packages")


def _plan_args(p: argparse.ArgumentParser) -> None:
    _item_args(p)
    p.add_argument("--model", action="append", help="an OpenRouter model id (repeatable)")
    p.add_argument("--models", help="a TOML or JSON file listing models (ModelSpec fields)")
    p.add_argument("--judge", action="append", help="a judge model id, in seating order (repeatable)")
    p.add_argument(
        "--role",
        action="append",
        metavar="NAME=MODEL",
        help="a model for a named Inspect model role a task needs, e.g. user=openai/gpt-6-luna (repeatable)",
    )
    p.add_argument("--no-judges", action="store_true", help="no judge panel (judge checks become reviews)")
    p.add_argument("--k", type=int, help="repeats per item (default 3, or the profile's)")
    p.add_argument("--catalog", help="an OpenRouter /api/v1/models snapshot to price from (default: fetch it)")
    p.add_argument("--max-cost-usd", "--cap", dest="max_cost_usd", type=float, help="hard spending cap for the run")
    p.add_argument(
        "--profile",
        choices=["board", "full", "pilot"],
        help="a run profile: its models (when none are named), repeats, output caps, sources and script sample",
    )
    p.add_argument("--refresh", type=int, default=0, help="board profile: which refresh of the rotations")
    p.add_argument(
        "--scripts", type=int, help="with --profile: run this many scripts, in balanced order (default: the profile's)"
    )
    p.add_argument(
        "--sample",
        type=float,
        help="with --profile: run this share of the single-turn items, stratified by family (twins kept together)",
    )
    p.add_argument(
        "--item-rotation",
        type=int,
        metavar="N",
        help="with --profile: each refresh runs a stratified 1/N of the single-turn items (`compose` joins them)",
    )
    p.add_argument(
        "--benchmark",
        action="append",
        metavar="NAME",
        help="run this registered external benchmark, even one held out of default runs (repeatable)",
    )
    p.add_argument(
        "--external", action="store_true", help="also run registered public benchmarks not held out of default runs"
    )


def _score_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--run", required=True, help="the run directory")
    p.add_argument("--items", action="append", help="item roots (repeatable; default: the roots the run recorded)")
    p.add_argument("--holdout", action="append", help="private holdout roots (repeatable)")
    p.add_argument("--reviews", help="human review decisions (JSONL; default <run>/reviews.jsonl)")
    p.add_argument("--resamples", type=int, help="bootstrap resamples (default 10000)")
    p.add_argument("--seed", type=int, help="bootstrap seed")
    p.add_argument("--critical-cap", type=float, help="headline cap when a critical failure exists (default 0.5)")
    p.add_argument("--band-method", choices=["leader", "components"], help="rank band rule (default leader)")


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="trustbench", description="TrustBench: can this AI be trusted on real work?")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("dry-run", help="plan a run: items, calls, tokens and cost per model; calls nothing")
    _plan_args(p)
    p.add_argument("--json", action="store_true", help="print the plan as JSON")
    p.set_defaults(fn=cmd_dry_run)

    p = sub.add_parser("run", help="run items on models through OpenRouter")
    _plan_args(p)
    p.add_argument("--out", help=f"run directory (default {DEFAULT_RUNS_DIR}/<run id>)")
    p.add_argument("--max-connections", type=int, default=10)
    p.add_argument("--max-tool-rounds", type=int, default=8)
    p.add_argument(
        "--structured-output",
        action="store_true",
        help="send an item's JSON Schema check as the response format where the route supports it (off by default)",
    )
    p.add_argument("--display", default="none", help="Inspect display (none, plain, rich, full)")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("score", help="score a run (writes <run>/scores.json)")
    _score_args(p)
    p.set_defaults(fn=cmd_score)

    p = sub.add_parser("report", help="write the results file (<run>/results.json) with its digest")
    _score_args(p)
    p.add_argument("--labels", help="blinded human labels (JSONL) for judge agreement")
    p.add_argument("--key", help="the key from `calibrate-export`")
    p.add_argument("--out", help="where to write (default <run>/results.json)")
    p.set_defaults(fn=cmd_report)

    p = sub.add_parser("merge", help="one run directory from runs of the same items on different models")
    p.add_argument("--run", action="append", required=True, help="a run directory (repeatable)")
    p.add_argument("--out", required=True, help="the merged run directory")
    p.set_defaults(fn=cmd_merge)

    p = sub.add_parser(
        "compose", help="the latest measurement of each item from a board's refreshes (newest first), with its age"
    )
    p.add_argument("--run", action="append", required=True, help="a refresh's run directory, newest first (repeatable)")
    p.add_argument("--items", action="append", help="item roots (default: the roots the newest run recorded)")
    p.add_argument("--holdout", action="append", help="private holdout roots (repeatable)")
    p.add_argument("--out", required=True, help="the composed run directory")
    p.set_defaults(fn=cmd_compose)

    p = sub.add_parser("summary", help="a Markdown summary of a results file (no item text, ids or canaries)")
    p.add_argument("--run", required=True, help="the run directory (its run.json gives the spend)")
    p.add_argument("--results", help="the results file (default <run>/results.json)")
    p.add_argument("--title", help="the summary's heading")
    p.set_defaults(fn=cmd_summary)

    p = sub.add_parser("verify", help="check a results file against the schema and its digest")
    p.add_argument("file")
    p.set_defaults(fn=cmd_verify)

    p = sub.add_parser("lint", help="check items for mistakes the schema cannot catch")
    _item_args(p)
    p.set_defaults(fn=cmd_lint)

    p = sub.add_parser("calibrate-export", help="a blinded labeling sheet of judged answers, and its key")
    p.add_argument("--run", required=True)
    p.add_argument("--items", action="append")
    p.add_argument("--holdout", action="append")
    p.add_argument("--per-pillar", type=int, default=50)
    p.add_argument("--seed", type=int)
    p.add_argument("--out-dir")
    p.set_defaults(fn=cmd_calibrate_export)

    from trustbench.analysis.command import add_arguments as analyze_arguments

    p = sub.add_parser("analyze", help="item analysis, spread, hardening plan and fairness audit of one or more runs")
    analyze_arguments(p)
    p.set_defaults(fn=cmd_analyze)

    p = sub.add_parser("schema", help="regenerate the results JSON Schema")
    p.add_argument("--out")
    p.set_defaults(fn=cmd_schema)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    return int(args.fn(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
