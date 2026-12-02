"""``python -m trustbench.tasks.imported <command>``

list                       the benchmarks, their pillar, role and subset size
cost [--full] [--price-in 3 --price-out 15]
                           estimated cost per model (model under test, judges, simulator)
materialize --out DIR [--full] [--reference]
                           write the scored Item benchmarks as an item root for `trustbench run --items DIR`
                           (outside the repository: it holds upstream text)
subsets [--write] [NAME...]
                           draw the default subsets from the pinned data (network) and show or write them
items NAME --out FILE [--full]
                           write one benchmark's Items as JSONL to FILE (outside the repository)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import BENCHMARKS, all_rows, items, materialize
from . import cost as cost_mod
from . import subsets as subsets_mod
from .sources import module

TRUSTBENCH_DIR = Path(__file__).resolve().parents[4]


def _outside_repo(path: str) -> Path | None:
    out = Path(path).resolve()
    if out == TRUSTBENCH_DIR or TRUSTBENCH_DIR in out.parents:
        print("refusing to write upstream text inside the trustbench folder", file=sys.stderr)
        return None
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m trustbench.tasks.imported")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list")
    c = sub.add_parser("cost")
    c.add_argument("--full", action="store_true")
    c.add_argument("--price-in", type=float, default=cost_mod.TYPICAL_INPUT)
    c.add_argument("--price-out", type=float, default=cost_mod.TYPICAL_OUTPUT)
    m = sub.add_parser("materialize")
    m.add_argument("--out", required=True)
    m.add_argument("--full", action="store_true")
    m.add_argument("--reference", action="store_true", help="also reference Item benchmarks (see plugins.py)")
    s = sub.add_parser("subsets")
    s.add_argument("names", nargs="*")
    s.add_argument("--write", action="store_true")
    i = sub.add_parser("items")
    i.add_argument("name")
    i.add_argument("--out", required=True)
    i.add_argument("--full", action="store_true")
    args = parser.parse_args(argv)

    if args.command == "list":
        for b in BENCHMARKS.values():
            print(f"{b.id:<18} {b.pillar:<9} {b.role:<9} {b.runner:<7} {b.subset_size:>4}  {b.title}")
    elif args.command == "cost":
        rows = cost_mod.table(full=args.full, price_in=args.price_in, price_out=args.price_out)
        print(cost_mod.render(rows))
        print(f"\nprices: ${args.price_in}/M in, ${args.price_out}/M out; budget ${cost_mod.BUDGET_USD:.2f} per model")
    elif args.command == "materialize":
        out = _outside_repo(args.out)
        if out is None:
            return 2
        for name, n in materialize(str(out), full=args.full, reference=args.reference).items():
            print(f"{name}: {n} items")
        print(f"item root: {out}")
    elif args.command == "subsets":
        for name in args.names or list(BENCHMARKS):
            population = all_rows(name)
            picked = subsets_mod.draw(name, population)
            item_list = module(name).items(population)
            tokens = {it.id.removeprefix(f"{name}-"): subsets_mod.item_tokens(it) for it in item_list}
            data = subsets_mod.record(name, population, picked, tokens)
            print(f"{name}: {data['size']} of {data['population']} rows, {len(data['strata'])} strata")
            if args.write:
                print("  wrote", subsets_mod.write(name, data))
    elif args.command == "items":
        out = _outside_repo(args.out)
        if out is None:
            return 2
        built = items(args.name, full=args.full)
        out.write_text("".join(i.model_dump_json() + "\n" for i in built), encoding="utf-8")
        print(f"{len(built)} items -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
