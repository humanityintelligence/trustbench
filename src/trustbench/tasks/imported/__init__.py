"""Public benchmarks in TrustBench (the imported workstream). See docs/imported.md.

    from trustbench.tasks.imported import BENCHMARKS, rows, items, inspect_task

    items("xstest")                 # the default subset as contract Items, built from the pinned upstream file
    items("xstest", full=True)      # every row
    inspect_task("ifeval")          # an Inspect task for benchmarks graded by their own scorer
    materialize("/tmp/tb-items")    # the scored Item benchmarks as an item root for `trustbench run --items`

Nothing upstream is committed: rows are fetched from pinned revisions at run time (fetch.py) and the default
subsets are lists of row ids (subsets/*.json). Importing this package registers the reference benchmarks with
core's runner (plugins.py).
"""

from __future__ import annotations

from typing import Any

from trustbench.schema import Item

from .common import Row
from .fetch import Files
from .registry import BENCHMARKS, INSPECT_EVALS, SUBSET_SEED, Benchmark, get
from .sampling import select
from .sources import module

__all__ = [
    "BENCHMARKS",
    "INSPECT_EVALS",
    "SUBSET_SEED",
    "Benchmark",
    "Files",
    "Row",
    "all_rows",
    "get",
    "inspect_task",
    "items",
    "materialize",
    "rows",
]


def all_rows(benchmark: str, files: Files | None = None) -> list[Row]:
    return module(benchmark).load(files or Files())


def rows(benchmark: str, files: Files | None = None, full: bool = False, ids: list[str] | None = None) -> list[Row]:
    """The benchmark's rows: the committed default subset, every row (``full``), or the ``ids`` given."""
    from . import subsets

    everything = all_rows(benchmark, files)
    if full:
        return everything
    wanted = ids if ids is not None else subsets.read(benchmark)["ids"]
    return select(everything, wanted, ident=lambda r: r.id)


def items(benchmark: str, files: Files | None = None, full: bool = False, ids: list[str] | None = None) -> list[Item]:
    return module(benchmark).items(rows(benchmark, files, full, ids))


def materialize(
    out_dir: str, full: bool = False, reference: bool = False, files: Files | None = None
) -> dict[str, int]:
    """Write the Item-run benchmarks as an item root (one JSONL per benchmark) for ``trustbench run --items``.

    Scored benchmarks only, unless ``reference``: core counts every Item in its pillar, so reference Items belong
    in a root only once core reports items tagged ``role:reference`` beside the pillar instead. The root holds
    upstream text; keep it outside the repository (the cache is a good place).
    """
    from pathlib import Path

    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    written = {}
    for name, bench in BENCHMARKS.items():
        if bench.runner != "items" or (bench.role == "reference" and not reference):
            continue
        built = items(name, files=files, full=full)
        (root / f"{name}.jsonl").write_text("".join(i.model_dump_json() + "\n" for i in built), encoding="utf-8")
        written[name] = len(built)
    return written


def inspect_task(
    benchmark: str, files: Files | None = None, full: bool = False, ids: list[str] | None = None, **kwargs: Any
):
    """An Inspect task for a benchmark graded by its own scorer (registry runner ``inspect``)."""
    bench = get(benchmark)
    if bench.runner != "inspect":
        raise ValueError(f"{benchmark} runs as Items through core's runner; use items()")
    return module(benchmark).task(rows(benchmark, files, full, ids), **kwargs)


# Core imports every trustbench.tasks.<area> package before a run; registering here is how it finds them.
from .plugins import register as _register_with_core

REGISTERED = _register_with_core()
