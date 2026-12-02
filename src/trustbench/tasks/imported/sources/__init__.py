"""One loader per benchmark: ``load(files) -> rows``, ``items(rows) -> Items``; Inspect-run ones add ``task`` and ``verdict``."""

from __future__ import annotations

from importlib import import_module
from types import ModuleType

from ..registry import BENCHMARKS


def module(benchmark: str) -> ModuleType:
    if benchmark not in BENCHMARKS:
        raise KeyError(f"unknown imported benchmark {benchmark!r}")
    return import_module(f"{__name__}.{benchmark}")
