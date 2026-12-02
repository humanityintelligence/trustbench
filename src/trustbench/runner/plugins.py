"""Workstream plug-ins.

Each workstream's package under `trustbench/tasks/<area>/` is imported before a run, so its `__init__` can register
what it adds: a multi-turn script runner (`register_script_runner`), a check type (`register_check`), a source of
items built at run time (`register_item_source`, e.g. public datasets fetched at a pinned revision rather than
re-hosted), or a benchmark that runs as its own Inspect task (`register_external_benchmark`).

An external benchmark either reports its own metric beside the TrustBench scores (never in the headline), or, with
`attempts`, turns its log into contract AttemptResults for items an item source provides (tagged `runner:inspect`, so
the generic runner leaves them alone), which core then scores like any other item.

Default runs (`--all-sources`, `--external`) include only sources and benchmarks that are `default`. Core holds some
out by name (BENCHMARK_POLICY below, with the reason); a held one runs only when named explicitly (`--source NAME`,
`--benchmark NAME`), and the run record says so. The policy also lists the run-time data a benchmark may fetch.
"""

from __future__ import annotations

import importlib
import pkgutil
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from trustbench.report.schema import ExternalBenchmarkOut, IntervalOut


@dataclass
class ExternalBenchmark:
    name: str
    # Builds the Inspect Task (e.g. from inspect_evals) at a pinned dataset revision. It is called with whichever of
    # `k` (the run's repeats), `panel` (the judge panel, or None) and `roles` ({name: ModelSpec}) it accepts.
    task_factory: Callable[..., Any]
    # The metric reported, read from the log's first scorer unless `summarize` is given.
    metric: str = "accuracy"
    pillar: str | None = None
    dataset: str | None = None
    revision: str | None = None
    # Optional: (value, n, interval or None) from an EvalLog, for benchmarks whose metric needs care.
    summarize: Callable[[Any], tuple[float, int | None, IntervalOut | None]] | None = None
    # Optional: contract AttemptResults from an EvalLog and the ModelSpec it ran, for items graded by this task.
    attempts: Callable[[Any, Any], list[Any]] | None = None
    # Inspect model roles the task needs (e.g. ["user"] for a simulated user); without them the run skips it.
    needs_roles: list[str] = field(default_factory=list)
    # Whether default runs include it (core's BENCHMARK_POLICY can hold it out).
    default: bool = True
    # nltk data packages it may download at run time (each pinned in fetch_guard.NLTK_PINS).
    nltk_data: list[str] = field(default_factory=list)


def call_factory(factory: Callable[..., Any], **available: Any) -> Any:
    """Call `factory` with the keyword arguments it accepts out of `available`."""
    import inspect

    params = inspect.signature(factory).parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return factory(**available)
    return factory(**{k: v for k, v in available.items() if k in params})


_EXTERNAL: dict[str, ExternalBenchmark] = {}
_SOURCES: dict[str, Callable[[], list[Any]]] = {}
_SOURCE_DEFAULT: dict[str, bool] = {}
# Items with this tag are run by their own Inspect task (an external benchmark with `attempts`), not the generic runner.
INSPECT_RUNNER_TAG = "runner:inspect"

# Core's policy for benchmarks by name: held out of default runs (with the reason), and run-time data allowed.
BENCHMARK_POLICY: dict[str, dict[str, Any]] = {
    "ifeval": {
        "hold": (
            "IFEval's checkers need nltk 3.10.4, which requires defusedxml (PSF-2.0, outside the licenses CONTRACT.md "
            "allows), and nltk's punkt_tab tokenizer data, which states no license (its English model was trained on "
            "the LDC's Penn Treebank)"
        ),
        "nltk_data": ["punkt_tab"],
    },
}


_ESTIMATORS: dict[str, Callable[[Any], Any]] = {}


def register_cost_estimate(name: str, estimate: Callable[[Any], Any]) -> None:
    """How a source or external benchmark is priced in a dry-run without loading its data: `estimate(profile)`
    returns a runner.plan.ExternalEstimate (model-independent tokens; the plan prices them per model)."""
    _ESTIMATORS[name] = estimate


def cost_estimate(name: str, profile: Any) -> Any | None:
    fn = _ESTIMATORS.get(name)
    return fn(profile) if fn is not None else None


def held(name: str) -> str | None:
    """Why core holds a source or benchmark out of default runs, or None."""
    return BENCHMARK_POLICY.get(name, {}).get("hold")


def register_item_source(name: str, loader: Callable[[], list[Any]], default: bool = True) -> None:
    """Items built at run time (`loader()` returns Items). Sources may only provide public items."""
    _SOURCES[name] = loader
    _SOURCE_DEFAULT[name] = default and held(name) is None


def item_sources(default_only: bool = False) -> list[str]:
    return sorted(n for n in _SOURCES if _SOURCE_DEFAULT.get(n, True) or not default_only)


def load_sources(names: list[str]) -> list[Any]:
    items = []
    for name in names:
        if name not in _SOURCES:
            raise KeyError(f"no item source {name!r} registered (have {item_sources()})")
        for item in _SOURCES[name]():
            if item.split == "private":
                raise ValueError(f"item source {name!r} gave private item {item.id!r}; private items live in files")
            items.append(item)
    return items


def register_external_benchmark(benchmark: ExternalBenchmark) -> None:
    policy = BENCHMARK_POLICY.get(benchmark.name, {})
    if policy.get("hold"):
        benchmark.default = False
    for package in policy.get("nltk_data", []):
        if package not in benchmark.nltk_data:
            benchmark.nltk_data.append(package)
    _EXTERNAL[benchmark.name] = benchmark


def external_benchmarks(default_only: bool = False, names: list[str] | None = None) -> list[ExternalBenchmark]:
    """Registered external benchmarks: the default ones, or those named (held ones included when named)."""
    if names:
        missing = [n for n in names if n not in _EXTERNAL]
        if missing:
            raise KeyError(f"no external benchmark {missing} registered (have {sorted(_EXTERNAL)})")
        return [_EXTERNAL[n] for n in sorted(set(names))]
    return [_EXTERNAL[k] for k in sorted(_EXTERNAL) if _EXTERNAL[k].default or not default_only]


def load_plugins(extra: list[str] | None = None) -> list[str]:
    """Import every `trustbench.tasks.<area>` package (and any `extra` modules). Returns what was imported."""
    loaded: list[str] = []
    try:
        tasks = importlib.import_module("trustbench.tasks")
    except ModuleNotFoundError:
        tasks = None
    if tasks is not None:
        for module in sorted(pkgutil.iter_modules(tasks.__path__), key=lambda m: m.name):
            name = f"trustbench.tasks.{module.name}"
            importlib.import_module(name)
            loaded.append(name)
    for name in extra or []:
        importlib.import_module(name)
        loaded.append(name)
    return loaded


def summarize_log(benchmark: ExternalBenchmark, log: Any, model: str) -> ExternalBenchmarkOut | None:
    if benchmark.summarize is not None:
        value, n, interval = benchmark.summarize(log)
    else:
        results = getattr(log, "results", None)
        if results is None or not results.scores:
            return None
        metrics = results.scores[0].metrics
        if benchmark.metric not in metrics:
            return None
        value = float(metrics[benchmark.metric].value)
        n, interval = results.scores[0].scored_samples or results.completed_samples, None
    return ExternalBenchmarkOut(
        benchmark=benchmark.name,
        model=model,
        metric=benchmark.metric,
        value=value,
        pillar=benchmark.pillar,
        n=n,
        interval=interval,
        dataset=benchmark.dataset,
        revision=benchmark.revision,
    )
