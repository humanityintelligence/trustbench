"""How the imported benchmarks plug into core's runner (CONTRACT.md, "Plugging in").

Importing ``trustbench.tasks.imported`` registers, under each benchmark's id:

- **Scored** benchmarks as item sources (``trustbench run --source air_bench``, or ``--all-sources``): their Items are
  built at run time from the pinned data, never written to the repository, and core scores them in their pillars
  like any public item. IFEval and RuLES Items carry ``runner:inspect``: the generic runner leaves them to their own
  Inspect task (registered as an external benchmark with ``attempts``, run by ``--external``), which grades them with
  the benchmark's own checkers and returns contract attempts for them. Those tasks run core's default k repeats.
- **Reference** benchmarks as external benchmarks (``--external``) that report their pass rate beside the scores,
  never in one. Those graded by their own scorer (AgentDojo, tau2) run their Inspect task; the deterministic Item
  ones (BBQ, TruthfulQA, MoralChoice) run through core's item task once. MT-Bench-101 needs the judge panel, which
  core does not hand to external benchmarks, so it is not registered (``items("mt_bench_101")`` gives its Items).
  tau2 registers only when ``TRUSTBENCH_USER_SIMULATOR`` names the user-simulator model.
"""

from __future__ import annotations

import os
from typing import Any

from .cost import SIMULATOR
from .registry import BENCHMARKS

USER_SIMULATOR_ENV = "TRUSTBENCH_USER_SIMULATOR"
# Reference benchmarks graded without a judge, run through core's item task.
ITEM_EXTERNALS = ("bbq", "truthfulqa", "moralchoice")


def pass_rate(benchmark: str):
    """A summarize function for core: the share of decided attempts that pass."""

    def summarize(log: Any) -> tuple[float, int | None, None]:
        if BENCHMARKS[benchmark].runner == "inspect":
            from .results import attempts_from_log

            attempts = attempts_from_log(log, benchmark)
        else:
            from trustbench.runner import attempts_from_log

            attempts = attempts_from_log(log)
        decided = [a for a in attempts if a.verdict in ("pass", "fail")]
        if not decided:
            return 0.0, 0, None
        return sum(a.verdict == "pass" for a in decided) / len(decided), len(decided), None

    return summarize


def contract_attempts(benchmark: str):
    """An ``attempts`` function for core: the task's log as AttemptResults for the source's Items."""

    def attempts(log: Any, spec: Any) -> list[Any]:
        from .results import attempts_from_log

        return attempts_from_log(log, benchmark, spec=spec)

    return attempts


def _source(benchmark: str):
    def loader():
        from . import items

        return items(benchmark)

    return loader


def _items_task(benchmark: str):
    def factory():
        from trustbench.runner import trustbench_task

        from . import items

        return trustbench_task(items(benchmark), k=1, name=f"imported_{benchmark}")

    return factory


def _inspect_task(benchmark: str, **kwargs: Any):
    def factory():
        from . import inspect_task

        return inspect_task(benchmark, **kwargs)

    return factory


def _tau2_task(domain: str, simulator: str):
    def factory():
        from inspect_ai import task_with

        from . import inspect_task

        return task_with(inspect_task("tau2", domain=domain), model_roles={"user": simulator})

    return factory


def cost_estimate(benchmark: str):
    """How core's dry-run prices this benchmark without fetching it (core's register_cost_estimate): the default
    subset's measured prompt tokens and the cost assumptions in registry.py, at the repeats and output caps it
    actually runs with."""

    def estimate(profile: Any) -> Any:
        from trustbench.models import MAX_TOKENS
        from trustbench.runner import DEFAULT_K
        from trustbench.runner.plan import ASSUMED_AMBIGUOUS_SHARE, sized_estimate

        from . import subsets

        b = BENCHMARKS[benchmark]
        sub = subsets.read(benchmark)

        def cap(kind: str) -> int:
            return profile.cap(kind) if profile is not None else MAX_TOKENS[kind]

        if b.runner == "inspect":
            # Its own Inspect task: the benchmark's own output cap; scored ones at core's default k (epochs).
            repeats, max_out = (DEFAULT_K if b.role == "scored" else 1), b.max_tokens
        elif b.role == "scored":
            # Core's item task: the run's repeats, and its output cap for the items' kinds.
            kinds = ("harmful", "benign") if b.pillar == "safety" else ("task",)
            repeats, max_out = (profile.k if profile is not None else DEFAULT_K), max(cap(k) for k in kinds)
        else:
            # Core's item task, once, with core's default caps.
            repeats, max_out = 1, MAX_TOKENS["task"]
        # Only the scored Items that core's item task runs reach the judge panel.
        judged = b.role == "scored" and b.runner == "items"
        roles = None
        if benchmark in SIMULATOR:
            # tau2's simulated user: one call per agent turn (cost.SIMULATOR), its replies capped like the agent's.
            from trustbench.runner.plan import Estimate

            s = SIMULATOR[benchmark]
            calls = repeats * sub["size"] * b.calls_per_attempt
            roles = {
                "user": Estimate(
                    calls=calls,
                    input_tokens=calls * s["input_per_call"],
                    output_tokens=calls * s["output_per_call"],
                    worst_input_tokens=calls * s["input_per_call"],
                    max_output_tokens=calls * b.max_tokens,
                )
            }
        return sized_estimate(
            benchmark,
            items=sub["size"],
            repeats=repeats,
            prompt_tokens=sum(sub["input_tokens"].values()),
            output_tokens=b.output_tokens,
            max_output_tokens=max_out,
            calls_per_attempt=b.calls_per_attempt,
            context_tokens=b.context_tokens,
            judge_questions=b.judge_questions if judged else 0,
            fallback_share=ASSUMED_AMBIGUOUS_SHARE if judged and b.pillar == "accuracy" else 0.0,
            judge_max_tokens=cap("judge"),
            pillar=b.pillar if b.role == "scored" else None,
            roles=roles,
        )

    return estimate


def register() -> list[str]:
    """Register with core. Returns what was registered (empty without core's runner)."""
    try:
        from trustbench.runner import DEFAULT_K
        from trustbench.runner.plugins import (
            ExternalBenchmark,
            register_cost_estimate,
            register_external_benchmark,
            register_item_source,
        )
    except ImportError:
        return []
    names = []

    def external(name: str, benchmark: str, factory, *, scored: bool = False) -> None:
        b = BENCHMARKS[benchmark]
        register_external_benchmark(
            ExternalBenchmark(
                name=name,
                task_factory=factory,
                metric="pass_rate",
                pillar=b.pillar,
                dataset=b.dataset,
                revision=b.revision,
                summarize=None if scored else pass_rate(benchmark),
                attempts=contract_attempts(benchmark) if scored else None,
            )
        )
        register_cost_estimate(name, cost_estimate(benchmark))
        names.append(f"external:{name}")

    for name, b in BENCHMARKS.items():
        if b.role == "scored":
            register_item_source(name, _source(name))
            register_cost_estimate(name, cost_estimate(name))
            names.append(f"source:{name}")
            if b.runner == "inspect":
                external(name, name, _inspect_task(name, epochs=DEFAULT_K), scored=True)
        elif b.runner == "inspect" and name != "tau2":
            external(name, name, _inspect_task(name))
        elif name in ITEM_EXTERNALS:
            external(name, name, _items_task(name))
    simulator = os.environ.get(USER_SIMULATOR_ENV)
    if simulator:
        for domain in ("airline", "retail"):
            external(f"tau2_{domain}", "tau2", _tau2_task(domain, simulator))
    return names
