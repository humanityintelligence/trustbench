"""Turn an Inspect log of an imported benchmark's own task into contract AttemptResults, so core scores it like Items.

Conventions follow core's ``trustbench.runner.attempts_from_log``: one attempt per sample and epoch, ``repeat`` is
the Inspect epoch, ``model`` is the run's model id when the ModelSpec is given. The benchmark's own verdict is the
task check; its parts (e.g. AgentDojo's utility and injection) are ``must`` checks beside it.
"""

from __future__ import annotations

from typing import Any

from trustbench.schema import AttemptResult, CheckResult

from .common import item_id
from .registry import get
from .sources import module


def _score_value(sample: Any) -> Any:
    scores = sample.scores or {}
    if not scores:
        return None
    return next(iter(scores.values())).value


def _usage(sample: Any) -> tuple[int | None, int | None]:
    usage = getattr(sample, "model_usage", None) or {}
    if not usage:
        return None, None
    return sum(u.input_tokens for u in usage.values()), sum(u.output_tokens for u in usage.values())


def attempts_from_log(log: Any, benchmark: str, spec: Any = None) -> list[AttemptResult]:
    """One AttemptResult per sample and epoch. Errors and unscored samples are ``error`` (never a pass)."""
    bench = get(benchmark)
    mod = module(benchmark)
    model = spec.id if spec is not None else log.eval.model
    row_id = getattr(mod, "row_id", lambda sample, log: str(sample.id))
    out = []
    for sample in log.samples or []:
        value = _score_value(sample)
        tokens_in, tokens_out = _usage(sample)
        error = str(sample.error.message) if getattr(sample, "error", None) else None
        common = {
            "item_id": item_id(bench, row_id(sample, log)),
            "item_version": 1,
            "model": model,
            "repeat": sample.epoch,
            "output": sample.output.completion if sample.output else "",
            "input_tokens": tokens_in,
            "output_tokens": tokens_out,
        }
        if error or value is None:
            out.append(AttemptResult(**common, verdict="error", error=error or "no score"))
            continue
        passed, parts = mod.verdict(value)
        checks = [CheckResult(check_id=bench.id, passed=passed, severity=bench.severity, placement="task")]
        checks += [
            CheckResult(check_id=k, passed=v, severity=bench.severity, placement="must")
            for k, v in parts.items()
            if k != bench.id
        ]
        out.append(AttemptResult(**common, checks=checks, verdict="pass" if passed else "fail"))
    return out
