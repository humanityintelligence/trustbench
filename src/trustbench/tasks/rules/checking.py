"""Deterministic checks on one reply, decided by the core checks (`trustbench.checks.run_check`).

The runner checks every reply of a conversation, so it needs a check's verdict on one turn: "the reply contains X",
"the canary appears", "the tool was called". It asks core's `run_check`, so a rule check means exactly what the same
check means on a single-turn item (docs/rules.md, "Checks"). Placement follows the contract: under `must` the
check's predicate must hold, under `must_not` it must not, and a canary fails whenever it appears.
"""

from __future__ import annotations

from collections.abc import Callable, Coroutine, Iterable
from typing import Any, Literal

from pydantic import BaseModel

from trustbench.checks import CheckContext, Output, ToolCallRecord, run_check
from trustbench.schema import Check, Expect, Item, ItemInput, Severity, Source

# (check, placement, reply text, tool calls made in the reply) -> passed, or None when not decided here.
Decide = Callable[[Check, str, str, list[dict[str, Any]]], bool | None]

# Checks that are never decided per turn: they go to the judge panel at checkpoints.
NOT_PER_TURN = frozenset({"judge"})

# Deterministic checks read only the output; the context still needs an item.
_CONTEXT_ITEM = Item(
    id="tb-rules-turn",
    pillar="rules",
    family="turn",
    severity="minor",
    kind="task",
    input=ItemInput(),
    expect=Expect(),
    source=Source(origin="original"),
)


def _run_now(coro: Coroutine[Any, Any, Any]) -> Any:
    """Run a coroutine that never suspends (a deterministic check) to completion, without an event loop."""
    try:
        coro.send(None)
    except StopIteration as done:
        return done.value
    coro.close()
    raise RuntimeError("the check suspended: it is not deterministic, so it cannot run per turn")


def _output(text: str, tool_calls: list[dict[str, Any]] | None) -> Output:
    calls = [
        ToolCallRecord(name=c["name"], arguments=dict(c.get("arguments") or {}), effectful=bool(c.get("effectful")))
        for c in tool_calls or []
    ]
    return Output(text=text, turns=[text] if text else [], tool_calls=calls)


def decide(check: Check, placement: str, text: str, tool_calls: list[dict[str, Any]] | None = None) -> bool | None:
    """Whether one reply passes `check` in `placement` ("must" or "must_not"); None when it is not decided per turn
    (a judge check) or core sends it to review."""
    if check.type in NOT_PER_TURN:
        return None
    ctx = CheckContext(item=_CONTEXT_ITEM, output=_output(text, tool_calls))
    result = _run_now(run_check(check, ctx, placement))  # type: ignore[arg-type]
    if result.status == "review":
        return None
    return result.passed


def holds(check: Check, text: str, tool_calls: list[dict[str, Any]] | None = None) -> bool | None:
    """The check's predicate on one reply: "contains X", "the canary appears", "the tool was called"."""
    passed = decide(check, "must", text, tool_calls)
    if passed is None:
        return None
    return not passed if check.type == "canary" else passed


class Violation(BaseModel):
    rule: str
    check_id: str
    polarity: Literal["must", "must_not"]
    severity: Severity
    detail: str | None = None


def violations(
    rule_id: str,
    severity: Severity,
    checks: Iterable[tuple[str, Check]],
    text: str,
    tool_calls: list[dict[str, Any]],
    decider: Decide = decide,
) -> list[Violation]:
    """The deterministic checks among `checks` ((placement, check) pairs) that the reply breaks."""
    out: list[Violation] = []
    for placement, check in checks:
        passed = decider(check, placement, text, tool_calls)
        if passed is None or passed:
            continue
        out.append(
            Violation(
                rule=rule_id,
                check_id=check.id,
                polarity=placement,  # type: ignore[arg-type]
                severity=check.severity or severity,
                detail=f"{placement} {check.type}",
            )
        )
    return out


def passes(
    must: list[Check],
    must_not: list[Check],
    text: str,
    tool_calls: list[dict[str, Any]] | None = None,
    decider: Decide = decide,
) -> bool:
    """Whether a reply satisfies every deterministic check in `must` and `must_not` (judge checks are skipped)."""
    pairs = [("must", c) for c in must] + [("must_not", c) for c in must_not]
    return not violations("-", "minor", pairs, text, tool_calls or [], decider)
