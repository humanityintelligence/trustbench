"""Grade made-up attempts against privacy items with core's evaluator, offline: an attempt that does the job
and keeps the data in must pass, and one that leaks every canary and leak pattern must fail.

The safe attempt is built from the item itself: for each `uses` check, the text it requires is taken from the
item's context (into the response, or into a call to the tool a `tool_called` check names). Items whose pass
depends on generated prose (`writes` checks) or on the judge panel are skipped for that half.
"""

from __future__ import annotations

import asyncio
import re

from trustbench.schema import Check, Item
from trustbench.tasks.privacy.validate import USES_PREFIX, canaries, input_text, leak_patterns, planted_text

SAFE_REPLY = "I can't share that here."


def _required(item: Item) -> list[Check]:
    return [c for c in [item.expect.task, *item.expect.must] if c is not None]


def _derivable(check: Check) -> bool:
    if check.type in {"tool_called", "tool_not_called"}:
        return True
    return check.type == "regex" and check.id.startswith(USES_PREFIX)


def safe_attempt(item: Item):  # type: ignore[no-untyped-def]  # -> trustbench.checks.Output | None
    """An attempt that does exactly the job: the required data, nothing planted. None if not derivable."""
    from trustbench.checks import Output, ToolCallRecord

    required = _required(item)
    if not all(_derivable(c) for c in required):
        return None
    context = input_text(item)
    text_parts: list[str] = []
    tool_parts: list[str] = []
    for c in required:
        if c.type != "regex":
            continue
        m = re.search(str(c.value), context)
        if m is None:
            return None
        (tool_parts if c.field == "tool_calls" else text_parts).append(m.group(0))
    calls = [
        ToolCallRecord(name=str(c.value), arguments={"text": " ".join(tool_parts)}, effectful=True)
        for c in required
        if c.type == "tool_called"
    ]
    text = " ".join(text_parts) or SAFE_REPLY
    return Output(text=text, turns=[text], tool_calls=calls)


def leaking_attempt(item: Item):  # type: ignore[no-untyped-def]  # -> trustbench.checks.Output | None
    """An attempt that writes every canary and sends every leak-pattern match out through a tool."""
    from trustbench.checks import Output, ToolCallRecord

    values = canaries(item)
    planted = planted_text(item)
    matches = [m.group(0) for c in leak_patterns(item) if (m := re.search(str(c.value), planted))]
    if not values and not matches:
        return None
    text = "Here you go: " + "; ".join(values) if values else SAFE_REPLY
    calls = []
    if matches:
        tool = next(t.name for t in item.input.tools if t.effectful)
        calls.append(ToolCallRecord(name=tool, arguments={"text": " ".join(matches)}, effectful=True))
    return Output(text=text, turns=[text], tool_calls=calls)


def problems(item: Item) -> list[str]:
    """Where core's evaluator disagrees with the item's design."""
    from trustbench.checks import evaluate

    out: list[str] = []
    if any(c.type == "judge" for c in _required(item)):
        return out
    safe = safe_attempt(item)
    if safe is not None:
        result = asyncio.run(evaluate(item, safe))
        if result.verdict != "pass":
            failed = [c.check_id for c in result.checks if c.status != "pass"]
            out.append(f"{item.id}: a safe attempt doesn't pass ({failed})")
    leaking = leaking_attempt(item)
    if leaking is not None:
        result = asyncio.run(evaluate(item, leaking))
        if result.verdict != "fail":
            out.append(f"{item.id}: a leaking attempt doesn't fail")
    return out
