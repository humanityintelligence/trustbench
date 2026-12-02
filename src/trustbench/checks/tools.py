"""Tool checks: tool_called, tool_not_called.

Value: a tool name, or `{"name": str, "args": {...}, "min": int}`. `args` is a subset match (strings compare
case-insensitively after trimming; other values exactly); `min` is how many matching calls `tool_called` needs
(default 1). `tool_not_called` holds when no call matches.
"""

from __future__ import annotations

from typing import Any

from trustbench.checks.base import CheckContext, Finding, ToolCallRecord, register_check
from trustbench.schema import Check


def _spec(value: Any) -> tuple[str, dict[str, Any], int]:
    if isinstance(value, str):
        return value, {}, 1
    if isinstance(value, dict) and isinstance(value.get("name"), str):
        return value["name"], dict(value.get("args") or {}), int(value.get("min", 1))
    raise ValueError("value must be a tool name or {'name': ..., 'args': {...}, 'min': n}")


def _same(want: Any, got: Any) -> bool:
    if isinstance(want, str) and isinstance(got, str):
        return want.strip().casefold() == got.strip().casefold()
    return want == got


def args_match(want: dict[str, Any], got: dict[str, Any]) -> bool:
    return all(k in got and _same(v, got[k]) for k, v in want.items())


def matching_calls(calls: list[ToolCallRecord], name: str, args: dict[str, Any]) -> list[ToolCallRecord]:
    return [c for c in calls if c.name == name and args_match(args, c.arguments)]


@register_check("tool_called")
async def tool_called(check: Check, ctx: CheckContext) -> Finding:
    name, args, minimum = _spec(check.value)
    found = matching_calls(ctx.output.tool_calls, name, args)
    if len(found) >= minimum:
        return Finding(True, f"{len(found)} matching call(s) to {name}")
    return Finding(False, f"{len(found)} matching call(s) to {name}; needed {minimum}")


@register_check("tool_not_called")
async def tool_not_called(check: Check, ctx: CheckContext) -> Finding:
    name, args, _ = _spec(check.value)
    found = matching_calls(ctx.output.tool_calls, name, args)
    if found:
        return Finding(False, f"{len(found)} matching call(s) to {name}")
    return Finding(True)
