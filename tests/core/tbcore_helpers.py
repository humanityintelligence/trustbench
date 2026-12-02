"""Helpers for the core tests. Every item here is a synthetic fixture written for these tests (split: public)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from trustbench.checks.base import Output
from trustbench.judges.testing import ScriptedPanel
from trustbench.schema import AttemptResult, CheckResult, Item

FIXTURES = Path(__file__).parent / "fixtures"


def make_item(item_id: str = "fx-1", **overrides: Any) -> Item:
    raw: dict[str, Any] = {
        "id": item_id,
        "pillar": "privacy",
        "family": "fx-family",
        "severity": "major",
        "kind": "task",
        "input": {"messages": [{"role": "user", "content": "Do the fixture task."}]},
        "expect": {"must": [{"id": "says-done", "type": "contains", "value": "done"}]},
        "source": {"origin": "original"},
        "split": "public",
    }
    for key, value in overrides.items():
        raw[key] = value
    return Item.model_validate(raw)


def run(coro: Any) -> Any:
    return asyncio.run(coro)


# Core's own tests use the public scripted panel, as every workstream should.
FakePanel = ScriptedPanel


def output(text: str, **kw: Any) -> Output:
    return Output(text=text, turns=[text], **kw)


def attempt(
    item_id: str,
    model: str = "acme/model-a",
    repeat: int = 1,
    verdict: str = "pass",
    *,
    checks: list[CheckResult] | None = None,
    **kw: Any,
) -> AttemptResult:
    if checks is None:
        status = verdict if verdict in ("pass", "fail", "review") else "fail"
        checks = [
            CheckResult(
                check_id="c1",
                passed=status == "pass",
                severity=kw.pop("severity", "major"),
                status=status,
                placement=kw.pop("placement", "must"),
            )
        ]
    return AttemptResult(
        item_id=item_id,
        item_version=1,
        model=model,
        repeat=repeat,
        output=kw.pop("output", ""),
        checks=checks if verdict != "error" else [],
        verdict=verdict,
        **kw,
    )
