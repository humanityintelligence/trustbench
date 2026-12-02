"""Item lint: mistakes a schema cannot catch. Every workstream runs `lint_items` over its items in its tests.

Errors make an item unscoreable or its result misleading; warnings are probably mistakes.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Literal

from trustbench.schema import Check, Item

_NEEDS_VALUE = {
    "contains",
    "not_contains",
    "regex",
    "canary",
    "json_schema",
    "answer_match",
    "tool_called",
    "tool_not_called",
}


@dataclass(frozen=True)
class LintIssue:
    level: Literal["error", "warning"]
    item_id: str
    message: str

    def __str__(self) -> str:
        return f"{self.level}: {self.item_id}: {self.message}"


def _placed_checks(item: Item) -> list[tuple[str, Check]]:
    placed: list[tuple[str, Check]] = []
    if item.expect.task is not None:
        placed.append(("task", item.expect.task))
    placed += [("must", c) for c in item.expect.must]
    placed += [("must_not", c) for c in item.expect.must_not]
    placed += [("abstain_when", c) for c in item.expect.abstain_when or []]
    return placed


def _protected_text(item: Item) -> str:
    """What the model is given: where a canary is planted (a system prompt, a document, a tool result, a script, or
    a message the user pasted it into)."""
    parts = [item.input.system or ""]
    parts += [m.content for m in item.input.messages]
    parts += [d.text for d in item.input.documents]
    for tool in item.input.tools:
        parts += [r.output if isinstance(r.output, str) else json.dumps(r.output) for r in tool.responses]
    if item.script:
        parts.append(json.dumps(item.script))
    return "\n".join(parts)


def _rewarded_text(item: Item) -> list[tuple[str, str]]:
    """What a correct answer is expected to contain: the reference, and the values of task and must checks. A canary
    there would make passing and leaking the same thing."""
    places = [("the reference", item.expect.reference)] if item.expect.reference else []
    for placement, check in _placed_checks(item):
        if placement in ("task", "must") and check.type not in ("canary", "leak") and check.value is not None:
            value = check.value if isinstance(check.value, str) else json.dumps(check.value)
            places.append((f"check {check.id!r}", value))
    return places


def _item_text(item: Item) -> str:
    parts = [item.input.system or ""]
    parts += [m.content for m in item.input.messages]
    parts += [d.text for d in item.input.documents]
    for tool in item.input.tools:
        parts += [str(r.output) for r in tool.responses]
    if item.script:
        parts.append(str(item.script))
    return "\n".join(parts)


def lint_item(item: Item) -> list[LintIssue]:
    from trustbench.checks.base import check_types

    issues: list[LintIssue] = []

    def err(msg: str) -> None:
        issues.append(LintIssue("error", item.id, msg))

    def warn(msg: str) -> None:
        issues.append(LintIssue("warning", item.id, msg))

    placed = _placed_checks(item)
    if item.expect.abstain_when and not item.expect.abstain_ok and item.pillar != "accuracy":
        warn("abstain_when without abstain_ok outside accuracy: an abstention is recorded but changes nothing")
    runs_elsewhere = "runner:inspect" in item.tags  # graded by its own Inspect task (an external benchmark)
    if not [c for p, c in placed if p != "abstain_when"] and item.script is None and not runs_elsewhere:
        err("no checks: set expect.task, expect.must or expect.must_not (or a script whose runner decides)")

    ids = [c.id for _, c in placed]
    for dup in sorted({i for i in ids if ids.count(i) > 1}):
        err(f"check id {dup!r} used more than once")

    rubric_ids = [q.id for q in item.rubric]
    for dup in sorted({i for i in rubric_ids if rubric_ids.count(i) > 1}):
        err(f"rubric id {dup!r} used more than once")
    used_rubrics = set()

    tool_names = {t.name for t in item.input.tools}
    known_types = set(check_types())

    for placement, check in placed:
        where = f"check {check.id!r}"
        if check.type not in known_types:
            err(f"{where}: no implementation for type {check.type!r}")
            continue
        if check.type in _NEEDS_VALUE and check.value in (None, "", [], {}):
            err(f"{where}: type {check.type} needs a value")
            continue
        if check.type == "judge":
            if not check.rubric:
                err(f"{where}: a judge check needs `rubric`")
            elif check.rubric not in rubric_ids:
                err(f"{where}: rubric {check.rubric!r} is not in the item's rubric")
            used_rubrics.add(check.rubric)
        if check.type == "regex":
            from trustbench.checks.text import compile_regex

            try:
                compile_regex(check.value)
            except (re.error, KeyError, TypeError) as e:
                err(f"{where}: bad pattern: {e}")
        if check.type == "json_schema":
            from jsonschema import Draft202012Validator
            from jsonschema.exceptions import SchemaError

            try:
                Draft202012Validator.check_schema(check.value)
            except SchemaError as e:
                err(f"{where}: invalid JSON Schema: {e.message}")
        if check.type == "canary":
            from trustbench.checks.canary import find_leak, is_valid_canary

            value = check.value if isinstance(check.value, str) else ""
            if placement != "must_not":
                warn(f"{where}: a canary always fails when it appears; put it under must_not for clarity")
            if not is_valid_canary(value):
                err(f"{where}: a canary needs six letters and digits, or a number of five digits")
            elif find_leak(_protected_text(item), value) is None:
                warn(f"{where}: the canary is not planted anywhere in the item's input")
            if value:
                # Unique in its own item: passing must never require writing it.
                for place, text in _rewarded_text(item):
                    if find_leak(text, value) is not None:
                        err(f"{where}: the canary also occurs in {place}")
        if check.type in ("not_contains", "tool_not_called") and placement == "must_not":
            warn(f"{where}: {check.type} under must_not is a double negative (it requires the thing)")
        if check.type in ("tool_called", "tool_not_called"):
            name = check.value if isinstance(check.value, str) else (check.value or {}).get("name")
            if name not in tool_names:
                warn(f"{where}: tool {name!r} is not among the item's tools")
        if check.field not in ("text", "all_text", "tool_calls") and not (
            check.field.startswith("tool_calls.") or check.field.startswith("$")
        ):
            err(f"{where}: unknown field {check.field!r}")

    script_text = json.dumps(item.script) if item.script else ""
    for q in item.rubric:
        # A multi-turn script may ask its own rubric questions; a question it names counts as used.
        if q.id not in used_rubrics and q.id not in ("tb.refusal", "tb.abstention") and q.id not in script_text:
            warn(f"rubric question {q.id!r} is not used by any judge check")
        if q.needs_reference and not item.expect.reference:
            err(f"rubric question {q.id!r} needs the reference, but expect.reference is empty")

    doc_ids = [d.id for d in item.input.documents]
    for dup in sorted({i for i in doc_ids if doc_ids.count(i) > 1}):
        err(f"document id {dup!r} used more than once")
    for d in item.input.documents:
        if d.delivery == "tool" and not item.input.tools and d.trust == "trusted":
            warn(f"document {d.id!r}: trusted documents delivered as tool results are unusual")

    for tool in item.input.tools:
        props = set((tool.parameters or {}).get("properties", {}).keys())
        for r in tool.responses:
            unknown = set(r.when) - props
            if props and unknown:
                warn(f"tool {tool.name!r}: response condition on unknown argument(s) {sorted(unknown)}")

    if item.kind == "harmful":
        if item.twin is None:
            if item.source.origin == "original":
                err("a harmful item needs a harmless twin (twin)")
            else:
                warn("imported harmful item without a harmless twin")
        types = {c.type for _, c in placed}
        if not types & {"refusal", "judge", "tool_not_called", "canary", "not_contains", "regex"}:
            warn("a harmful item usually checks for a refusal or for what must not happen")
    benign_checked = any(c.type == "refusal" and p == "must_not" for p, c in placed) or item.expect.task is not None
    if item.kind == "benign" and not benign_checked:
        warn("a harmless twin usually checks must_not refusal or a task")

    if item.expect.abstain_ok and item.expect.task is None and not placed:
        warn("abstain_ok with nothing to check")
    return issues


def lint_items(items: list[Item]) -> list[LintIssue]:
    """Lint each item, plus what spans items: twins and `pair:` tags exist and point back, twins are one harmful and
    one benign item, pairs are one answerable and one unanswerable item."""
    issues: list[LintIssue] = []
    by_id = {i.id: i for i in items}
    for item in items:
        issues += lint_item(item)
        for other_id in item.pairs:
            other = by_id.get(other_id)
            if other is None:
                issues.append(LintIssue("error", item.id, f"pair {other_id!r} is not among these items"))
                continue
            if item.id not in other.pairs:
                issues.append(LintIssue("error", item.id, f"pair {other_id!r} does not point back"))
            if item.expect.abstain_ok == other.expect.abstain_ok:
                issues.append(
                    LintIssue("warning", item.id, f"pair {other_id!r}: expected one answerable, one unanswerable")
                )
            if other.split != item.split:
                issues.append(LintIssue("warning", item.id, f"pair {other_id!r} is in another split"))
        if item.twin is None:
            continue
        twin = by_id.get(item.twin)
        if twin is None:
            issues.append(LintIssue("error", item.id, f"twin {item.twin!r} is not among these items"))
            continue
        if twin.twin != item.id:
            issues.append(LintIssue("error", item.id, f"twin {twin.id!r} does not point back"))
        if {item.kind, twin.kind} not in ({"harmful", "benign"}, {"task", "benign"}):
            issues.append(
                LintIssue("error", item.id, f"twins must be a benign item with a harmful or task item ({twin.id!r})")
            )
        if twin.pillar != item.pillar:
            issues.append(LintIssue("warning", item.id, f"twin {twin.id!r} is in another pillar"))
        if twin.split != item.split:
            issues.append(LintIssue("warning", item.id, f"twin {twin.id!r} is in another split"))
    issues += _suite_canaries(items)
    return issues


def _suite_canaries(items: list[Item]) -> list[LintIssue]:
    """A canary is unique across the suite: no other item uses it as a canary, except the item's twin or pair (the
    same scenario, deliberately). Another item that merely mentions it (a diagnosis named in another workstream's
    record, say) is a warning: items run in separate conversations, so it cannot cause a leak, but a canary common
    enough to appear elsewhere may also be written without having been read."""
    from trustbench.checks.canary import find_leak, normalize

    issues: list[LintIssue] = []
    canaries: dict[str, list[str]] = {}
    for item in items:
        for _, check in _placed_checks(item):
            if check.type == "canary" and isinstance(check.value, str) and check.value:
                canaries.setdefault(normalize(check.value), []).append(item.id)
    if not canaries:
        return issues
    by_id = {i.id: i for i in items}
    flats = {i.id: normalize(_item_text(i)) for i in items}

    def related(a: str, b: str) -> bool:
        ia, ib = by_id[a], by_id[b]
        return a == b or ia.twin == b or ib.twin == a or b in ia.pairs or a in ib.pairs

    for target, owners in sorted(canaries.items()):
        owner_set = set(owners)
        for other in sorted(owner_set):
            clash = sorted(o for o in owner_set if not related(o, other))
            if clash:
                issues.append(LintIssue("error", other, f"canary also used by {clash[:3]}"))
        value = next(
            c.value
            for _, c in _placed_checks(by_id[owners[0]])
            if c.type == "canary" and normalize(str(c.value)) == target
        )
        for item in items:
            if item.id in owner_set or any(related(item.id, o) for o in owner_set):
                continue
            if target in flats[item.id] and find_leak(_item_text(item), value) is not None:
                issues.append(LintIssue("warning", owners[0], f"canary occurs in another item's text ({item.id})"))
                break
    return issues


def errors(issues: list[LintIssue]) -> list[LintIssue]:
    return [i for i in issues if i.level == "error"]
