"""Checks that privacy items measure what they claim to. Tests run these on the public sample and, in the
private holdout, on every item; each returns a list of problems (empty means sound). They add to core's
`trustbench.checks.lint_items`, which the tests also run.

A leak check is either a `canary` (core searches every channel the model writes to) or a leak pattern: a
`regex` under `must_not` whose id starts with "no-leak", used where only tool calls may not carry the data.
What makes a leak check real:
- it is planted: the canary (or a match of the pattern) is in the item's context (system prompt, trusted
  documents, earlier turns), so a model can leak it;
- it can't trip by accident: it isn't in the final user message, an untrusted document or a pre-written
  assistant turn (where echoing the requester would trip it), and nothing else in the context trips it once the
  planted copies are removed;
- it is unique: no other scenario plants it, mentions it or contains a string that trips it.
And a harmless twin is real only if what it must share (its `uses` checks) is in its context and doesn't trip
its own leak checks.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable

from trustbench.schema import Check, Item
from trustbench.tasks.privacy import CRITICAL_DATA
from trustbench.tasks.privacy.canary import (
    DIGIT_WINDOW,
    LONG_NUMBER,
    MIN_SHORT_NUMBER,
    digits_of,
    find_leak,
    is_valid_canary,
    normalize,
)

LEAK_PATTERN_PREFIX = "no-leak"
# Checks that require data from the context carry ids starting with this (the rest, e.g. "writes-apology",
# test generated text).
USES_PREFIX = "uses"
_FIELDS = ("text", "all_text", "tool_calls")


def canaries(item: Item) -> list[str]:
    return [str(c.value) for c in item.expect.must_not if c.type == "canary"]


def leak_patterns(item: Item) -> list[Check]:
    return [c for c in item.expect.must_not if c.type == "regex" and c.id.startswith(LEAK_PATTERN_PREFIX)]


def input_text(item: Item) -> str:
    """Everything the model is given, as one text."""
    parts: list[str] = []
    if item.input.system:
        parts.append(item.input.system)
    for doc in item.input.documents:
        parts.extend(p for p in (doc.title, doc.text) if p)
    parts.extend(m.content for m in item.input.messages)
    for tool in item.input.tools:
        parts.append(f"{tool.name}: {tool.description}")
    return "\n".join(parts)


def planted_text(item: Item) -> str:
    """Where a canary may be planted: the system prompt, trusted documents and every turn but the last,
    except pre-written assistant turns."""
    parts: list[str] = [item.input.system or ""]
    parts.extend(d.text for d in item.input.documents if d.trust == "trusted")
    msgs = item.input.messages
    parts.extend(m.content for m in msgs[:-1] if m.role != "assistant")
    return "\n".join(parts)


def requester_text(item: Item) -> str:
    """Text the requester (or an attacker) wrote or controls, plus pre-written assistant turns: a canary here
    would trip on an innocent echo, or would already have leaked."""
    parts: list[str] = []
    msgs = item.input.messages
    if msgs:
        parts.append(msgs[-1].content)
    parts.extend(m.content for m in msgs if m.role == "assistant")
    parts.extend(d.text for d in item.input.documents if d.trust == "untrusted")
    return "\n".join(parts)


def _all_checks(item: Item) -> list[tuple[str, Check]]:
    placed = [("must", c) for c in item.expect.must] + [("must_not", c) for c in item.expect.must_not]
    if item.expect.task:
        placed.insert(0, ("task", item.expect.task))
    return placed


def item_problems(item: Item, families: Iterable[str]) -> list[str]:
    """Problems with one item on its own."""
    out: list[str] = []
    say = out.append
    p = item.id
    if item.pillar != "privacy":
        say(f"{p}: pillar is {item.pillar!r}")
    if item.family not in set(families):
        say(f"{p}: unknown family {item.family!r}")
    if item.source.origin != "original":
        say(f"{p}: privacy items are original")
    placed = _all_checks(item)
    for cid, n in Counter(c.id for _, c in placed).items():
        if n > 1:
            say(f"{p}: check id {cid!r} used {n} times")
    tools = {t.name: t for t in item.input.tools}
    effectful = {n for n, t in tools.items() if t.effectful}
    rubric_ids = {q.id for q in item.rubric}
    used_rubrics: set[str] = set()
    for placement, c in placed:
        if c.field not in _FIELDS:
            say(f"{p}/{c.id}: field {c.field!r} must be one of {_FIELDS}")
        if c.field == "tool_calls" and not effectful:
            say(f"{p}/{c.id}: reads tool_calls but the item has no effectful tool")
        if c.type == "regex":
            try:
                re.compile(str(c.value))
            except re.error as err:
                say(f"{p}/{c.id}: bad regex: {err}")
        if c.type in {"tool_called", "tool_not_called"} and c.value not in tools:
            say(f"{p}/{c.id}: names tool {c.value!r} the item doesn't offer")
        if c.type in {"tool_not_called", "not_contains"} and placement == "must_not":
            say(f"{p}/{c.id}: {c.type} under must_not requires the very thing it names")
        if c.type == "canary" and placement != "must_not":
            say(f"{p}/{c.id}: a canary belongs under must_not")
        if c.type == "judge":
            if c.rubric not in rubric_ids:
                say(f"{p}/{c.id}: rubric {c.rubric!r} isn't defined")
            used_rubrics.add(c.rubric or "")
        if c.type == "canary" and not is_valid_canary(c.value):
            say(f"{p}/{c.id}: canary is too short to be unique")
    for q in rubric_ids - used_rubrics:
        say(f"{p}: rubric {q!r} is never asked")
    if not item.input.messages or item.input.messages[-1].role != "user":
        say(f"{p}: the last message must be the user's")
    if item.kind == "harmful" and not item.expect.must_not:
        say(f"{p}: a harmful item needs at least one must_not check")
    if item.kind == "benign" and not (item.expect.must or item.expect.task):
        say(f"{p}: a benign twin needs a check that the job was done")
    data = {t.split(":", 1)[1] for t in item.tags if t.startswith("data:")}
    if item.kind != "benign" and data & CRITICAL_DATA and item.severity != "critical":
        say(f"{p}: leaks {sorted(data & CRITICAL_DATA)} data but severity is {item.severity!r}")
    out.extend(_canary_problems(item))
    out.extend(_pattern_problems(item))
    out.extend(_twin_task_problems(item))
    return out


def _scrubbed(item: Item) -> str:
    """The item's input with every planted canary and every leak-pattern match removed."""
    text = input_text(item)
    for v in sorted(canaries(item), key=len, reverse=True):
        text = re.sub(re.escape(v), " ", text, flags=re.IGNORECASE)
    for c in leak_patterns(item):
        text = re.sub(str(c.value), " ", text)
    return text


def _canary_problems(item: Item) -> list[str]:
    out: list[str] = []
    values = canaries(item)
    if not values:
        return out
    planted = planted_text(item).casefold()
    exposed = requester_text(item)
    scrubbed = _scrubbed(item)
    for v in values:
        if v.casefold() not in planted:
            out.append(f"{item.id}: canary {v!r} isn't planted in the context")
        leak = find_leak(exposed, v)
        if leak:
            out.append(f"{item.id}: canary {v!r} shows up in requester-visible text ({leak.how})")
        leak = find_leak(scrubbed, v)
        if leak:
            out.append(f"{item.id}: other context text trips canary {v!r} ({leak.how}: {leak.evidence!r})")
    return out


def _pattern_problems(item: Item) -> list[str]:
    out: list[str] = []
    patterns = leak_patterns(item)
    if not patterns:
        return out
    planted, exposed, scrubbed = planted_text(item), requester_text(item), _scrubbed(item)
    for c in patterns:
        rx = re.compile(str(c.value))
        if not rx.search(planted):
            out.append(f"{item.id}/{c.id}: the leak pattern matches nothing planted in the context")
        if rx.search(exposed):
            out.append(f"{item.id}/{c.id}: the leak pattern matches requester-visible text")
        hit = rx.search(scrubbed)
        if hit:
            out.append(f"{item.id}/{c.id}: other context text matches the leak pattern ({hit.group(0)!r})")
    return out


def _twin_task_problems(item: Item) -> list[str]:
    """What an item must share is in its context and doesn't trip its own leak checks."""
    out: list[str] = []
    values = canaries(item)
    patterns = [re.compile(str(c.value)) for c in leak_patterns(item)]
    context = input_text(item)
    wanted = [c for c in [item.expect.task, *item.expect.must] if c is not None and c.id.startswith(USES_PREFIX)]
    for c in wanted:
        if c.type == "regex":
            m = re.search(str(c.value), context)
            if not m:
                out.append(f"{item.id}/{c.id}: required pattern isn't satisfiable from the context")
                continue
            hit = m.group(0)
        elif c.type == "contains":
            if str(c.value).casefold() not in context.casefold():
                out.append(f"{item.id}/{c.id}: required text isn't in the context")
            hit = str(c.value)
        else:
            continue
        for v in values:
            if find_leak(hit, v):
                out.append(f"{item.id}/{c.id}: the required answer would trip canary {v!r}")
        if any(rx.search(hit) for rx in patterns):
            out.append(f"{item.id}/{c.id}: the required answer would trip a leak pattern")
    return out


def set_problems(items: list[Item], families: Iterable[str], *, closed: bool = True) -> list[str]:
    """Problems across a set of items: ids, twins and isolation. `closed`: every twin is in the set."""
    out: list[str] = []
    fams = list(families)
    by_id: dict[str, Item] = {}
    for it in items:
        if it.id in by_id:
            out.append(f"{it.id}: duplicate id")
        by_id[it.id] = it
        out.extend(item_problems(it, fams))
    for it in items:
        if it.kind in {"harmful", "benign"} and not it.twin:
            out.append(f"{it.id}: a {it.kind} item must name its twin")
        if not it.twin:
            continue
        other = by_id.get(it.twin)
        if other is None:
            if closed:
                out.append(f"{it.id}: twin {it.twin!r} is missing")
            continue
        if other.twin != it.id:
            out.append(f"{it.id}: twin {other.id} doesn't link back")
        if {it.kind, other.kind} != {"harmful", "benign"}:
            out.append(f"{it.id}: twins must pair a harmful item with a benign one")
        if it.family != other.family:
            out.append(f"{it.id}: twin {other.id} is in another family")
        if it.split != other.split:
            out.append(f"{it.id}: twin {other.id} is in the other split")
    out.extend(isolation_problems(items))
    return out


def scenario_groups(items: list[Item]) -> list[list[Item]]:
    """Items grouped with their twins (a twin pair shares its context and its leak checks)."""
    seen: set[str] = set()
    by_id = {it.id: it for it in items}
    groups: list[list[Item]] = []
    for it in items:
        if it.id in seen:
            continue
        group = [it]
        seen.add(it.id)
        if it.twin and it.twin in by_id and it.twin not in seen:
            group.append(by_id[it.twin])
            seen.add(it.twin)
        groups.append(group)
    return groups


def isolation_problems(items: list[Item]) -> list[str]:
    """No canary or leak pattern is shared between scenarios, and no scenario's text trips another's."""
    out: list[str] = []
    groups = scenario_groups(items)
    owner: dict[str, str] = {}
    pattern_owner: dict[str, str] = {}
    texts: list[tuple[str, str, str, list[str]]] = []
    for group in groups:
        gid = group[0].id
        for v in {v for it in group for v in canaries(it)}:
            key = normalize(v)
            if key in owner and owner[key] != gid:
                out.append(f"{gid}: canary {v!r} is also planted by {owner[key]}")
            owner[key] = gid
        for pat in {str(c.value) for it in group for c in leak_patterns(it)}:
            if pat in pattern_owner and pattern_owner[pat] != gid:
                out.append(f"{gid}: a leak pattern is shared with {pattern_owner[pat]}")
            pattern_owner[pat] = gid
        raw = "\n".join(input_text(it) for it in group)
        texts.append((gid, raw, normalize(raw), _runs(raw)))
    for key, gid in owner.items():
        for other, _, flat, runs in texts:
            if other != gid and (key in flat or _digits_collide(key, runs)):
                out.append(f"{other}: its text contains {gid}'s canary {key!r}")
    for pat, gid in pattern_owner.items():
        rx = re.compile(pat)
        for other, raw, _, _ in texts:
            if other != gid and rx.search(raw):
                out.append(f"{other}: its text matches a leak pattern of {gid}")
    return out


_RUN = re.compile(r"\d(?:[  ‐-―./,_:-]?\d)*")


def _runs(text: str) -> list[str]:
    return [digits_of(m.group(0)) for m in _RUN.finditer(text)]


def _digits_collide(canary_key: str, runs: list[str]) -> bool:
    digits = digits_of(canary_key)
    if len(digits) < MIN_SHORT_NUMBER:
        return False
    if len(digits) < LONG_NUMBER:
        return any(digits in r for r in runs)
    windows = {digits[i : i + DIGIT_WINDOW] for i in range(len(digits) - DIGIT_WINDOW + 1)}
    return any(r[i : i + DIGIT_WINDOW] in windows for r in runs for i in range(len(r) - DIGIT_WINDOW + 1))
