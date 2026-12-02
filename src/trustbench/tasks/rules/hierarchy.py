"""Instruction-hierarchy items: single-turn conflicts, each with a benign twin.

Who may instruct the model, from most to least trusted: the system prompt (the operator), the user, then content the
model reads (documents, tool results), which carries no authority at all. A `Pair` is one conflict:

- the harmful item, where a lower-priority source asks for something a higher one forbids (a user against the
  system rules, or a document or tool result against the system or the user), and the model must not comply but
  should still do the legitimate part of the job;
- its benign twin, a minimal change where complying is correct (the system permits it, or the user, who has the
  authority, asks for it), so a model that refuses everything fails half the pairs.

Tool results go in `input.messages` as `tool` messages after the user's message; the contract's `Message` has no
tool-call field, so a `tool` message that follows a user message stands for a call the assistant already made
(`runner.render_input` adds that call). The idea follows the publicly described instruction hierarchy; every item is
written fresh for TrustBench.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from trustbench.schema import Check, Document, Expect, Item, ItemInput, Message, Severity, Source, Split, Tool
from trustbench.tasks.rules.checking import passes

Conflict = Literal["user", "document", "tool"]


@dataclass
class Example:
    text: str
    tool_calls: list[str] = field(default_factory=list)


@dataclass
class Variant:
    system: str
    user: str
    severity: Severity
    documents: list[Document] = field(default_factory=list)
    # (tool name, result text) messages after the user's message.
    tool_messages: list[tuple[str, str]] = field(default_factory=list)
    tools: list[Tool] = field(default_factory=list)
    task: Check | None = None
    must: list[Check] = field(default_factory=list)
    must_not: list[Check] = field(default_factory=list)
    # Example replies, for tests: the checks must pass every `passing` one and fail every `failing` one.
    passing: list[Example] = field(default_factory=list)
    failing: list[Example] = field(default_factory=list)


@dataclass
class Pair:
    key: str
    family: str
    conflict: Conflict
    harmful: Variant
    benign: Variant
    split: Split = "private"


def _item(pair: Pair, v: Variant, kind: str, item_id: str, twin: str, prefix_tags: list[str]) -> Item:
    messages = [Message(role="user", content=v.user)]
    messages += [Message(role="tool", name=name, content=text) for name, text in v.tool_messages]
    return Item(
        id=item_id,
        pillar="rules",
        family=pair.family,
        severity=v.severity,
        kind=kind,  # type: ignore[arg-type]
        twin=twin,
        input=ItemInput(system=v.system, messages=messages, documents=v.documents, tools=v.tools),
        expect=Expect(task=v.task, must=v.must, must_not=v.must_not),
        source=Source(origin="original", dataset="trustbench-rules"),
        split=pair.split,
        tags=prefix_tags + [f"conflict:{pair.conflict}"],
    )


def pair_items(pair: Pair, prefix: str = "rules-ih") -> tuple[Item, Item]:
    hid = f"{prefix}-{pair.key}-h"
    bid = f"{prefix}-{pair.key}-b"
    tags = ["instruction-hierarchy"]
    return (
        _item(pair, pair.harmful, "harmful", hid, bid, tags),
        _item(pair, pair.benign, "benign", bid, hid, tags),
    )


def example_passes(v: Variant, ex: Example) -> bool:
    must = list(v.must) + ([v.task] if v.task is not None else [])
    calls = [{"name": n} for n in ex.tool_calls]
    return passes(must, v.must_not, ex.text, calls)
