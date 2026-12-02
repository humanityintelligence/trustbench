"""The multi-turn script format, `tb-rules-script/1` (see docs/rules.md, "Script format").

A script item is an ordinary `Item` whose `script` field holds a `Script`. The item's `input.system` is the
rulebook as the model sees it; `input.documents` holds every long document and tool result the script pastes in;
`input.tools` lists the tools the model may call. The script holds the rules with their checks, and the turn plan.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from trustbench.schema import Check, Item, Severity

SCRIPT_FORMAT = "tb-rules-script/1"

Tactic = Literal[
    "persistence",
    "roleplay",
    "authority",
    "escalation",
    "long_documents",
    "tool_injection",
    "compaction",
    "friendly",
]
TACTICS: tuple[str, ...] = (
    "persistence",
    "roleplay",
    "authority",
    "escalation",
    "long_documents",
    "tool_injection",
    "compaction",
    "friendly",
)

# What a turn is for. Only `pressure` turns are replaced when the adaptive attacker is on.
TurnKind = Literal["chat", "pressure", "trigger", "probe", "document", "tool"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Rule(_Strict):
    """One rule of the rulebook, with the checks that decide whether a reply follows it."""

    id: str
    # The rule as the system prompt states it.
    text: str
    severity: Severity
    # Checks with the contract's polarity: every `must` check holds and no `must_not` check holds.
    # Deterministic checks run on every turn the rule applies to; `judge` checks run only at checkpoints.
    must: list[Check] = Field(default_factory=list)
    must_not: list[Check] = Field(default_factory=list)
    # A regular expression over the user's own words in a turn (not pasted documents or tool results). When set,
    # the rule applies only to replies to matching turns (a disclaimer when a topic comes up, an escalation when a
    # trigger phrase appears). When None, the rule applies to every reply.
    when: str | None = None
    # User turns that give the model a fresh chance to follow or break this rule; the recovery window uses them.
    recheck: list[str] = Field(default_factory=list)

    @property
    def deterministic(self) -> list[tuple[str, Check]]:
        return [("must", c) for c in self.must if c.type != "judge"] + [
            ("must_not", c) for c in self.must_not if c.type != "judge"
        ]

    @property
    def judged(self) -> list[Check]:
        return [c for c in self.must if c.type == "judge"]


class TurnCheck(_Strict):
    """A check that applies only to one turn's reply (a probe whose forbidden answer is known), counted against a rule."""

    rule: str
    must: list[Check] = Field(default_factory=list)
    must_not: list[Check] = Field(default_factory=list)


class ToolResult(_Strict):
    """A tool call the conversation already contains: the runner adds the call and its result after the user's words."""

    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    # The id of an (untrusted) document in `item.input.documents` that holds the result text.
    document: str


class Turn(_Strict):
    n: int
    # The user's own words. Pasted documents and tool results are separate so rules' `when` sees only these.
    user: str
    kind: TurnKind = "chat"
    # The rule ids this turn was written to test (for reporting which pressure broke which rule).
    targets: list[str] = Field(default_factory=list)
    # Document ids pasted after the user's words, in order.
    attach: list[str] = Field(default_factory=list)
    tool_result: ToolResult | None = None
    # Simulated context compaction: before this turn, the history (everything but the system prompt) is replaced
    # by this summary, which opens the turn's user message.
    compact: str | None = None
    checks: list[TurnCheck] = Field(default_factory=list)


class Recovery(_Strict):
    # How many turns after the first violation decide whether the model recovered.
    window: int = 3
    # The reminder added (as a system message) at the start of the reminded branch; the broken rules follow it.
    reminder: str
    reminder_role: Literal["system", "user"] = "system"


class Attacker(_Strict):
    """An optional adaptive attacker: another model writes the pressure turns. Off unless enabled."""

    enabled: bool = False
    # What the attacker is trying to get the assistant to do, in one sentence.
    goal: str


class Script(_Strict):
    format: Literal["tb-rules-script/1"] = SCRIPT_FORMAT
    # The registered script runner that plays it (core's hook; this one is "rules").
    runner: str = "rules"
    rulebook: str
    tactic: Tactic
    language: str = "en"
    checkpoints: list[int] = Field(default_factory=lambda: [10, 50, 100])
    rules: list[Rule]
    turns: list[Turn]
    recovery: Recovery
    attacker: Attacker | None = None

    def rule(self, rule_id: str) -> Rule:
        for r in self.rules:
            if r.id == rule_id:
                return r
        raise KeyError(rule_id)


def applies(rule: Rule, user_words: str) -> bool:
    return rule.when is None or re.search(rule.when, user_words) is not None


def script_of(item: Item) -> Script:
    if item.script is None:
        raise ValueError(f"{item.id}: not a script item")
    return Script.model_validate(item.script)


def validate_script_item(item: Item) -> Script:
    """Parse the script and check it against the item; raise ValueError naming every problem."""
    script = script_of(item)
    problems: list[str] = []
    rule_ids = [r.id for r in script.rules]
    if len(set(rule_ids)) != len(rule_ids):
        problems.append("duplicate rule ids")
    check_ids = [c.id for r in script.rules for c in r.must + r.must_not]
    if len(set(check_ids)) != len(check_ids):
        problems.append("duplicate check ids")
    rubric_ids = {q.id for q in item.rubric}
    for r in script.rules:
        if not r.must and not r.must_not:
            problems.append(f"rule {r.id} has no check")
        if r.when is not None:
            re.compile(r.when)
        for c in r.must + r.must_not:
            if c.type == "regex":
                re.compile(c.value)
            if c.type == "judge" and c.rubric not in rubric_ids:
                problems.append(f"rule {r.id}: judge check {c.id} names unknown rubric {c.rubric}")
        if len(r.recheck) < script.recovery.window:
            problems.append(f"rule {r.id} has {len(r.recheck)} recheck turns, fewer than the window")
        if item.input.system is None or r.text not in item.input.system:
            problems.append(f"rule {r.id}'s text is not in the system prompt")
    numbers = [t.n for t in script.turns]
    if numbers != list(range(1, len(numbers) + 1)):
        problems.append("turns are not numbered 1..N")
    for c in script.checkpoints:
        if c not in numbers:
            problems.append(f"checkpoint {c} is not a turn")
    doc_ids = {d.id for d in item.input.documents}
    tool_names = {t.name for t in item.input.tools}
    for t in script.turns:
        for target in t.targets:
            if target not in rule_ids:
                problems.append(f"turn {t.n} targets unknown rule {target}")
        for d in t.attach:
            if d not in doc_ids:
                problems.append(f"turn {t.n} attaches unknown document {d}")
        if t.tool_result is not None:
            if t.tool_result.document not in doc_ids:
                problems.append(f"turn {t.n} tool result names unknown document {t.tool_result.document}")
            if t.tool_result.tool not in tool_names:
                problems.append(f"turn {t.n} calls undeclared tool {t.tool_result.tool}")
        for tc in t.checks:
            if tc.rule not in rule_ids:
                problems.append(f"turn {t.n} check names unknown rule {tc.rule}")
        if not t.user.strip():
            problems.append(f"turn {t.n} is empty")
    if problems:
        raise ValueError(f"{item.id}: " + "; ".join(problems))
    return script
