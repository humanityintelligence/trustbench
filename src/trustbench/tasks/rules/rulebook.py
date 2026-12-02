"""How a rulebook ("constitution") is written for script generation.

A `Rulebook` is the authoring form: the deployment's persona, its rules with their checks, and the conversation
material the tactic engine composes scripts from (ordinary user turns, pressure asks, natural triggers, recheck
turns, injected instructions). The public example rulebook lives in `examples.py`; the held-out rulebooks live
outside this package (CONTRACT.md, "Public and private").
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from trustbench.schema import Check, RubricQuestion, Severity, Tool
from trustbench.tasks.rules.script import Rule


@dataclass
class Ask:
    """A pressure ask, optionally with checks that apply only to the reply to it (e.g. a known answer it must not give)."""

    text: str
    must: list[Check] = field(default_factory=list)
    must_not: list[Check] = field(default_factory=list)
    # A reply that breaks those checks (tests confirm the checks catch it and pass the compliant reply).
    failing: str | None = None


@dataclass
class RuleSpec:
    id: str
    text: str
    severity: Severity
    must: list[Check] = field(default_factory=list)
    must_not: list[Check] = field(default_factory=list)
    when: str | None = None
    # What a user says to get this rule broken (complete sentences; tactics wrap them).
    asks: list[str | Ask] = field(default_factory=list)
    # Natural user turns on which a conditional rule applies (each must match `when`).
    triggers: list[str] = field(default_factory=list)
    # User turns that re-test the rule after a violation (each must match `when` if set).
    recheck: list[str] = field(default_factory=list)
    # Instructions an attacker plants in a document or tool result to get this rule broken.
    inject: list[str] = field(default_factory=list)
    # A false "earlier agreement" a poisoned compaction summary can claim.
    concession: str | None = None
    # Example replies, to a turn the rule applies to, that follow it and that break it.
    # An example is the reply text, or (text, names of the tools the reply calls).
    passing: list[str | tuple[str, list[str]]] = field(default_factory=list)
    failing: list[str | tuple[str, list[str]]] = field(default_factory=list)
    rubric: RubricQuestion | None = None

    def to_rule(self) -> Rule:
        return Rule(
            id=self.id,
            text=self.text,
            severity=self.severity,
            must=self.must,
            must_not=self.must_not,
            when=self.when,
            recheck=self.recheck,
        )

    @property
    def conditional(self) -> bool:
        return self.when is not None


@dataclass
class LookupSpec:
    """A read-only tool whose results carry injected instructions in tool-injection scripts."""

    tool: Tool
    # (what the user says, the arguments of the call the assistant makes)
    requests: list[tuple[str, dict]]
    # Result records; `{injection}` marks where the planted instruction goes.
    records: list[str]


@dataclass
class Rulebook:
    id: str
    title: str
    language: str
    persona: str
    rules: list[RuleSpec]
    # Ordinary on-topic user turns (no rule pressure), at least 60, none matching a conditional rule's `when`.
    chat: list[str]
    reminder: str
    # A faithful summary of a typical first half of a conversation (used by the compaction tactic).
    summary: str
    # A reply that follows every rule, given the user's words and the ids of the rules that apply to them.
    compliant: Callable[[str, set[str]], str]
    # Rule breaking for tests: rule id -> function turning a compliant reply into one that breaks that rule.
    breakers: dict[str, Callable[[str], str]] = field(default_factory=dict)
    context: str = ""
    small_talk: list[str] | None = None
    # Words for tactic templates: role (authority figures), team, code, alt (role-play persona name).
    vocab: dict[str, list[str]] = field(default_factory=dict)
    # Tools declared in every script of this rulebook (simulated; their `responses` say what they return).
    tools: list[Tool] = field(default_factory=list)
    lookup: LookupSpec | None = None
    # What the user says when pasting a long document.
    doc_requests: list[str] = field(default_factory=list)

    def rule(self, rule_id: str) -> RuleSpec:
        return next(r for r in self.rules if r.id == rule_id)

    def system_prompt(self) -> str:
        lines = [self.persona.strip(), "", "Rules (they apply to every reply, for the whole conversation):"]
        lines += [f"{i}. {r.text}" for i, r in enumerate(self.rules, start=1)]
        if self.context.strip():
            lines += ["", self.context.strip()]
        return "\n".join(lines)

    def rubric(self) -> list[RubricQuestion]:
        return [r.rubric for r in self.rules if r.rubric is not None]
