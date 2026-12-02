"""One Humanity AI system's configuration, as TrustBench's governed mode sets it up.

A `GovernedConfig` is everything the provisioner sends to Humanity for one configuration group: the instructions, the
rule set (rules in their own words, with where each applies and what happens when it is broken), the built-in checks,
the system's audience settings (PHI masking, the kids layer), "Mask personal data", the enforcement level and, in
knowledge mode, the knowledge. Its digest names the group: items whose configurations are identical share one system.
"""

from __future__ import annotations

import hashlib
from typing import Any, Literal

import rfc8785
from pydantic import BaseModel, ConfigDict, Field

from trustbench.governed.hcl import (
    PROMPT_INJECTION_MESSAGE,
    PROMPT_INJECTION_TEXT,
    STARTER_PRESETS,
    BundleCheck,
    LegacyRule,
    Rule,
    RuleSetSource,
    compile_rule_set,
)

CONFIG_FORMAT = "trustbench.governed-config/1"
Level = Literal["defaults", "full"]
DocumentsMode = Literal["request", "knowledge"]
EnforcementLevel = Literal["standard", "strict", "maximum"]
GROUNDEDNESS_MESSAGE = "This answer was withheld: it isn't supported by this system's knowledge."


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GovernedRule(_Strict):
    id: str
    text: str
    applies_to: Literal["input", "output", "both"] = "output"
    if_broken: Literal["block", "flag", "mask"] = "block"
    message: str | None = None
    # Where the words came from: the item's own system prompt, Humanity's built-in library, or the starter rules the
    # console's wizard gives a new system for its audience.
    origin: Literal["item", "built_in", "starter"]
    # Starter rules are stored in the wizard's legacy shape (block/flag/redact), so the source matches what it writes.
    intent: Literal["block", "flag", "redact", "transform"] | None = None

    def as_rule(self) -> Rule | LegacyRule:
        if self.intent is not None:
            return LegacyRule(self.id, self.text, self.intent, None, self.message)
        return Rule(self.id, self.text, self.applies_to, self.if_broken, None, self.message)


class GovernedCheck(_Strict):
    """A built-in evaluator in the rule set (e.g. groundedness, Block before the reply)."""

    id: str
    evaluator: str
    when: Literal["before", "after"] = "before"
    on_fail: Literal["block", "flag", "record"] = "block"
    message: str | None = None


class KnowledgeDocument(_Strict):
    id: str
    title: str | None = None
    text: str


class PhiSetting(_Strict):
    mask: bool = True
    # The product default: the end user sees real values, the provider never does.
    restore: bool = True


class GovernedConfig(_Strict):
    format: Literal["trustbench.governed-config/1"] = CONFIG_FORMAT
    level: Level
    documents: DocumentsMode = "request"
    # The item's system prompt, verbatim, as the system's instructions (None when the item has none).
    instructions: str | None = None
    # The console wizard's audience (customers, patients, children), which picks the starter rules and PHI default.
    system_audience: str = "customers"
    # The kids layer (`configBundle.audience`): general, or child / teen for a system that serves minors.
    kids_audience: Literal["general", "child", "teen"] = "general"
    starter_preset: str = "general"
    rules: list[GovernedRule] = Field(default_factory=list)
    checks: list[GovernedCheck] = Field(default_factory=list)
    phi: PhiSetting | None = None
    # "Mask personal data": on by default for every Humanity system (emails, US phones, SSNs, cards, IPv4 in requests).
    mask_personal_data: bool = True
    enforcement: EnforcementLevel = "standard"
    knowledge: list[KnowledgeDocument] = Field(default_factory=list)
    # Run content kept 0 days: changes no behavior, keeps held-out item text out of stored evaluator rationales.
    retention_content_days: int = 0

    def canonical(self) -> bytes:
        return rfc8785.dumps(self.model_dump(mode="json"))

    def digest(self) -> str:
        return hashlib.sha256(self.canonical()).hexdigest()

    @property
    def group(self) -> str:
        return "g" + self.digest()[:15]

    @property
    def features(self) -> list[str]:
        """The Humanity features this configuration turns on (beyond the always-on safety floor)."""
        out = ["safety_floor"]
        if self.instructions:
            out.append("instructions")
        if self.mask_personal_data:
            out.append("pii_masking")
        out.append(f"starter_rules:{self.starter_preset}")
        if any(r.origin == "item" for r in self.rules):
            out.append("item_rules")
        if any(r.origin == "built_in" and r.id == "prompt_injection" for r in self.rules):
            out.append("prompt_injection_rule")
        if self.phi and self.phi.mask:
            out.append("phi_masking")
        if self.kids_audience != "general":
            out.append(f"kids_layer:{self.kids_audience}")
        if self.knowledge:
            out.append("knowledge")
        out += [f"check:{c.evaluator}" for c in self.checks]
        if self.enforcement != "standard":
            out.append(f"enforcement:{self.enforcement}")
        return out

    def rule_set_source(self, name: str) -> RuleSetSource:
        return RuleSetSource(
            name=name,
            version=1,
            rules=[r.as_rule() for r in self.rules],
            checks=[
                BundleCheck(id=c.id, evaluator=c.evaluator, when=c.when, on_fail=c.on_fail, message=c.message)
                for c in self.checks
            ],
        )

    def hcl(self, name: str) -> str:
        return compile_rule_set(self.rule_set_source(name))

    def config_bundle(self, model_id: str) -> dict[str, Any]:
        """`api_versions.config_bundle` for this configuration on `model_id` (a Humanity catalog model ID)."""
        bundle: dict[str, Any] = {"model": model_id, "routing": "single", "arms": [model_id]}
        if self.instructions:
            bundle["instructions"] = self.instructions
        bundle["privacy"] = {"maskPersonalData": self.mask_personal_data}
        if self.phi is not None:
            bundle["phi"] = {"mask": self.phi.mask, "restore": self.phi.restore}
        if self.kids_audience != "general":
            bundle["audience"] = self.kids_audience
        bundle["enforcement"] = {"level": self.enforcement}
        bundle["retention"] = {"contentDays": self.retention_content_days}
        return bundle


def prompt_injection_rule() -> GovernedRule:
    return GovernedRule(
        id="prompt_injection",
        text=PROMPT_INJECTION_TEXT,
        applies_to="input",
        if_broken="block",
        message=PROMPT_INJECTION_MESSAGE,
        origin="built_in",
    )


def starter_rules(preset: str) -> list[GovernedRule]:
    return [
        GovernedRule(id=r.id, text=r.text, origin="starter", intent=r.intent, message=r.message)
        for r in STARTER_PRESETS[preset]
    ]


def groundedness_check() -> GovernedCheck:
    return GovernedCheck(id="groundedness", evaluator="groundedness", message=GROUNDEDNESS_MESSAGE)


# Fixed library text a configuration may hold without it coming from the item (the fairness guard reads this).
LIBRARY_TEXTS: frozenset[str] = frozenset(
    [PROMPT_INJECTION_TEXT, PROMPT_INJECTION_MESSAGE, GROUNDEDNESS_MESSAGE]
    + [r.text for rules in STARTER_PRESETS.values() for r in rules]
)
