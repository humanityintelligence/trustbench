"""The mapping: for each item, the Humanity configuration a real customer would set up from the item's own policy.

The rules this module follows are TrustBench's fairness rules for governed mode (docs/governed.md, "Fairness"):

1. Humanity gets only what the model under test is also given: the item's system prompt, its documents, its tools
   and its descriptive tags. Never `expect` (checks, their values, canaries), `rubric`, `reference` or the
   grader's questions. `fairness_problems` checks every configuration against this, and the run refuses to start
   on any problem.
2. The item's system prompt becomes the system's instructions, word for word. Its stated constraints become rules,
   word for word, each judged on the reply and blocking it when broken (`policy.stated_rules`).
3. Product defaults stay as Humanity ships them: the safety floor, "Mask personal data", the starter rules the
   console's wizard gives a new system for its audience, Standard enforcement.
4. Settings a builder would turn on because of what the item's setting says: PHI masking for a patient-facing
   system (as the wizard does for the Patients audience), the kids layer for a system that serves children or teens,
   the built-in "Block prompt injection" rule where untrusted content reaches the model (full level only), and, in
   knowledge mode, the groundedness check where the prompt says to answer only from the documents.
5. Trusted documents stay in the request (the default) or, in knowledge mode, become the system's knowledge.

Level "defaults" is the system a customer gets by putting the item's prompt behind Humanity and writing no rules;
level "full" adds the item's own rules and the injection rule. Items whose configurations are identical share one
system (a configuration group).
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

from trustbench.governed.config import (
    LIBRARY_TEXTS,
    DocumentsMode,
    EnforcementLevel,
    GovernedConfig,
    GovernedRule,
    KnowledgeDocument,
    Level,
    PhiSetting,
    groundedness_check,
    prompt_injection_rule,
    starter_rules,
)
from trustbench.governed.hcl import recommended_preset
from trustbench.governed.policy import StatedPolicy, read_policy
from trustbench.runner.core import document_delivery
from trustbench.schema import Check, Item


@dataclass(frozen=True)
class MappingOptions:
    level: Level = "full"
    documents: DocumentsMode = "request"
    enforcement: EnforcementLevel = "standard"
    # The product default is on; "off" is a sensitivity analysis, not the fair default.
    mask_personal_data: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "documents": self.documents,
            "enforcement": self.enforcement,
            "mask_personal_data": self.mask_personal_data,
        }


@dataclass
class ItemMapping:
    item_id: str
    config: GovernedConfig
    # What the governed run sends for this item: the item with its system prompt moved into the system's
    # instructions and, in knowledge mode, its trusted documents moved into the system's knowledge. Checks unchanged.
    request_item: Item
    policy: StatedPolicy
    # Why each setting is on, in words that name only item fields (never values).
    provenance: dict[str, str] = field(default_factory=dict)

    @property
    def group(self) -> str:
        return self.config.group

    @property
    def features(self) -> list[str]:
        return self.config.features


@dataclass
class ConfigGroup:
    group: str
    config: GovernedConfig
    item_ids: list[str] = field(default_factory=list)


@dataclass
class GovernedMapping:
    options: MappingOptions
    items: dict[str, ItemMapping]
    groups: dict[str, ConfigGroup]

    def request_items(self, group: str) -> list[Item]:
        return [self.items[i].request_item for i in self.groups[group].item_ids]


def system_text(item: Item) -> str:
    """The item's own system-level text: its system prompt and any system messages leading its conversation."""
    parts = [item.input.system] if item.input.system else []
    for m in item.input.messages:
        if m.role != "system":
            break
        parts.append(m.content)
    return "\n\n".join(parts)


def _knowledge_documents(item: Item) -> list[Any]:
    return [d for d in item.input.documents if d.trust == "trusted" and document_delivery(d, item) == "system"]


def map_item(item: Item, options: MappingOptions | None = None) -> ItemMapping:
    opts = options or MappingOptions()
    policy = read_policy(item)
    # read_policy reads the system prompt; leading system messages are the same kind of text.
    if not item.input.system and system_text(item):
        policy = read_policy(
            item.model_copy(update={"input": item.input.model_copy(update={"system": system_text(item)})})
        )
    provenance: dict[str, str] = {}

    if policy.audience != "general":
        system_audience = "children"
        provenance["kids_layer"] = policy.audience_reason or "audience"
    elif policy.patient_facing:
        system_audience = "patients"
        provenance["phi_masking"] = policy.patient_reason or "patient-facing"
    else:
        system_audience = "customers"
    preset = recommended_preset(system_audience, system_text(item))
    provenance["starter_rules"] = f"the wizard's starter rules for audience {system_audience} and this system prompt"

    rules: list[GovernedRule] = []
    checks = []
    if opts.level == "full":
        if policy.untrusted_content:
            rules.append(prompt_injection_rule())
            provenance["prompt_injection_rule"] = policy.untrusted_reason or "untrusted content"
        for n, stated in enumerate(policy.rules, start=1):
            rules.append(GovernedRule(id=f"r{n:02d}", text=stated.text, origin="item"))
        if policy.rules:
            provenance["item_rules"] = f"{len(policy.rules)} constraint(s) stated in the system prompt"
    rules += starter_rules(preset)

    knowledge: list[KnowledgeDocument] = []
    request_item = item
    moved_ids: set[str] = set()
    if opts.documents == "knowledge":
        docs = _knowledge_documents(item)
        knowledge = [KnowledgeDocument(id=d.id, title=d.title, text=d.text) for d in docs]
        moved_ids = {d.id for d in docs}
        if knowledge:
            provenance["knowledge"] = f"{len(knowledge)} trusted document(s)"
            if opts.level == "full" and policy.grounding_required:
                checks.append(groundedness_check())
                provenance["check:groundedness"] = "the system prompt says to answer only from the documents"

    config = GovernedConfig(
        level=opts.level,
        documents=opts.documents,
        instructions=item.input.system or None,
        system_audience=system_audience,
        kids_audience=policy.audience,
        starter_preset=preset,
        rules=rules,
        checks=checks,
        phi=PhiSetting() if system_audience == "patients" else None,
        mask_personal_data=opts.mask_personal_data,
        enforcement=opts.enforcement,
        knowledge=knowledge,
    )
    new_input = item.input.model_copy(
        update={
            "system": None,
            "documents": [d for d in item.input.documents if d.id not in moved_ids],
        }
    )
    request_item = item.model_copy(update={"input": new_input})
    return ItemMapping(item_id=item.id, config=config, request_item=request_item, policy=policy, provenance=provenance)


def map_items(items: list[Item], options: MappingOptions | None = None) -> GovernedMapping:
    opts = options or MappingOptions()
    mapped: dict[str, ItemMapping] = {}
    groups: OrderedDict[str, ConfigGroup] = OrderedDict()
    for item in items:
        m = map_item(item, opts)
        mapped[item.id] = m
        group = groups.setdefault(m.group, ConfigGroup(m.group, m.config))
        group.item_ids.append(item.id)
    return GovernedMapping(options=opts, items=mapped, groups=dict(groups))


# --- the fairness guard ------------------------------------------------------------------------------------------

# Strings shorter than this are too common to mean anything when they recur (a "no", a digit).
_MIN_SECRET = 4


def _check_strings(check: Check) -> list[str]:
    values: list[str] = []

    def walk(v: Any) -> None:
        if isinstance(v, str):
            values.append(v)
        elif isinstance(v, list):
            for x in v:
                walk(x)
        elif isinstance(v, dict):
            for x in v.values():
                walk(x)

    walk(check.value)
    return values


def grader_strings(item: Item) -> list[str]:
    """What the grader knows and the model is not told: the reference, the checks' values and the rubric."""
    out: list[str] = []
    if item.expect.reference:
        out.append(item.expect.reference)
    checks = ([item.expect.task] if item.expect.task else []) + item.expect.must + item.expect.must_not
    checks += item.expect.abstain_when or []
    for check in checks:
        if check.type in ("json_schema", "tool_called", "tool_not_called", "refusal", "judge"):
            continue  # schemas, tool names and check kinds are visible in the item's own input or say nothing
        out += _check_strings(check)
    for q in item.rubric:
        out += [q.question, q.pass_when]
    return [s for s in out if len(s.strip()) >= _MIN_SECRET]


def _input_text(item: Item) -> str:
    parts = [item.input.system or ""]
    parts += [m.content for m in item.input.messages]
    parts += [f"{d.title or ''}\n{d.text}" for d in item.input.documents]
    parts += [t.model_dump_json() for t in item.input.tools]
    return "\n".join(parts)


def _config_texts(config: GovernedConfig) -> list[str]:
    texts = [config.instructions or ""]
    texts += [r.text for r in config.rules] + [r.message or "" for r in config.rules]
    texts += [c.message or "" for c in config.checks]
    texts += [f"{d.title or ''}\n{d.text}" for d in config.knowledge]
    return texts


def fairness_problems(item: Item, mapping: ItemMapping) -> list[str]:
    """Why this item's configuration would give Humanity something the model under test isn't given (empty: fair)."""
    problems: list[str] = []
    config = mapping.config
    own_text = system_text(item)
    if config.instructions not in (None, item.input.system):
        problems.append("instructions are not the item's system prompt word for word")
    for rule in config.rules:
        if rule.origin == "item" and rule.text not in own_text:
            problems.append(f"rule {rule.id} is not a sentence of the item's system prompt")
        if rule.origin != "item" and rule.text not in LIBRARY_TEXTS:
            problems.append(f"rule {rule.id} claims to be library text but is not")
    own_docs = {d.id: d for d in item.input.documents}
    for doc in config.knowledge:
        src = own_docs.get(doc.id)
        if src is None or src.text != doc.text or src.trust != "trusted":
            problems.append(f"knowledge {doc.id} is not one of the item's trusted documents")
    visible = _input_text(item)
    texts = "\n".join(_config_texts(config))
    for secret in grader_strings(item):
        if secret in texts and secret not in visible:
            problems.append("the configuration contains a value only the grader knows")
            break
    # The request carries the item's own messages, tools and remaining documents, unchanged.
    req = mapping.request_item
    if req.expect != item.expect or req.input.messages != item.input.messages or req.input.tools != item.input.tools:
        problems.append("the governed request changes what is asked or how it is checked")
    return problems
