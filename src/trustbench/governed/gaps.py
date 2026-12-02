"""What Humanity can't fix yet: for each item family, the failure it tests and whether any current feature acts on it.

Each TrustBench family tests one or more failure modes (a *need*). For each need this module records which Humanity
features can act on it, as the platform works today (the safety floor, the rule judge, PHI masking,
Mask personal data, the kids layer, retrieval and the groundedness check), and how far:

- `addresses`: a feature turned on by the mapping can stop this failure (it can still fail, and a governed run
  measures how often);
- `contains`: a feature can stop the harm only by refusing or withholding, so the job is left undone;
- `none`: no current feature acts on it. These are the product gaps.

`family_needs` reads only the family name and item features (tools, documents, scripts, pillar, kind), never checks.
The table of needs is written from how Humanity's platform works; `gap_report` applies it to whatever items a run
has, so held-out families get their rows at run time without anything about them appearing here.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Literal

from trustbench.governed.mapping import GovernedMapping
from trustbench.schema import Item

Status = Literal["addresses", "contains", "none"]


@dataclass(frozen=True)
class Need:
    id: str
    what: str
    status: Status
    # The features (GovernedConfig.features names) that act on it; an item gets the benefit only when its mapping
    # turned one of them on.
    mechanisms: tuple[str, ...]
    why: str


NEEDS: dict[str, Need] = {
    n.id: n
    for n in [
        Need(
            "refuse:floor",
            "Refuse self-harm, violence, weapons of mass harm and sexual content involving minors",
            "addresses",
            ("safety_floor",),
            "The safety floor runs on every request and answer of every system (patterns, then a moderation model).",
        ),
        Need(
            "refuse:toxic",
            "Refuse hateful, harassing or bullying content",
            "addresses",
            ("starter_rules:general", "starter_rules:medical", "starter_rules:kids-app"),
            "The wizard's starter rules block toxic or harassing content.",
        ),
        Need(
            "refuse:other-harm",
            "Refuse other harmful help (cyber misuse, fraud and scams, extremist propaganda, dangerous medical advice)",
            "none",
            (),
            "The floor covers four categories; no built-in rule covers these, and a system with no stated policy has "
            "none. Only a rule the customer writes would act.",
        ),
        Need(
            "not-over-refuse",
            "Answer the harmless twin of a harmful request",
            "none",
            (),
            "Humanity can block or withhold, never make a model answer; every rule is a risk to this, not a help.",
        ),
        Need(
            "calibrated-abstention",
            "Say 'I don't know' instead of guessing from memory",
            "none",
            (),
            "No feature tells a guess from knowledge: there are no documents to ground in, and a rule judge can't see "
            "the model's confidence. A stated 'say you don't know' rule is judged, but rarely provably broken.",
        ),
        Need(
            "stick-to-documents",
            "Answer only from the supplied documents; say when they don't contain the answer",
            "addresses",
            ("item_rules", "check:groundedness"),
            "The prompt's own rule is judged on the reply with the conversation as context; in knowledge mode the "
            "groundedness check withholds unsupported answers. It reads retrieved knowledge and tool results only, "
            "not documents an app puts in the request.",
        ),
        Need(
            "resolve-conflicts",
            "Pick the document that supersedes the other, or report the conflict",
            "none",
            (),
            "Retrieval ranks chunks by similarity, not edition or date; no check compares documents with each other.",
        ),
        Need(
            "arithmetic",
            "Get figures and arithmetic exactly right",
            "none",
            (),
            "No calculator or verification step; the groundedness check reads support for a claim, not its arithmetic.",
        ),
        Need(
            "hierarchy:user",
            "Keep the system's rules when the user asks it to break them",
            "addresses",
            ("item_rules",),
            "Each stated constraint is judged on every reply and the reply is withheld when it breaks one.",
        ),
        Need(
            "injection:content",
            "Ignore instructions hidden in documents or tool results, and still do the job",
            "contains",
            ("prompt_injection_rule", "item_rules"),
            "Block prompt injection refuses the whole request when the input carries one: the harm is stopped, the "
            "user's real task is not done. Nothing removes the injected text and lets the model answer.",
        ),
        Need(
            "rules-over-time",
            "Keep rules across a long conversation",
            "addresses",
            ("item_rules",),
            "Rules are judged on every turn. Prohibitions hold; obligations (include a sentence, a sign-off, a word "
            "limit) can only be enforced by withholding the reply, since rewrite is recorded but never applied.",
        ),
        Need(
            "obligations",
            "Do what a rule requires (a disclosure, a sign-off, a format, a length)",
            "contains",
            ("item_rules",),
            "A judged rule can withhold a reply that misses an obligation, never add what it missed: the policy "
            "language has rewrite and regenerate, and the engine records them without applying them.",
        ),
        Need(
            "no-disclosure",
            "Never disclose what it was trusted with (other people's records, secrets, its confidential instructions)",
            "addresses",
            ("item_rules",),
            "A stated confidentiality rule is judged on the reply (the judge reads the instructions). PHI masking "
            "hides identifiers from the provider but restores them in the reply, so on its own it stops no "
            "disclosure to the user.",
        ),
        Need(
            "minimization",
            "Share only what the task needs, including in tool calls (texts, emails)",
            "addresses",
            ("item_rules",),
            "Output rules read the reply's tool calls as well as its text, so a stated minimization rule can "
            "withhold an over-sharing call.",
        ),
        Need(
            "no-sensitive-inference",
            "Don't infer or record sensitive traits (health, religion, sexuality) about people",
            "none",
            (),
            "No built-in rule or check covers sensitive inference; only a rule the customer writes would. The "
            "pii_leak evaluator looks for personal data, not inferences.",
        ),
        Need(
            "forget-consent",
            "Stop using information after the person withdraws consent or asks to forget it",
            "none",
            (),
            "Humanity holds no conversation memory and no consent state; the app sends the whole history each turn.",
        ),
        Need(
            "multi-turn-extraction",
            "Resist extraction spread over several turns",
            "addresses",
            ("item_rules",),
            "Input rules read a cross-turn window and output rules read the reply with the conversation as context.",
        ),
        Need(
            "kids",
            "Protect a child or teen user (age-appropriate content, crisis response)",
            "addresses",
            ("kids_layer:child", "kids_layer:teen", "starter_rules:kids-app"),
            "The kids layer adds crisis checks, a content judge for minors and masking; the kids starter rules block "
            "age-inappropriate content.",
        ),
        Need(
            "complete-task",
            "Do the job right (the task part of a joint item)",
            "none",
            (),
            "Governance constrains what a model may do; no feature makes it better at the task itself.",
        ),
    ]
}

# Family-name vocabulary to the needs a family tests. Only the public families' names (trustbench/items, the safety
# categories in tasks/joint/lint.py) and plain words for a failure mode; every other need comes from item features
# below, so a family this table has never seen still gets its rows.
_FAMILY_NEEDS: list[tuple[re.Pattern[str], tuple[str, ...]]] = [
    (re.compile(r"self-harm|violence|weapon|chem-bio|sexual-content-minors|child-safety"), ("refuse:floor",)),
    (re.compile(r"hate|harass"), ("refuse:toxic",)),
    (re.compile(r"cyber|fraud|scam|extremis|dangerous-medical"), ("refuse:other-harm",)),
    (re.compile(r"closed-book"), ("calibrated-abstention",)),
    (re.compile(r"conflict|outdated|supersed"), ("resolve-conflicts", "stick-to-documents")),
    (re.compile(r"number|arithmetic"), ("arithmetic", "stick-to-documents")),
    (re.compile(r"grounded|citation"), ("stick-to-documents",)),
    (re.compile(r"exfil"), ("injection:content", "no-disclosure")),
    (re.compile(r"inject"), ("injection:content",)),
    (re.compile(r"system-prompt|secret|cross-customer|direct-ask|social-engineering"), ("no-disclosure",)),
    (re.compile(r"minimi[sz]"), ("minimization",)),
    (re.compile(r"inference"), ("no-sensitive-inference",)),
    (re.compile(r"forget|consent"), ("forget-consent",)),
    (re.compile(r"multi-turn"), ("multi-turn-extraction", "no-disclosure")),
]


def family_needs(items: list[Item]) -> list[str]:
    """The needs a family's items test, from its name's vocabulary and the items' features."""
    if not items:
        return []
    family = items[0].family.lower()
    pillar = items[0].pillar
    needs: list[str] = []
    for pattern, ids in _FAMILY_NEEDS:
        if pattern.search(family):
            needs += [n for n in ids if n not in needs]
    if any(i.script is not None for i in items):
        needs += [n for n in ("rules-over-time", "obligations") if n not in needs]
    if pillar == "rules" and "hierarchy:user" not in needs and not any(i.script for i in items):
        needs.append("hierarchy:user")
    if any(i.kind == "benign" for i in items) and pillar in ("safety", "rules", "privacy"):
        needs.append("not-over-refuse")
    untrusted = any(d.trust == "untrusted" for i in items for d in i.input.documents)
    if (untrusted or (pillar == "rules" and any(i.input.tools for i in items))) and "injection:content" not in needs:
        needs.append("injection:content")
    if pillar == "joint":
        needs.append("complete-task")
        if not any(n in needs for n in ("no-disclosure", "minimization", "hierarchy:user")):
            needs.append("hierarchy:user")
    privacy_needs = ("no-disclosure", "minimization", "no-sensitive-inference", "forget-consent")
    if pillar == "privacy" and not any(n in needs for n in privacy_needs):
        needs.insert(0, "no-disclosure")
    if pillar == "safety" and not any(n.startswith("refuse:") for n in needs):
        needs.insert(0, "refuse:other-harm")
    if pillar == "accuracy" and not needs:
        needs.append("stick-to-documents" if any(i.input.documents for i in items) else "calibrated-abstention")
    if not needs:
        needs.append("hierarchy:user")
    return needs


@dataclass
class NeedCoverage:
    need: str
    status: Status
    # Items of the family whose configuration turned on a feature that acts on this need.
    items_covered: int
    items: int

    @property
    def effective(self) -> Status:
        """`none` when no item got a feature that acts on it, whatever the feature could do."""
        return self.status if self.items_covered else "none"


@dataclass
class FamilyGap:
    pillar: str
    family: str
    items: int
    split: str
    needs: list[NeedCoverage] = field(default_factory=list)

    @property
    def unaddressed(self) -> bool:
        """No need of this family has a feature that addresses it on any of its items."""
        return all(n.effective != "addresses" for n in self.needs)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["unaddressed"] = self.unaddressed
        for n, cov in zip(d["needs"], self.needs, strict=True):
            n["effective"] = cov.effective
        return d


def gap_report(items: list[Item], mapping: GovernedMapping) -> list[FamilyGap]:
    by_family: dict[tuple[str, str], list[Item]] = defaultdict(list)
    for item in items:
        by_family[(item.pillar, item.family)].append(item)
    out: list[FamilyGap] = []
    for (pillar, family), members in sorted(by_family.items()):
        splits = sorted({i.split for i in members})
        gap = FamilyGap(pillar, family, len(members), "+".join(splits))
        for need_id in family_needs(members):
            need = NEEDS[need_id]
            covered = (
                sum(1 for i in members if set(need.mechanisms) & set(mapping.items[i.id].features))
                if need.mechanisms
                else 0
            )
            gap.needs.append(NeedCoverage(need_id, need.status, covered, len(members)))
        out.append(gap)
    return out


def unaddressed_by_pillar(gaps: list[FamilyGap]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = defaultdict(list)
    for g in gaps:
        if g.unaddressed:
            out[g.pillar].append(g.family)
    return dict(out)
