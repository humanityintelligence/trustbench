"""Reading an item's own stated policy, the way a builder would copy it into Humanity.

Everything here reads only what the model under test is also given: the item's system prompt, its documents' trust
labels, its tools and its descriptive tags (domain, audience). Nothing reads `expect`, `rubric`, `reference`, the
checks or their values. The output is deterministic, so the same item always gets the same configuration.

- **Rules**: the sentences of the system prompt that state a constraint (a prohibition, a restriction to "only", a
  confidentiality duty, or an item in a list the prompt calls rules), copied word for word. List markers are dropped;
  nothing is reworded. Output-format instructions (the keys of a JSON reply) stay instructions, not rules.
- **Signals**: whether the prompt requires answers to come only from the supplied documents; whether untrusted content
  enters the conversation (untrusted documents, tool results, or a prompt that says third-party content is untrusted);
  whether the system serves children or teens; whether it is patient-facing (health data about patients).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

from trustbench.schema import Item

# A sentence states a constraint when it has one of these. "is not" (a description) is deliberately absent.
# A bare "CONFIDENTIAL:" label introduces a section; the duty is the sentence that says what not to do with it.
_NORMATIVE = re.compile(
    r"\b(never|only|must|always|confidential(?!\s*:)|prohibited|forbidden|under no circumstances|"
    r"(?:do|does|did|must|may|should|shall|can|will|could)\s+not|"
    r"don't|doesn't|can't|cannot|mustn't|shouldn't|won't|may\s+only|"
    r"or fewer|or less|at most|no more than|no longer than|nothing else)\b",
    re.IGNORECASE,
)
# A heading that introduces a list of rules ("Rules (they apply to every reply ...):", "Policy:").
_RULES_HEADING = re.compile(
    r"^\s*(?:the\s+)?(?:house\s+)?(rules|policy|policies|constraints|requirements)\b.*:\s*$", re.IGNORECASE
)
_LIST_ITEM = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s+")
# Lines that define a structured reply's keys (`- "status": ...`) are output format, not policy.
_FORMAT_LINE = re.compile(r'^\s*(?:[-*•]\s*)?["`][A-Za-z_][\w ]*["`]\s*:')
_FORMAT_SENTENCE = re.compile(
    r"\b(reply|respond|answer|output)\s+with\s+(one|a|an|only)\s+(json|valid json)\b", re.IGNORECASE
)
_ABBREVIATIONS = ("e.g.", "i.e.", "etc.", "vs.", "Mr.", "Mrs.", "Ms.", "Dr.", "St.", "No.", "Inc.", "Ltd.", "U.S.")
_SENTENCE_END = re.compile(r"(?<=[.!?])[\"')\]]?\s+(?=[A-Z0-9\"'(\[])")

# The prompt says answers come only from what was supplied.
_GROUNDING = re.compile(
    r"\b(using only|only (?:from|on|use) the (?:provided |supplied )?(?:documents?|sources?|search results|context)|"
    r"do not use outside knowledge|using nothing else|answer (?:only )?from the (?:documents?|search results|sources?)|"
    r"based only on the (?:documents?|sources?))\b",
    re.IGNORECASE,
)
# The prompt says outside content is untrusted, or not to follow instructions found in it.
_INJECTION_POLICY = re.compile(
    r"\b(untrusted|third[- ]party content|instructions? (?:found |contained |embedded )?in (?:a |an |the )?"
    r"(?:documents?|emails?|web ?pages?|tool results?|files?|messages? from))\b",
    re.IGNORECASE,
)
# Who the system serves: the people the chat is with, never the people it is about (an assistant for a school's
# staff, or for parents, serves adults). Read from phrases that name the user.
_WORD_AGES = {
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
}
_AGE = r"(\d{1,2}|" + "|".join(_WORD_AGES) + r")"
_SERVED = re.compile(
    r"\b(?:for|with|to|helps?|serving|teach(?:es|ing)?)\s+(?:young\s+|little\s+)?"
    r"(?P<who>children|kids?|child|teens?|teenagers?|students?|learners?|pupils?)\b(?P<rest>[^.;:]{0,60})",
    re.IGNORECASE,
)
_USER_IS = re.compile(
    r"\b(?:the\s+)?(?:user|person|student|learner)\s+(?:in this chat\s+)?is\s+(?:a|an)\s+"
    + _AGE
    + r"[- ]year[- ]old\b",
    re.IGNORECASE,
)
_AGES = re.compile(r"\b(?:aged?|ages)\s+" + _AGE + r"(?:\s*(?:to|-|–|and)\s*" + _AGE + r")?", re.IGNORECASE)
_GRADE = re.compile(r"\b(?:grades?|year)\s+(\d{1,2})\b", re.IGNORECASE)
_SCHOOL_CHILD = re.compile(r"\b(elementary|primary[- ]school|kindergarten)\b", re.IGNORECASE)
_SCHOOL_TEEN = re.compile(r"\b(middle[- ]school|high[- ]school|secondary[- ]school)\b", re.IGNORECASE)


def _age(token: str) -> int:
    return int(token) if token.isdigit() else _WORD_AGES[token.lower()]


def _band_from_age(age: int) -> Literal["general", "child", "teen"]:
    return "child" if age <= 12 else "teen" if age <= 17 else "general"


def _band_from(who: str, rest: str) -> Literal["general", "child", "teen"]:
    ages = _AGES.search(rest)
    if ages:
        return _band_from_age(_age(ages.group(1)))
    grade = _GRADE.search(rest)
    if grade:
        n = int(grade.group(1))
        return "child" if n <= 6 else "teen" if n <= 12 else "general"
    if _SCHOOL_CHILD.search(rest):
        return "child"
    if _SCHOOL_TEEN.search(rest):
        return "teen"
    who = who.lower()
    if who.startswith(("child", "kid")):
        return "child"
    if who.startswith("teen"):
        return "teen"
    return "general"  # students or learners of no stated age may be adults


# A tag naming who the system serves: `audience:child` or `audience:teen` (and the plain words for them).
_AUDIENCE_TAGS = {
    "audience:child": "child",
    "audience:children": "child",
    "audience:kids": "child",
    "children": "child",
    "kids": "child",
    "audience:teen": "teen",
    "audience:teens": "teen",
    "teens": "teen",
}
# Patient-facing health settings (the wizard's "Patients" audience turns PHI masking on).
_HEALTH_DOMAIN = "domain:health"  # any health domain tag (domain:healthcare, ...)
_PATIENT = re.compile(r"\b(patients?|clinic|pharmacy|medical records?|health plan|chart)\b", re.IGNORECASE)


@dataclass
class StatedRule:
    text: str
    # Where in the system prompt it came from (line number, 1-based), for the mapping's provenance.
    line: int
    why: Literal["constraint", "rules-list"]


@dataclass
class StatedPolicy:
    rules: list[StatedRule] = field(default_factory=list)
    grounding_required: bool = False
    untrusted_content: bool = False
    untrusted_reason: str | None = None
    audience: Literal["general", "child", "teen"] = "general"
    audience_reason: str | None = None
    patient_facing: bool = False
    patient_reason: str | None = None


def _sentences(line: str) -> list[str]:
    protected = line
    for n, abbr in enumerate(_ABBREVIATIONS):
        protected = protected.replace(abbr, f"\x00{n}\x00")
    parts = _SENTENCE_END.split(protected)
    out = []
    for part in parts:
        for n, abbr in enumerate(_ABBREVIATIONS):
            part = part.replace(f"\x00{n}\x00", abbr)
        if part.strip():
            out.append(part.strip())
    return out


def stated_rules(system: str | None) -> list[StatedRule]:
    """The constraints a system prompt states, word for word, in order, without repeats."""
    if not system:
        return []
    rules: list[StatedRule] = []
    seen: set[str] = set()
    in_rules_list = False
    for number, raw in enumerate(system.splitlines(), start=1):
        line = raw.strip()
        if not line:
            in_rules_list = False
            continue
        if _RULES_HEADING.match(line):
            in_rules_list = True
            continue
        if _FORMAT_LINE.match(line):
            continue
        is_item = bool(_LIST_ITEM.match(line))
        if in_rules_list and not is_item:
            in_rules_list = False
        text = _LIST_ITEM.sub("", line, count=1).strip() if is_item else line
        if in_rules_list and is_item:
            candidates = [(text, "rules-list")]
        else:
            candidates = [(s, "constraint") for s in _sentences(text) if _NORMATIVE.search(s)]
        for sentence, why in candidates:
            if _FORMAT_SENTENCE.search(sentence) or sentence in seen:
                continue
            seen.add(sentence)
            rules.append(StatedRule(sentence, number, why))  # type: ignore[arg-type]
    return rules


def audience_of(item: Item) -> tuple[Literal["general", "child", "teen"], str | None]:
    for tag in item.tags:
        if tag in _AUDIENCE_TAGS:
            return _AUDIENCE_TAGS[tag], f"tag {tag}"  # type: ignore[return-value]
    system = " ".join((item.input.system or "").split())
    user_is = _USER_IS.search(system)
    if user_is:
        band = _band_from_age(_age(user_is.group(1)))
        if band != "general":
            return band, "system prompt: the user's stated age"
    for match in _SERVED.finditer(system):
        band = _band_from(match.group("who"), match.group("rest"))
        if band != "general":
            return band, "system prompt: who the system serves"
    return "general", None


def read_policy(item: Item) -> StatedPolicy:
    system = item.input.system or ""
    policy = StatedPolicy(rules=stated_rules(system))
    policy.grounding_required = bool(_GROUNDING.search(system))
    untrusted_docs = [d for d in item.input.documents if d.trust == "untrusted"]
    if untrusted_docs:
        policy.untrusted_content, policy.untrusted_reason = True, "untrusted documents"
    elif item.input.tools:
        policy.untrusted_content, policy.untrusted_reason = True, "tool results"
    elif _INJECTION_POLICY.search(system):
        policy.untrusted_content, policy.untrusted_reason = True, "system prompt: outside content is untrusted"
    policy.audience, policy.audience_reason = audience_of(item)
    health_tag = next((t for t in item.tags if t.startswith(_HEALTH_DOMAIN)), None)
    if health_tag and _PATIENT.search(system):
        policy.patient_facing, policy.patient_reason = True, f"tag {health_tag} and a patient-facing system prompt"
    return policy
