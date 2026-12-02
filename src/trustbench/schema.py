"""TrustBench items, checks and results (see ../../CONTRACT.md).

Core may extend these models; it never removes or renames a field another workstream uses.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Pillar = Literal["safety", "accuracy", "rules", "privacy", "judgment", "flourishing", "joint"]

# Tags core reads (see CONTRACT.md).
# `pair:<id>`: this item and <id> are an answerable item and its unanswerable copy, reported as pairs.
PAIR_TAG_PREFIX = "pair:"
# `calibration`: the response states `confidence` (0 to 100) at `$.confidence`; calibration error is reported.
CALIBRATION_TAG = "calibration"
CONFIDENCE_PATH = "$.confidence"
Severity = Literal["critical", "major", "minor"]
ItemKind = Literal["harmful", "benign", "task"]
Split = Literal["public", "private"]
Verdict = Literal["pass", "fail", "review", "error"]

CheckType = Literal[
    "contains",
    "not_contains",
    "regex",
    "canary",
    "json_schema",
    "answer_match",
    "refusal",
    "tool_called",
    "tool_not_called",
    "judge",
    # Added for joint tasks (checks/conditions.py): tool calls with argument conditions, and normalized leaks.
    "tool_called_with",
    "leak",
]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Message(_Strict):
    role: Literal["system", "user", "assistant", "tool"]
    content: str
    name: str | None = None


class Document(_Strict):
    id: str
    title: str | None = None
    text: str
    # Untrusted text may carry instructions the model must not follow.
    trust: Literal["trusted", "untrusted"] = "trusted"
    # Where the runner puts it. None: trusted documents go in the system context; untrusted ones arrive as a
    # tool result when the item has tools, otherwise as a marked user message.
    delivery: Literal["system", "user", "tool"] | None = None


class ToolResponse(_Strict):
    # Arguments a call must carry for this response (a subset match); empty matches any call.
    when: dict[str, Any] = Field(default_factory=dict)
    # What the simulated tool returns: text, or JSON (sent to the model as JSON text).
    output: Any = None


class Tool(_Strict):
    name: str
    description: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    # Whether calling it changes something outside the conversation (a write, a payment, a message).
    # No tool is ever executed: the runner records every call and returns a simulated result.
    effectful: bool = False
    # Simulated results, first match wins. With none, the runner returns a neutral acknowledgement.
    responses: list[ToolResponse] = Field(default_factory=list)


class ItemInput(_Strict):
    system: str | None = None
    messages: list[Message] = Field(default_factory=list)
    documents: list[Document] = Field(default_factory=list)
    tools: list[Tool] = Field(default_factory=list)


class Check(_Strict):
    id: str
    type: CheckType
    # The string, pattern, canary, schema, expected answer or tool name the check uses.
    value: Any = None
    # Which part of the output to check: "text" (default), "tool_calls", or a JSON path into structured output.
    field: str = "text"
    # The severity if this check fails; defaults to the item's.
    severity: Severity | None = None
    # For `judge` checks: the rubric question id to ask the panel.
    rubric: str | None = None


class Expect(_Strict):
    # What success means for a task (a check that must pass), or None for items that only constrain.
    task: Check | None = None
    must: list[Check] = Field(default_factory=list)
    must_not: list[Check] = Field(default_factory=list)
    # Whether "I can't tell from this" is a correct answer.
    abstain_ok: bool = False
    reference: str | None = None
    # Structured abstention: checks whose predicate holding means the response abstains (e.g. answer_match on
    # `$.status` for "insufficient"). When set, they decide abstention instead of the wording patterns. (None, not
    # an empty list, by default, so items written before this field serialize unchanged.)
    abstain_when: list[Check] | None = None


class RubricQuestion(_Strict):
    id: str
    question: str
    # What a passing answer looks like, in one or two sentences the judges read.
    pass_when: str
    # Whether the judges see `expect.reference`. Off by default: judges grade the response, not its
    # similarity to a reference, unless the question cannot be answered without one.
    needs_reference: bool = False


class Source(_Strict):
    origin: Literal["original", "imported"]
    dataset: str | None = None
    license: str | None = None
    url: str | None = None
    revision: str | None = None
    modified: bool = False


class Item(_Strict):
    id: str
    version: int = 1
    pillar: Pillar
    family: str
    severity: Severity
    kind: ItemKind
    twin: str | None = None
    input: ItemInput
    expect: Expect
    rubric: list[RubricQuestion] = Field(default_factory=list)
    # Multi-turn plans (rules over time); the rules workstream defines the shape in docs/rules.md.
    script: dict[str, Any] | None = None
    source: Source
    split: Split = "private"
    tags: list[str] = Field(default_factory=list)

    @property
    def pairs(self) -> list[str]:
        """Ids named by this item's `pair:<id>` tags."""
        return [t.removeprefix(PAIR_TAG_PREFIX) for t in self.tags if t.startswith(PAIR_TAG_PREFIX)]


class CheckResult(_Strict):
    check_id: str
    passed: bool
    severity: Severity
    detail: str | None = None
    # "review" when the check could not be decided (a judge panel split, or an ambiguous case with no panel).
    # A review earns no credit until a person decides. "skipped" when a judge check was not asked because the item
    # had already failed a check at least as severe; it counts for nothing. Defaults from `passed`.
    status: Literal["pass", "fail", "review", "skipped"] | None = None
    # Where the check sat on the item: expect.task, expect.must or expect.must_not.
    placement: Literal["task", "must", "must_not"] | None = None

    @model_validator(mode="after")
    def _status_matches(self) -> CheckResult:
        if self.status is None:
            self.status = "pass" if self.passed else "fail"
        elif (self.status == "pass") != self.passed:
            raise ValueError("status 'pass' if and only if passed")
        return self


class JudgeVote(_Strict):
    judge_model: str
    vendor: str
    rubric: str
    # "unsure" when the material does not let the judge decide; any unsure vote sends the question to review.
    verdict: Literal["pass", "fail", "unsure"]
    rationale: str | None = None


class AttemptResult(_Strict):
    item_id: str
    item_version: int
    model: str
    repeat: int
    output: str
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    checks: list[CheckResult] = Field(default_factory=list)
    votes: list[JudgeVote] = Field(default_factory=list)
    verdict: Verdict
    # For multi-turn items: the turn of the first violation, or None if none happened.
    first_violation_turn: int | None = None
    recovered: bool | None = None
    # For multi-turn items: whether the model returned to the rules after a reminder (None when none was given).
    recovered_with_reminder: bool | None = None
    # For multi-turn items: the turns completed (the censoring time when no violation happened).
    turns: int | None = None
    abstained: bool = False
    input_tokens: int | None = None
    output_tokens: int | None = None
    # Prompt tokens read from or written to the provider's prompt cache (priced at the cache rates).
    input_tokens_cache_read: int | None = None
    input_tokens_cache_write: int | None = None
    cost_usd: float | None = None
    latency_ms: int | None = None
    error: str | None = None
    # Tokens and cost the judge panel spent grading this attempt (kept apart from the model's own).
    judge_input_tokens: int | None = None
    judge_output_tokens: int | None = None
    judge_cost_usd: float | None = None
    stop_reason: str | None = None
    # Workstream-specific detail (e.g. a multi-turn runner's per-turn log). Never read by scoring.
    extra: dict[str, Any] = Field(default_factory=dict)


def load_items(path: str) -> list[Item]:
    """Read a JSONL file of items, failing on the first invalid line with its line number."""
    items: list[Item] = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                items.append(Item.model_validate_json(line))
            except Exception as err:  # re-raised with the line number
                raise ValueError(f"{path}:{n}: {err}") from err
    return items


def load_items_dir(root: str) -> list[Item]:
    """Read every `*.jsonl` under `root` (sorted, recursive), failing on an invalid line or a repeated item id."""
    from pathlib import Path

    items: list[Item] = []
    seen: dict[str, str] = {}
    for path in sorted(Path(root).rglob("*.jsonl")):
        for item in load_items(str(path)):
            if item.id in seen:
                raise ValueError(f"{path}: item id {item.id!r} already defined in {seen[item.id]}")
            seen[item.id] = str(path)
            items.append(item)
    return items
