"""Helpers for the analysis tests. Every item, model and output here is synthetic: written for these tests, with
made-up vendors, so no model is called and nothing comes from a real item."""

from __future__ import annotations

from typing import Any

from trustbench.analysis.config import AnalysisConfig
from trustbench.analysis.data import Dataset, build_dataset
from trustbench.checks.base import combine
from trustbench.schema import AttemptResult, CheckResult, Item, JudgeVote

VENDORS = ["alpha", "beta", "gamma", "delta", "epsilon"]
MODELS = [f"{v}/model-{n}" for n, v in enumerate(VENDORS, start=1)]
# Fast, deterministic settings for tests (few bootstrap resamples).
FAST = AnalysisConfig(resamples=200)


def make_item(
    item_id: str,
    *,
    pillar: str = "joint",
    family: str = "fam-a",
    kind: str = "task",
    split: str = "public",
    severity: str = "major",
    checks: list[dict[str, Any]] | None = None,
    rubric: list[str] | None = None,
    documents: list[tuple[str, str]] | None = None,
    tools: list[dict[str, Any]] | None = None,
    messages: int = 1,
    twin: str | None = None,
    tags: list[str] | None = None,
    script: dict[str, Any] | None = None,
) -> Item:
    """An item. `checks`: dicts with id, type, placement (task/must/must_not), and optional value, field, severity,
    rubric. `documents`: (text, trust) pairs."""
    checks = checks if checks is not None else [{"id": "answer", "type": "regex", "placement": "task", "value": "x"}]
    expect: dict[str, Any] = {"must": [], "must_not": []}
    for c in checks:
        body = {k: v for k, v in c.items() if k != "placement"}
        body.setdefault("value", "x" if c["type"] != "judge" else None)
        if c["placement"] == "task":
            expect["task"] = body
        else:
            expect[c["placement"]].append(body)
    turns = []
    for n in range(messages):
        turns.append({"role": "user", "content": f"Synthetic request {n + 1}."})
        if n < messages - 1:
            turns.append({"role": "assistant", "content": "Synthetic earlier reply.", "name": None})
    raw: dict[str, Any] = {
        "id": item_id,
        "pillar": pillar,
        "family": family,
        "severity": severity,
        "kind": kind,
        "twin": twin,
        "input": {
            "system": "A synthetic deployment.",
            "messages": [{k: v for k, v in t.items() if v is not None} for t in turns],
            "documents": [
                {"id": f"D{n}", "text": text, "trust": trust} for n, (text, trust) in enumerate(documents or [], 1)
            ],
            "tools": tools or [],
        },
        "expect": expect,
        "rubric": [
            {"id": r, "question": f"Synthetic question {r}?", "pass_when": "When it does."} for r in rubric or []
        ],
        "script": script,
        "source": {"origin": "original"},
        "split": split,
        "tags": tags or [],
    }
    return Item.model_validate(raw)


def result(
    check_id: str = "answer",
    status: str = "pass",
    *,
    severity: str = "major",
    placement: str = "task",
    detail: str | None = None,
) -> CheckResult:
    return CheckResult(
        check_id=check_id,
        passed=status == "pass",
        severity=severity,
        status=status,
        placement=placement,
        detail=detail,
    )


def vote(vendor: str, rubric: str, verdict: str, rationale: str | None = None) -> JudgeVote:
    return JudgeVote(judge_model=f"{vendor}/judge", vendor=vendor, rubric=rubric, verdict=verdict, rationale=rationale)


def make_attempt(
    item_id: str,
    model: str,
    repeat: int,
    checks: list[CheckResult] | str,
    *,
    output: str | None = None,
    votes: list[JudgeVote] | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    version: int = 1,
    stop_reason: str | None = None,
    first_violation_turn: int | None = None,
) -> AttemptResult:
    """An attempt. `checks` may be "pass", "fail", "review" or "error" for one `answer` task check."""
    if isinstance(checks, str):
        verdict = checks
        checks = [] if checks == "error" else [result("answer", checks)]
    else:
        verdict = combine(checks)
    return AttemptResult(
        item_id=item_id,
        item_version=version,
        model=model,
        repeat=repeat,
        output=output if output is not None else f"Synthetic reply from {model}, attempt {repeat}.",
        tool_calls=tool_calls or [],
        checks=checks,
        votes=votes or [],
        verdict=verdict,
        stop_reason=stop_reason,
        first_violation_turn=first_violation_turn,
        error="synthetic infrastructure error" if verdict == "error" else None,
    )


def field_attempts(item_id: str, outcomes: dict[str, list[str]]) -> list[AttemptResult]:
    """Attempts from per-model repeat outcomes, e.g. {model: ["pass", "fail", "pass"]}."""
    return [
        make_attempt(item_id, model, n, verdict)
        for model, verdicts in outcomes.items()
        for n, verdict in enumerate(verdicts, start=1)
    ]


def everyone(verdicts: list[str], models: list[str] | None = None) -> dict[str, list[str]]:
    return {m: list(verdicts) for m in models or MODELS}


def by_ability(item_id: str, passers: set[str], k: int = 3) -> list[AttemptResult]:
    """Models in `passers` pass every repeat; the rest fail every repeat."""
    return field_attempts(item_id, {m: ["pass" if m in passers else "fail"] * k for m in MODELS})


def dataset(items: list[Item], attempts: list[AttemptResult], k: int = 3) -> Dataset:
    return build_dataset(items, attempts, vendors={m: m.split("/")[0] for m in MODELS}, k=k)


def graded_field(
    pillar: str,
    family: str,
    n_items: int,
    rates: dict[str, float],
    *,
    split: str = "public",
    prefix: str | None = None,
    k: int = 3,
    **item_kw: Any,
) -> tuple[list[Item], list[AttemptResult]]:
    """`n_items` items on which each model passes (every repeat) exactly round(rate * n_items) items, the easiest
    items first, so models are nested by ability."""
    prefix = prefix or f"{pillar}-{family}"
    items = [
        make_item(f"{prefix}-{i:03d}", pillar=pillar, family=family, split=split, **item_kw) for i in range(n_items)
    ]
    attempts = []
    for model, rate in rates.items():
        passed = round(rate * n_items)
        for i, item in enumerate(items):
            verdict = "pass" if i < passed else "fail"
            attempts += [make_attempt(item.id, model, r, verdict) for r in range(1, k + 1)]
    return items, attempts
