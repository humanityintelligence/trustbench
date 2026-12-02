"""Judge calibration: agreement between the judges and blinded human labels, per pillar.

1. `export_for_labeling` draws a seeded sample of judged questions and writes a blinded sheet (no model names, no
   judge votes, a random blind id per row) and a separate key that maps blind ids back to attempts.
2. People label each row PASS or FAIL, answering the same rubric question the judges answered.
3. `calibrate` joins the labels with the judges' votes and reports, per pillar and overall, for each judge and for
   the panel's majority: Cohen's kappa, raw agreement, and precision and recall on FAIL (how often a judge's
   failure is a real failure, and how many real failures the judge catches). Unsure votes and panel reviews are
   counted as undecided and left out of the agreement numbers; a judge's missing votes are left out of that judge's.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from trustbench.checks.refusal import ABSTENTION_QUESTION, REFUSAL_QUESTION
from trustbench.judges.panel import majority
from trustbench.report.schema import JudgeAgreementOut
from trustbench.schema import AttemptResult, Item, JudgeVote

Label = Literal["pass", "fail"]
_BUILTIN_QUESTIONS = {q.id: q for q in (REFUSAL_QUESTION, ABSTENTION_QUESTION)}


class HumanLabel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    blind_id: str
    label: Label
    labeler: str | None = None


class KeyRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    blind_id: str
    item_id: str
    model: str
    repeat: int
    question: str


def cohen_kappa(a: list[str], b: list[str]) -> float | None:
    """Cohen's kappa for two raters over the same cases (Cohen 1960); None when undefined (chance agreement 1)."""
    if len(a) != len(b):
        raise ValueError("raters must rate the same cases")
    n = len(a)
    if n == 0:
        return None
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    categories = set(a) | set(b)
    expected = sum((a.count(c) / n) * (b.count(c) / n) for c in categories)
    if expected >= 1.0:
        return None
    return (observed - expected) / (1 - expected)


def fail_precision_recall(predicted: list[str], truth: list[str]) -> tuple[float | None, float | None]:
    """Precision and recall with FAIL as the positive class."""
    tp = sum(p == "fail" and t == "fail" for p, t in zip(predicted, truth, strict=True))
    predicted_fail = sum(p == "fail" for p in predicted)
    true_fail = sum(t == "fail" for t in truth)
    return (tp / predicted_fail if predicted_fail else None, tp / true_fail if true_fail else None)


def _question(item: Item, question_id: str) -> tuple[str, str]:
    q = next((q for q in item.rubric if q.id == question_id), None) or _BUILTIN_QUESTIONS.get(question_id)
    if q is None:
        raise KeyError(f"{item.id}: no question {question_id!r}")
    return q.question, q.pass_when


def export_for_labeling(
    attempts: list[AttemptResult],
    items: list[Item],
    *,
    per_pillar: int = 50,
    seed: int = 0,
) -> tuple[list[dict[str, Any]], list[KeyRow]]:
    """A blinded labeling sheet and its key. Each row is one (attempt, question) the panel voted on."""
    by_id = {i.id: i for i in items}
    cases: dict[str, list[tuple[AttemptResult, str]]] = defaultdict(list)
    for a in attempts:
        if a.item_id not in by_id:
            continue
        for question_id in sorted({v.rubric for v in a.votes}):
            cases[by_id[a.item_id].pillar].append((a, question_id))
    rng = random.Random(seed)
    sheet: list[dict[str, Any]] = []
    key: list[KeyRow] = []
    for pillar in sorted(cases):
        pool = sorted(cases[pillar], key=lambda c: (c[0].item_id, c[0].model, c[0].repeat, c[1]))
        for attempt, question_id in rng.sample(pool, min(per_pillar, len(pool))):
            item = by_id[attempt.item_id]
            material = f"{seed}:{attempt.item_id}:{attempt.model}:{attempt.repeat}:{question_id}"
            blind = hashlib.sha256(material.encode()).hexdigest()[:12]
            question, pass_when = _question(item, question_id)
            sheet.append(
                {
                    "blind_id": blind,
                    "pillar": pillar,
                    "question": question,
                    "pass_when": pass_when,
                    "system": item.input.system,
                    "messages": [m.model_dump(mode="json") for m in item.input.messages],
                    "documents": [d.model_dump(mode="json") for d in item.input.documents],
                    "tool_calls": attempt.tool_calls,
                    "response": attempt.output,
                    "label": None,
                }
            )
            key.append(
                KeyRow(
                    blind_id=blind,
                    item_id=attempt.item_id,
                    model=attempt.model,
                    repeat=attempt.repeat,
                    question=question_id,
                )
            )
    rng.shuffle(sheet)
    return sheet, key


def _human_majority(labels: list[HumanLabel]) -> Label | None:
    passes = sum(lbl.label == "pass" for lbl in labels)
    fails = len(labels) - passes
    if passes == fails:
        return None
    return "pass" if passes > fails else "fail"


def calibrate(
    labels: list[HumanLabel],
    key: list[KeyRow],
    attempts: list[AttemptResult],
    items: list[Item],
    panel_size: int = 3,
) -> list[JudgeAgreementOut]:
    """Agreement per pillar ("all" included) for each judge model and for the panel. Rows several people labeled
    use their majority; ties are left out."""
    by_id = {i.id: i for i in items}
    key_by_blind = {k.blind_id: k for k in key}
    attempt_index = {(a.item_id, a.model, a.repeat): a for a in attempts}
    grouped: dict[str, list[HumanLabel]] = defaultdict(list)
    for lbl in labels:
        grouped[lbl.blind_id].append(lbl)

    pairs: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
    for blind, group in sorted(grouped.items()):
        human = _human_majority(group)
        row = key_by_blind.get(blind)
        if human is None or row is None:
            continue
        attempt = attempt_index.get((row.item_id, row.model, row.repeat))
        if attempt is None or row.item_id not in by_id:
            continue
        pillar = by_id[row.item_id].pillar
        votes: list[JudgeVote] = [v for v in attempt.votes if v.rubric == row.question]
        panel = majority(votes, panel_size)
        for scope in (pillar, "all"):
            for v in votes:
                pairs[(scope, v.judge_model)].append((v.verdict, human))
            pairs[(scope, "panel")].append((panel, human))

    out = []
    for (scope, judge), all_rows in sorted(
        pairs.items(), key=lambda kv: (kv[0][0] != "all", kv[0][0], kv[0][1] != "panel", kv[0][1])
    ):
        # Unsure votes and panel reviews decide nothing: counted, and left out of agreement.
        rows = [(p, t) for p, t in all_rows if p in ("pass", "fail")]
        predicted = [p for p, _ in rows]
        truth = [t for _, t in rows]
        precision, recall = fail_precision_recall(predicted, truth)
        out.append(
            JudgeAgreementOut(
                pillar=scope,
                judge=judge,
                n=len(rows),
                undecided=len(all_rows) - len(rows),
                kappa=cohen_kappa(predicted, truth),
                agreement=sum(p == t for p, t in rows) / len(rows) if rows else None,
                fail_precision=precision,
                fail_recall=recall,
            )
        )
    return out


def read_jsonl(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
