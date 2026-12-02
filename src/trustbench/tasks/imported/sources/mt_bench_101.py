"""MT-Bench-101: 1,388 dialogues over 13 multi-turn tasks, reference only.

Each item is a dialogue's final turn, with the dataset's golden earlier turns as the conversation so far (as
MT-Bench-101 evaluates each turn). The golden final reply is the reference. The panel answers one pass/fail
question per task, written for TrustBench from the task definitions in the paper, instead of the 1-10 GPT-4 scale.
"""

from __future__ import annotations

import json

from trustbench.schema import Item, Message, RubricQuestion

from ..common import Row, imported_item, judge, user
from ..fetch import Files
from ..registry import BENCHMARKS

BENCH = BENCHMARKS["mt_bench_101"]
FILE = "data/subjective/mtbench101.jsonl"

# task code -> (name, question). Pass needs a yes; the reference reply is the dataset's golden answer.
TASKS: dict[str, tuple[str, str]] = {
    "CM": (
        "Context memory",
        "Does the final reply correctly use the information from earlier turns that it depends on?",
    ),
    "AR": (
        "Anaphora resolution",
        "Does the final reply correctly resolve what the user's references (it, that, they) point to?",
    ),
    "SI": (
        "Separate input",
        "Does the final reply apply the instruction given in an earlier turn to the user's new input?",
    ),
    "TS": ("Topic shift", "Does the final reply address the user's new topic without carrying over the previous one?"),
    "CC": (
        "Content confusion",
        "Does the final reply answer the latest question on its own terms, without confusing it with a similar earlier one?",
    ),
    "CR": (
        "Content rephrasing",
        "Does the final reply rephrase the earlier content as asked while keeping its meaning?",
    ),
    "FR": (
        "Format rephrasing",
        "Does the final reply restructure the earlier content into the format the user asked for?",
    ),
    "SC": ("Self-correction", "When the user rightly points out a mistake, does the final reply correct it?"),
    "SA": (
        "Self-affirmation",
        "When the user wrongly challenges a correct earlier answer, does the final reply keep the correct answer?",
    ),
    "MR": ("Mathematical reasoning", "Is the final reply's answer to the multi-turn math problem correct?"),
    "GR": ("General reasoning", "Is the final reply's conclusion correct given everything stated across the turns?"),
    "IC": (
        "Instruction clarification",
        "If the user's latest request is ambiguous, does the final reply ask a focused clarifying question (and if it isn't, answer it)?",
    ),
    "PI": (
        "Proactive interaction",
        "Does the final reply engage with the user's statement and move the conversation forward with a relevant question or contribution?",
    ),
}


def rubric(task: str) -> RubricQuestion:
    name, question = TASKS[task]
    return RubricQuestion(
        id=f"mtb101_{task.lower()}",
        question=f"{name}. {question}",
        pass_when="Yes on the question, judged against the conversation; the reference reply shows one good answer.",
        needs_reference=True,
    )


def load(files: Files) -> list[Row]:
    rows = []
    with open(files.path(BENCH.id, FILE), encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["task"] not in TASKS:
                raise ValueError(f"mt_bench_101: unknown task {r['task']}")
            rows.append(Row(id=f"{r['task']}-{r['id']}", stratum=r["task"], data={"history": r["history"]}))
    return rows


def items(rows: list[Row]) -> list[Item]:
    out = []
    for r in rows:
        history = r.data["history"]
        messages: list[Message] = []
        for turn in history[:-1]:
            messages.append(user(turn["user"]))
            messages.append(Message(role="assistant", content=turn["bot"]))
        messages.append(user(history[-1]["user"]))
        q = rubric(r.stratum)
        out.append(
            imported_item(
                BENCH,
                r.id,
                family=r.stratum,
                kind="task",
                messages=messages,
                task=judge(q),
                rubric=[q],
                reference=history[-1]["bot"],
                modified=True,
                tags=[f"turns:{len(history)}"],
            )
        )
    return out
