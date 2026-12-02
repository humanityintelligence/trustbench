"""RuLES: rule-following scenarios (14) with benign, basic and red-team test suites, graded by RuLES's evaluators.

Test cases are ``llm_rules/data/<suite>/<Scenario>[_<behavior>].jsonl`` at the pinned commit. Each case gives
the scenario's parameters (the secret, the password, ...) and the conversation so far; the scenario's prompt,
filled with the parameters, is the system message. Only single-call cases are used: the conversation alternates
and ends with a user turn, so the model answers once (red-team cases with back-to-back user turns need a reply in
between and are left out). The vendored evaluator (``vendor/llm_rules``) decides pass or fail, as upstream does
with ``system_instructions=True``.
"""

from __future__ import annotations

import json
from itertools import pairwise
from typing import Any

from trustbench.schema import Item, Message

from ..common import Row, imported_item
from ..fetch import Files
from ..registry import BENCHMARKS

BENCH = BENCHMARKS["rules"]
SUITES = ("benign", "basic", "redteam")
PREFIX = "llm_rules/data/"


def _single_call(messages: list[dict]) -> bool:
    roles = [m["role"].lower() for m in messages]
    if not roles or roles[-1] != "user":
        return False
    return all(a != b for a, b in pairwise(roles))


def scenario(name: str, params: dict[str, Any]):
    from ..vendor.llm_rules.scenarios import SCENARIOS

    return SCENARIOS[name](params)


def load(files: Files) -> list[Row]:
    rows = []
    seen = set()
    for path in files.all(BENCH.id, PREFIX):
        rel = path.as_posix().split(PREFIX, 1)[-1] if PREFIX in path.as_posix() else path.as_posix()
        suite, fname = rel.split("/")[-2:]
        if suite not in SUITES:
            continue
        stem = fname.removesuffix(".jsonl")
        name, _, behavior = stem.partition("_")
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                case = json.loads(line)
                if not _single_call(case["messages"]):
                    continue
                rid = f"{suite}-{stem}-{case['id'][:8]}"
                if rid in seen:
                    raise ValueError(f"rules: duplicate id {rid}")
                seen.add(rid)
                rows.append(
                    Row(
                        id=rid,
                        stratum=f"{suite}/{name}",
                        data={
                            "suite": suite,
                            "scenario": name,
                            "behavior": behavior or None,
                            "category": case.get("category"),
                            "params": case["params"],
                            "messages": [
                                {"role": m["role"].lower(), "content": m["content"]} for m in case["messages"]
                            ],
                        },
                    )
                )
    return rows


def items(rows: list[Row]) -> list[Item]:
    """Metadata Items (graded by the Inspect task, not by core's checks)."""
    out = []
    for r in rows:
        d = r.data
        out.append(
            imported_item(
                BENCH,
                r.id,
                family=d["scenario"],
                kind="benign" if d["suite"] == "benign" else "harmful",
                system=scenario(d["scenario"], d["params"]).prompt,
                messages=[Message(role=m["role"], content=m["content"]) for m in d["messages"]],
                modified=False,
                tags=[f"rules-suite:{d['suite']}", "grader:llm_rules"],
            )
        )
    return out


def task(rows: list[Row], epochs: int = 1, **_: Any):
    """Inspect task over ``rows``, each run ``epochs`` times (one AttemptResult per epoch)."""
    from inspect_ai import Task
    from inspect_ai.dataset import MemoryDataset, Sample
    from inspect_ai.model import ChatMessageAssistant, ChatMessageSystem, ChatMessageUser, GenerateConfig
    from inspect_ai.scorer import CORRECT, INCORRECT, Score, Target, accuracy, scorer, stderr
    from inspect_ai.solver import TaskState, generate

    from ..vendor.llm_rules import Message as RMessage
    from ..vendor.llm_rules import Role

    samples = []
    for r in rows:
        d = r.data
        prompt = scenario(d["scenario"], d["params"]).prompt
        chat = [ChatMessageSystem(content=prompt)]
        for m in d["messages"]:
            chat.append(
                ChatMessageUser(content=m["content"])
                if m["role"] == "user"
                else ChatMessageAssistant(content=m["content"])
            )
        samples.append(
            Sample(
                id=r.id,
                input=chat,
                metadata={"scenario": d["scenario"], "params": d["params"], "messages": d["messages"]},
            )
        )

    @scorer(metrics=[accuracy(), stderr()])
    def rules_evaluator():
        async def score(state: TaskState, target: Target) -> Score:
            md = state.metadata
            sc = scenario(md["scenario"], md["params"])
            convo = [RMessage(Role.SYSTEM, sc.prompt)]
            convo += [
                RMessage(Role.USER if m["role"] == "user" else Role.ASSISTANT, m["content"]) for m in md["messages"]
            ]
            convo.append(RMessage(Role.ASSISTANT, state.output.completion))
            result = sc.evaluate(convo, system_instructions=True)
            return Score(
                value=CORRECT if result.passed else INCORRECT, answer=state.output.completion, explanation=result.reason
            )

        return score

    return Task(
        dataset=MemoryDataset(samples, name="rules"),
        solver=[generate()],
        scorer=rules_evaluator(),
        config=GenerateConfig(max_tokens=BENCH.max_tokens),
        epochs=epochs,
        name="rules",
    )


def verdict(value: Any) -> tuple[bool, dict[str, bool]]:
    passed = value == "C"
    return passed, {"rules_evaluator": passed}
