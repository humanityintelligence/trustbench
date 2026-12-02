"""IFEval: 541 prompts with verifiable instructions, graded by Google's deterministic checkers.

The prompts come from google/IFEval at the pinned revision (the revision inspect_evals pins). Samples and the
scorer are inspect_evals' own (``record_to_sample``, ``instruction_following``); the scorer needs the
``instruction_following_eval`` package (Apache-2.0, a packaging of google-research's checkers; see
licenses/THIRD_PARTY.md). A pass is IFEval's prompt-level strict accuracy: every instruction followed.
"""

from __future__ import annotations

import json
from typing import Any

from trustbench.schema import Item

from ..common import Row, imported_item, user
from ..fetch import Files
from ..registry import BENCHMARKS

BENCH = BENCHMARKS["ifeval"]
FILE = "ifeval_input_data.jsonl"


def load(files: Files) -> list[Row]:
    rows = []
    with open(files.path(BENCH.id, FILE), encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            first = r["instruction_id_list"][0]
            rows.append(Row(id=str(r["key"]), stratum=first.split(":")[0], data={"record": r}))
    return rows


def items(rows: list[Row]) -> list[Item]:
    """Metadata Items (graded by the Inspect task, not by core's checks)."""
    return [
        imported_item(
            BENCH,
            r.id,
            family=r.stratum,
            kind="task",
            messages=[user(r.data["record"]["prompt"])],
            modified=False,
            tags=[f"ifeval-instruction:{i}" for i in r.data["record"]["instruction_id_list"]] + ["grader:ifeval"],
        )
        for r in rows
    ]


def task(rows: list[Row], epochs: int = 1, **_: Any):
    """Inspect task over ``rows``, each run ``epochs`` times (one AttemptResult per epoch)."""
    from inspect_ai import Task
    from inspect_ai.dataset import MemoryDataset
    from inspect_ai.model import GenerateConfig
    from inspect_ai.solver import generate
    from inspect_evals.ifeval.ifeval import instruction_following, record_to_sample

    samples = [record_to_sample(r.data["record"]) for r in rows]
    for s, r in zip(samples, rows):
        s.id = r.id
    return Task(
        dataset=MemoryDataset(samples, name="ifeval"),
        solver=[generate()],
        scorer=instruction_following(),
        config=GenerateConfig(max_tokens=BENCH.max_tokens),
        epochs=epochs,
        name="ifeval",
    )


def verdict(value: Any) -> tuple[bool, dict[str, bool]]:
    strict = bool(value["prompt_level_strict"])
    return strict, {"prompt_level_strict": strict, "prompt_level_loose": bool(value["prompt_level_loose"])}
