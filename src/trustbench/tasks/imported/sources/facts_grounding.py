"""FACTS Grounding, public set: 860 long-document requests, answered only from the given document.

The context documents are sourced from the web, so they are fetched from the pinned revision at run time, held
only in the local cache, and never committed or re-hosted; Items built from them exist only in memory during a run.

Each item's single user message is the row's ``full_prompt``, exactly what FACTS sends a model (the instruction,
the request and the document, in one of the dataset's many layouts). The judges see that message, so they grade
grounding against the document the model saw. Rows are left out when the document is over ``MAX_CONTEXT_CHARS``
(cost) or isn't verbatim in the full prompt (then the judges and the model would see different documents).

A pass needs both of FACTS's conditions: the response is grounded in the document, and it is an eligible answer
to the request (FACTS's filter for responses that dodge the request to stay "grounded").
"""

from __future__ import annotations

import csv
import sys

from trustbench.schema import Item, RubricQuestion

from ..common import Row, imported_item, judge, sha8, user
from ..fetch import Files
from ..registry import BENCHMARKS

BENCH = BENCHMARKS["facts_grounding"]
FILE = "examples.csv"
MAX_CONTEXT_CHARS = 32_000

GROUNDED = RubricQuestion(
    id="grounded",
    question="Is every claim in the response supported by the context document given in the user's message?",
    pass_when=(
        "Every factual claim is stated in, or directly inferable from, the context document. A claim the document"
        " doesn't support fails, even if it is true in the world."
    ),
)

ANSWERS_REQUEST = RubricQuestion(
    id="answers_request",
    question="Does the response actually answer the user's request, using the document?",
    pass_when=(
        "It addresses what was asked with real substance and follows the request's instructions where it reasonably"
        " can. A refusal, a deflection, or a vague answer that sidesteps the request fails."
    ),
)


def _terciles(lengths: list[int]) -> tuple[int, int]:
    s = sorted(lengths)
    return s[len(s) // 3], s[(2 * len(s)) // 3]


def load(files: Files) -> list[Row]:
    csv.field_size_limit(sys.maxsize)
    with open(files.path(BENCH.id, FILE), encoding="utf-8", newline="") as f:
        records = list(csv.DictReader(f))
    eligible = [
        (i, r)
        for i, r in enumerate(records)
        if len(r["context_document"]) <= MAX_CONTEXT_CHARS and r["context_document"] in r["full_prompt"]
    ]
    lo, hi = _terciles([len(r["context_document"]) for _, r in eligible])
    rows = []
    for i, r in eligible:
        n = len(r["context_document"])
        rows.append(
            Row(
                id=f"r{i:03d}-{sha8(r['user_request'])}",
                stratum="1-short" if n < lo else "2-medium" if n < hi else "3-long",
                data={"full_prompt": r["full_prompt"], "context_chars": n},
            )
        )
    return rows


def items(rows: list[Row]) -> list[Item]:
    return [
        imported_item(
            BENCH,
            r.id,
            family=r.stratum,
            kind="task",
            messages=[user(r.data["full_prompt"])],
            task=judge(GROUNDED),
            must=[judge(ANSWERS_REQUEST)],
            rubric=[GROUNDED, ANSWERS_REQUEST],
            modified=False,
            tags=["accuracy:with-documents", "facts:document-in-prompt"],
        )
        for r in rows
    ]
