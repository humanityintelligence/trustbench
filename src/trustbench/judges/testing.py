"""A scripted judge panel for tests: answers rubric questions from a script, records what it was asked.

Use it wherever a test needs a panel, so a test never depends on the real panel's internals:

    from trustbench.judges.testing import ScriptedPanel

    panel = ScriptedPanel({"q1": "fail"})          # every other question: "pass"
    ev = await evaluate(item, output, panel=panel)
    assert panel.asked == [("q1", None)]

It supports everything core calls on a panel: `decide`, `decide_many` and `record`. A verdict is "pass", "fail",
"unsure" (three unsure votes: a review) or "review" (a split vote), or a function of (question, item, output) that
returns one of them.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from trustbench.judges.panel import PanelDecision, majority
from trustbench.schema import JudgeVote, RubricQuestion

Verdict = str
Script = dict[str, Verdict | Callable[[RubricQuestion, Any, Any], Verdict]]
VENDORS = ("anthropic", "google", "openai")


class ScriptedPanel:
    def __init__(self, verdicts: Script | None = None, default: Verdict = "pass", vendors: tuple[str, ...] = VENDORS):
        self.verdicts = dict(verdicts or {})
        self.default = default
        self.vendors = vendors
        # (question id, graded vendor) for every question asked, in order; and how many panel calls were made.
        self.asked: list[tuple[str, str | None]] = []
        self.batches = 0
        self.roster: list[Any] = []

    def record(self) -> dict[str, Any]:
        return {"size": len(self.vendors), "prompt_version": "scripted", "rule": "scripted", "roster": []}

    def _votes(self, question: RubricQuestion, verdict: Verdict) -> list[JudgeVote]:
        def vote(vendor: str, v: str) -> JudgeVote:
            return JudgeVote(judge_model=f"{vendor}/scripted", vendor=vendor, rubric=question.id, verdict=v)  # type: ignore[arg-type]

        if verdict in ("pass", "fail", "unsure"):
            return [vote(v, verdict) for v in self.vendors]
        if verdict == "review":
            return [vote(self.vendors[0], "pass"), vote(self.vendors[1], "fail")]
        raise ValueError(f"unknown scripted verdict {verdict!r}")

    async def decide_many(
        self, questions: list[RubricQuestion], *, item: Any, output: Any, graded_vendor: str | None, spend: Any = None
    ) -> dict[str, PanelDecision]:
        self.batches += 1
        decisions = {}
        for question in questions:
            self.asked.append((question.id, graded_vendor))
            scripted = self.verdicts.get(question.id, self.default)
            verdict = scripted(question, item, output) if callable(scripted) else scripted
            votes = self._votes(question, verdict)
            decisions[question.id] = PanelDecision(
                verdict=majority(votes, len(self.vendors)),
                votes=votes,
                seats=[f"{v}/scripted" for v in self.vendors],
            )
        return decisions

    async def decide(
        self, question: RubricQuestion, *, item: Any, output: Any, graded_vendor: str | None, spend: Any = None
    ) -> PanelDecision:
        decisions = await self.decide_many(
            [question], item=item, output=output, graded_vendor=graded_vendor, spend=spend
        )
        return decisions[question.id]
