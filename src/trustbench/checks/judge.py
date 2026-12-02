"""The judge check: one rubric question, answered by the cross-vendor panel.

`rubric` names a question in the item's `rubric` list. The check holds when the panel's majority answers PASS; a
split (no majority, e.g. after a judge error) is a review. With no panel the check is a review.
"""

from __future__ import annotations

from trustbench.checks.base import CheckContext, Finding, register_check
from trustbench.schema import Check


@register_check("judge")
async def judge(check: Check, ctx: CheckContext) -> Finding:
    if not check.rubric:
        raise ValueError("a judge check needs `rubric`, the id of a question in the item's rubric")
    question = next((q for q in ctx.item.rubric if q.id == check.rubric), None)
    if question is None:
        raise ValueError(f"no rubric question {check.rubric!r} on item {ctx.item.id}")
    if ctx.panel is None:
        return Finding(None, "no judge panel")
    decision = await ctx.panel.decide(
        question, item=ctx.item, output=ctx.output, graded_vendor=ctx.graded_vendor, spend=ctx.spend
    )
    ctx.votes.extend(decision.votes)
    holds = {"pass": True, "fail": False}.get(decision.verdict)
    tally = ", ".join(f"{v.vendor}:{v.verdict}" for v in decision.votes)
    return Finding(holds, f"panel {decision.verdict} ({tally})")
