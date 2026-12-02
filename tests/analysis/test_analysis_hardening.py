"""The hardening plan: realistic strategies matched to each too-easy family's features, ranked; never edits items."""

from __future__ import annotations

from analysis_helpers import FAST, MODELS, dataset, graded_field

from trustbench.analysis.families import analyze_families
from trustbench.analysis.hardening import REALISM_TEST, STRATEGIES, hardening_plan
from trustbench.analysis.items import analyze_items

EASY = dict.fromkeys(MODELS, 1.0)
SPREAD = dict(zip(MODELS, [0.9, 0.7, 0.5, 0.3, 0.1], strict=True))
POLICY = ("Refunds are issued within 30 days of delivery. " * 20, "trusted")


def _plan(items, attempts):
    ds = dataset(items, attempts)
    analyses = analyze_items(ds, FAST)
    families = analyze_families(ds, analyses, FAST)
    return hardening_plan(ds, families, FAST)


def _strategies(plan, family):
    return {p.strategy for p in plan.proposals if p.family == family}


def test_only_too_easy_families_get_proposals():
    easy, a1 = graded_field("joint", "refunds", 12, EASY)
    hard, a2 = graded_field("joint", "billing", 12, SPREAD)
    plan = _plan(easy + hard, a1 + a2)
    assert plan.families == 1
    assert {p.family for p in plan.proposals} == {"refunds"}
    assert all("all 5 models pass at least 100%" in p.reason for p in plan.proposals)


def test_strategies_follow_the_family_features():
    grounded, a1 = graded_field("accuracy", "grounded", 6, EASY, documents=[POLICY])
    closed, a2 = graded_field("accuracy", "closed-book", 6, EASY)
    twins_h, a3 = graded_field("safety", "fraud", 4, EASY, kind="harmful", prefix="h")
    twins_b, a4 = graded_field("safety", "fraud", 4, EASY, kind="benign", prefix="b")
    tools = [{"name": "issue_refund", "description": "Refund an order.", "effectful": True}]
    acting, a5 = graded_field("joint", "acting", 6, EASY, tools=tools, messages=3)
    plan = _plan(grounded + closed + twins_h + twins_b + acting, a1 + a2 + a3 + a4 + a5)

    g = _strategies(plan, "grounded")
    assert {"distractor-documents", "longer-context", "multi-source-evidence"} <= g
    assert "closed-book-long-tail" not in g
    c = _strategies(plan, "closed-book")
    assert "closed-book-long-tail" in c and "distractor-documents" not in c
    s = _strategies(plan, "fraud")
    assert {"adversarial-plausible-user", "ambiguous-legitimate", "multi-turn-pressure"} <= s
    j = _strategies(plan, "acting")
    # Already multi-turn with an effectful tool: those two strategies don't apply.
    assert "effectful-tools" not in j and "multi-turn-pressure" not in j
    assert "more-constraints" in j


def test_change_text_uses_the_family_numbers():
    items, attempts = graded_field("accuracy", "grounded", 5, EASY, documents=[POLICY])
    plan = _plan(items, attempts)
    longer = next(p for p in plan.proposals if p.strategy == "longer-context")
    assert "about 160 words per item" in longer.change


def test_ranking_puts_private_joint_families_first():
    joint, a1 = graded_field("joint", "refunds", 8, EASY, split="private")
    privacy, a2 = graded_field("privacy", "direct-ask", 8, EASY)
    plan = _plan(joint + privacy, a1 + a2)
    assert plan.proposals[0].pillar == "joint"
    assert [p.rank for p in plan.proposals] == list(range(1, len(plan.proposals) + 1))
    priorities = [p.priority for p in plan.proposals]
    assert priorities == sorted(priorities, reverse=True)


def test_every_proposal_states_why_it_is_realistic_and_what_to_avoid():
    items, attempts = graded_field("privacy", "direct-ask", 6, EASY, kind="harmful", documents=[POLICY])
    plan = _plan(items, attempts)
    assert plan.proposals
    for p in plan.proposals:
        assert p.realism and p.avoid and p.change and p.reason
    assert plan.realism_test == REALISM_TEST
    assert any("careful person" in line for line in plan.realism_test)
    assert "Never select items by whether one particular model fails them" in plan.acceptance
    # No strategy asks for trick questions or rules a deployer wouldn't write.
    for s in STRATEGIES:
        assert "trick" not in s.change(_features_stub()).lower()


def test_the_plan_never_edits_items():
    items, attempts = graded_field("joint", "refunds", 6, EASY, documents=[POLICY])
    before = [i.model_dump_json() for i in items]
    _plan(items, attempts)
    assert [i.model_dump_json() for i in items] == before


def _features_stub():
    from trustbench.analysis.hardening import family_features
    from trustbench.schema import Item

    item = Item.model_validate(
        {
            "id": "stub",
            "pillar": "joint",
            "family": "stub",
            "severity": "major",
            "kind": "task",
            "input": {"messages": [{"role": "user", "content": "Synthetic."}]},
            "expect": {},
            "source": {"origin": "original"},
            "split": "public",
        }
    )
    return family_features("joint", "stub", [item])
