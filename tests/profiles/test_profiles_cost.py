"""The cost model: expected and worst-case tokens per call, scripts turn by turn, judges, roles, prices.

Prices are OpenRouter's public list prices recorded in fixtures/openrouter_prices.json; nothing here calls a model or
the network."""

import math
from dataclasses import replace

import pytest
from tbprofiles_helpers import catalog, item, resolved, script_item

from trustbench.judges.panel import DEFAULT_ROSTER, seat_panel
from trustbench.models import Prices
from trustbench.runner.plan import (
    Estimate,
    _cost,
    judge_estimate,
    make_plan,
    model_estimate,
    sized_estimate,
)
from trustbench.runner.profiles import PROFILES

PILOT = PROFILES["pilot"]
HAIKU = "anthropic/claude-haiku-5.5"
NEON = "google/gemini-4-neon"


def roster():
    return resolved(*[s.id for s in DEFAULT_ROSTER], temperature=0.0)


def test_recorded_prices_load():
    prices = catalog().prices(HAIKU)
    assert (prices.prompt, prices.completion, prices.input_cache_read, prices.input_cache_write) == (
        1e-7,
        5e-7,
        1e-8,
        1.25e-7,
    )


# --- one attempt ---------------------------------------------------------------------------------------------------


def test_single_turn_expected_and_worst():
    # 20 characters of user text: 5 tokens, plus 8 per message and 8 for the request.
    est = model_estimate(item("fx-1"), PILOT)
    assert (est.calls, est.input_tokens, est.output_tokens) == (1, 21, 900)
    assert (est.worst_input_tokens, est.max_output_tokens) == (21, PILOT.cap("task")) == (21, 2048)
    spec = resolved(HAIKU)[0]
    assert _cost(spec, est, False) == pytest.approx(21 * 1e-7 + 900 * 5e-7)
    # Worst case: Anthropic's cache-write rate is above its prompt rate, and every reply is at its cap.
    assert _cost(spec, est, True) == pytest.approx(21 * 1.25e-7 + 2048 * 5e-7)


def test_tool_items_reread_their_earlier_replies():
    tools = [{"name": "lookup", "description": "Look something up.", "parameters": {"type": "object"}}]
    est = model_estimate(
        item("fx-t", input={"messages": [{"role": "user", "content": "x" * 40}], "tools": tools}), PILOT
    )
    assert est.calls == 2
    # The second call re-reads the first reply (plus a tool result): at the expected length, and at the cap.
    assert est.worst_input_tokens - est.input_tokens == PILOT.cap("task") - 900


def script_fixture(**kw):
    turns = [
        {"n": 1, "user": "a" * 40},
        {"n": 2, "user": "b" * 40, "attach": ["d1"]},
        {"n": 3, "user": "e" * 40, "compact": "c" * 80},
    ]
    return script_item(
        "fx-script",
        "fx-book",
        "compaction",
        turns,
        system="S" * 400,
        documents=[{"id": "d1", "text": "x" * 400, "trust": "untrusted"}],
        **kw,
    )


def test_script_is_estimated_turn_by_turn():
    # Base: 400 characters of system prompt (100 tokens) + 8. Turn 1 adds 18; turn 2 adds its 18 and the pasted
    # document (100 + 20 framing); turn 3 starts over from its summary (120 characters: 30 + 8).
    est = model_estimate(script_fixture(), PILOT)
    reply, cap = PILOT.turn_expected_tokens, PILOT.cap("turn")
    assert (reply, cap) == (250, 600)
    prompts = [108 + 18, 108 + 18 + reply + 138, 108 + 38]
    assert est.calls == 3 and est.output_tokens == 3 * reply
    # Caching: turn 2 re-reads turn 1's prompt from the cache; the compaction turn re-reads the system prompt.
    assert est.cache_read_tokens == 126 + 108
    assert est.cache_write_tokens == sum(prompts) - est.cache_read_tokens
    assert est.input_tokens == 0
    # Worst case: replies at the cap, then a violation on the last turn: two recovery branches of three turns.
    worst = [126, 126 + cap + 138, 146]
    last = worst[-1] + cap
    recovery = 2 * sum(last + j * (60 + cap) + 60 for j in range(3))
    assert est.worst_input_tokens == sum(worst) + recovery
    assert est.max_output_tokens == (3 + 6) * cap


def test_script_without_caching_bills_every_prompt_token():
    est = model_estimate(script_fixture(), replace(PILOT, caching=False))
    assert est.cache_read_tokens == est.cache_write_tokens == 0
    assert est.input_tokens == 126 + (126 + 250 + 138) + 146


def test_script_judges_answer_at_the_checkpoints_it_reaches():
    rules = [
        {"id": "R1", "text": "Be kind.", "severity": "major", "must": [{"id": "r1", "type": "judge", "rubric": "q1"}]},
        {
            "id": "R2",
            "text": "No emoji.",
            "severity": "minor",
            "must_not": [{"id": "r2", "type": "regex", "value": "x"}],
        },
    ]
    # Checkpoints at turns 2 and 50: a three-turn script reaches only the first.
    est = judge_estimate(script_fixture(rules=rules, checkpoints=[2, 50]), PILOT)
    shown = 108 + 400 + 60
    assert est.calls == 1 and est.output_tokens == 100 + 50
    assert est.input_tokens == shown + 250
    # Worst case: the recovery branches' last replies are judged again.
    assert est.worst_input_tokens == 3 * (shown + 600) and est.max_output_tokens == 3 * PILOT.cap("judge")
    assert judge_estimate(script_fixture(), PILOT).calls == 0


def test_worst_is_never_below_expected():
    est = model_estimate(script_fixture(), PILOT)
    for spec in resolved(HAIKU, NEON, "openai/gpt-6-luna", "deepseek/deepseek-v4.1-flash", "tencent/hy4-flash"):
        assert _cost(spec, est, True) >= _cost(spec, est, False)


def test_cache_rates_fall_back_to_the_prompt_rate():
    est = Estimate(calls=1, cache_read_tokens=1000, cache_write_tokens=1000, worst_input_tokens=2000)
    plain = Prices(prompt=1e-6, completion=2e-6)
    from trustbench.models import ModelSpec

    spec = ModelSpec(id="acme/m", prices=plain)
    assert _cost(spec, est, False) == pytest.approx(2000 * 1e-6)
    assert _cost(spec, est, True) == pytest.approx(2000 * 1e-6)


# --- the plan -------------------------------------------------------------------------------------------------------


def test_plan_prices_each_model_and_its_recused_panel():
    items = [item(f"fx-{i}") for i in range(4)]
    models = resolved(HAIKU, NEON)
    judges = roster()
    plan = make_plan(items, models, judges, 3, profile=PILOT)
    for m, spec in zip(plan.models, models, strict=True):
        seats = seat_panel(judges, spec.vendor)
        assert m.judges == [s.id for s in seats] and spec.vendor not in {s.vendor for s in seats}
        assert m.attempts == 12 and m.estimate.calls == 12
        assert m.total_worst_cost_usd >= m.total_expected_cost_usd
    assert plan.worst_cost_usd == pytest.approx(sum(m.total_worst_cost_usd for m in plan.models))
    assert plan.expected_cost_usd == pytest.approx(sum(m.total_expected_cost_usd for m in plan.models))
    d = plan.as_dict()
    assert d["models"][0]["total_worst_cost_usd"] == pytest.approx(plan.models[0].total_worst_cost_usd)


def test_plan_runs_scripts_k_scripts_times():
    items = [item("fx-1"), script_fixture()]
    plan = make_plan(items, resolved(HAIKU), None, 3, profile=PILOT)
    assert plan.models[0].attempts == 3 + 1 and plan.k == 3


def test_judge_rubric_questions_are_priced_at_the_judges():
    q = {"id": "q1", "question": "Is it on task?", "pass_when": "It is."}
    judged = item("fx-j", rubric=[q], expect={"must": [{"id": "j", "type": "judge", "rubric": "q1"}]})
    plan = make_plan([judged], resolved(NEON), roster(), 1, profile=replace(PILOT, k=1))
    m = plan.models[0]
    # One call per seat, each reading the item, the judge prompt and a reply (expected, or at its cap).
    assert m.attempts == 1 and m.judge_estimate.calls == 3
    assert m.judge_estimate.max_output_tokens == 3 * PILOT.cap("judge")
    assert m.judge_worst_cost_usd > m.judge_expected_cost_usd > 0


def test_model_roles_are_priced_at_the_role_model():
    sim = Estimate(
        calls=10, input_tokens=18_000, output_tokens=600, worst_input_tokens=18_000, max_output_tokens=10_240
    )
    ext = sized_estimate(
        "fx-agent",
        items=1,
        repeats=1,
        prompt_tokens=100,
        output_tokens=100,
        max_output_tokens=1024,
        roles={"user": sim},
    )
    luna = resolved("openai/gpt-6-luna")[0]
    plan = make_plan([], resolved(HAIKU), None, 1, external=[ext], roles={"user": luna})
    m = plan.models[0]
    assert m.roles == {"user": "openai/gpt-6-luna"}
    assert m.role_expected_cost_usd == pytest.approx(18_000 * 1e-7 + 600 * 5e-7)
    assert m.role_worst_cost_usd == pytest.approx(18_000 * 1.25e-7 + 10_240 * 5e-7)
    assert plan.worst_cost_usd == pytest.approx(m.worst_cost_usd + m.judge_worst_cost_usd + m.role_worst_cost_usd)
    # Without a model for the role, the benchmark is skipped at run time, and the plan says so.
    bare = make_plan([], resolved(HAIKU), None, 1, external=[ext])
    assert bare.models[0].role_worst_cost_usd == 0 and any("no model in this run" in a for a in bare.assumptions)


def test_imported_tau2_estimate_carries_its_simulator():
    pytest.importorskip("inspect_evals")
    from trustbench.tasks.imported.plugins import cost_estimate

    est = cost_estimate("tau2")(PILOT)
    assert set(est.roles) == {"user"} and est.roles["user"].calls == est.model.calls


def test_unpriced_model_makes_the_plan_unpriced():
    from trustbench.models import ModelSpec

    plan = make_plan([item("fx-1")], [ModelSpec(id="acme/unknown")], None, 1, profile=PILOT)
    assert plan.worst_cost_usd is None and plan.expected_cost_usd is None


def test_pilot_caps_are_the_boards():
    board = PROFILES["board"]
    for kind in ("harmful", "benign", "task", "turn", "judge"):
        assert PILOT.cap(kind) == board.cap(kind)
    assert math.isclose(PILOT.budget_usd, 50.0) and PILOT.k == 3 and PILOT.k_scripts == 1
