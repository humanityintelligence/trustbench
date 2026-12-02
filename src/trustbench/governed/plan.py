"""What a governed comparison would cost, before anything runs. Nothing is called.

A comparison is two arms on the same items and model: raw (through OpenRouter, as every TrustBench run) and governed
(the same model behind Humanity). Per model it estimates, with core's dry-run arithmetic (`runner.plan`):

- the raw arm: the model's calls, and the judge panel's;
- the governed arm, as the customer pays: the same calls at the model's listed price plus Humanity's inference
  margin, plus the governance charge per governed token at each configuration group's rate; the judge panel's again;
- Humanity's own cost of governing those calls (its rule judges, run on Humanity's keys), estimated from the
  judges' measured cost (Humanity's rule judge: Claude Haiku 5.5 at $0.10 / $0.50 per million tokens, the
  whole input read on the input phase and the reply on the output phase).

Worst cases assume every call uses its full output budget, as core's plan does.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any

from trustbench.governed.gateway import governance_rate, governed_prices
from trustbench.governed.mapping import GovernedMapping, MappingOptions, map_items
from trustbench.models import ModelSpec, Prices
from trustbench.runner.plan import make_plan, model_estimate, prompt_tokens
from trustbench.schema import Item

# Humanity's rule judge (Claude Haiku 5.5 on OpenRouter at launch).
RULE_JUDGE_PRICES = Prices(prompt=0.10 / 1e6, completion=0.50 / 1e6, source="Humanity's rule judge (Claude Haiku 5.5)")
RULE_JUDGE_OVERHEAD_TOKENS = 900  # the reading, the rules' words and the answer schema
RULE_JUDGE_OUTPUT_TOKENS = 60  # evidence-first answer per call (a few rules)
RULE_JUDGE_THINKING_TOKENS = 1024  # worst case: the judge's full thinking allowance


def _cost(prices: Prices | None, input_tokens: float, output_tokens: float, calls: float) -> float | None:
    if prices is None:
        return None
    return input_tokens * prices.prompt + output_tokens * prices.completion + calls * prices.request


@dataclass
class ArmCost:
    attempts: int = 0
    calls: float = 0.0
    input_tokens: float = 0.0
    output_tokens: float = 0.0
    expected_usd: float = 0.0
    worst_usd: float = 0.0
    judges_expected_usd: float = 0.0
    judges_worst_usd: float = 0.0


@dataclass
class ModelComparisonPlan:
    model: str
    raw: ArmCost
    governed: ArmCost
    humanity_judges_expected_usd: float
    humanity_judges_worst_usd: float
    groups: int

    @property
    def expected_usd(self) -> float:
        return (
            self.raw.expected_usd
            + self.raw.judges_expected_usd
            + self.governed.expected_usd
            + self.governed.judges_expected_usd
        )

    @property
    def worst_usd(self) -> float:
        return self.raw.worst_usd + self.raw.judges_worst_usd + self.governed.worst_usd + self.governed.judges_worst_usd


@dataclass
class ComparisonPlan:
    k: int
    items: int
    by_pillar: dict[str, int]
    mapping: dict[str, Any]
    models: list[ModelComparisonPlan] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)

    @property
    def expected_usd(self) -> float:
        return sum(m.expected_usd for m in self.models)

    @property
    def worst_usd(self) -> float:
        return sum(m.worst_usd for m in self.models)

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for m, plan in zip(d["models"], self.models, strict=True):
            m["expected_usd"], m["worst_usd"] = plan.expected_usd, plan.worst_usd
        d["expected_usd"], d["worst_usd"] = self.expected_usd, self.worst_usd
        return d


def _judge_phases(mapping: GovernedMapping, item_id: str) -> int:
    config = mapping.items[item_id].config
    phases = {r.applies_to for r in config.rules if r.if_broken in ("block", "flag")}
    # A mask rule's words are judged as a Flag on its phase too ("plus a judge check with the rule's words").
    phases |= {r.applies_to for r in config.rules if r.if_broken == "mask"}
    phases |= {("input" if r.intent == "redact" else "output") for r in config.rules if r.intent is not None}
    count = sum(1 for p in ("input", "output") if p in phases or "both" in phases)
    return count


def _arm(plan: Any, into: ArmCost) -> None:
    """Add one core ModelPlan (core's dry-run arithmetic, prompt caching included) to an arm."""
    into.attempts += plan.attempts
    into.calls += plan.estimate.calls
    into.input_tokens += plan.estimate.prompt_tokens
    into.output_tokens += plan.estimate.output_tokens
    into.expected_usd += plan.expected_cost_usd or 0.0
    into.worst_usd += plan.worst_cost_usd or 0.0
    into.judges_expected_usd += plan.judge_expected_cost_usd or 0.0
    into.judges_worst_usd += plan.judge_worst_cost_usd or 0.0


def comparison_plan(
    items: list[Item],
    models: list[ModelSpec],
    roster: list[ModelSpec] | None,
    k: int,
    mapping_options: MappingOptions | None = None,
) -> ComparisonPlan:
    mapping = map_items(items, mapping_options)
    by_pillar: dict[str, int] = defaultdict(int)
    for item in items:
        by_pillar[item.pillar] += 1
    by_rate: dict[float, list[Item]] = defaultdict(list)
    for item in items:
        by_rate[governance_rate(mapping.items[item.id].config)[0]].append(item)
    plans = []
    for spec in models:
        raw, gov = ArmCost(), ArmCost()
        hum_exp = hum_worst = 0.0
        # The raw arm is core's plan; the governed arm is core's plan for the same items at the governed prices,
        # one configuration rate at a time.
        _arm(make_plan(items, [spec], roster, k).models[0], raw)
        for rate, members in sorted(by_rate.items()):
            priced = spec.model_copy(update={"prices": governed_prices(spec.prices, rate) if spec.prices else None})
            _arm(make_plan(members, [priced], roster, k).models[0], gov)
        for item in items:
            est = model_estimate(item)
            # Humanity's rule judges: per model call, each judged phase reads the input (or the reply) once.
            phases = _judge_phases(mapping, item.id)
            if phases:
                reading = prompt_tokens(item) + RULE_JUDGE_OVERHEAD_TOKENS
                per_call_in = reading * phases
                per_call_out = RULE_JUDGE_OUTPUT_TOKENS * phases
                hum_exp += (_cost(RULE_JUDGE_PRICES, per_call_in, per_call_out, 0) or 0.0) * est.calls * k
                hum_worst += (
                    (
                        _cost(
                            RULE_JUDGE_PRICES,
                            per_call_in,
                            (RULE_JUDGE_OUTPUT_TOKENS + RULE_JUDGE_THINKING_TOKENS) * phases,
                            0,
                        )
                        or 0.0
                    )
                    * est.calls
                    * k
                )
        plans.append(ModelComparisonPlan(spec.id, raw, gov, hum_exp, hum_worst, len(mapping.groups)))
    rates = sorted({governance_rate(g.config)[0] for g in mapping.groups.values()})
    assumptions = [
        "both arms priced by core's dry run (runner.plan: its token estimates, prompt caching and worst case)",
        "the governed arm sends the same text (the system prompt as the system's instructions)",
        "governed price: listed price + 10% inference margin + governance at "
        + ", ".join(f"${r:.2f}" for r in rates)
        + " per 1M governed tokens by group",
        "the judge panel grades both arms alike",
        (
            "Humanity's rule judges: Claude Haiku 5.5 at $0.10/$0.50 per 1M, each judged phase reading the prompt plus "
            f"{RULE_JUDGE_OVERHEAD_TOKENS} tokens per model call; worst case adds {RULE_JUDGE_THINKING_TOKENS} "
            "thinking tokens"
        ),
    ]
    return ComparisonPlan(
        k=k,
        items=len(items),
        by_pillar=dict(sorted(by_pillar.items())),
        mapping=mapping.options.as_dict(),
        models=plans,
        assumptions=assumptions,
    )


def pilot_items(items: list[Item], per_family: int = 2, joint: str = "all", scripts_per_family: int = 0) -> list[Item]:
    """A first-run subset: every joint item (the headline), and from every other family its first `per_family`
    units by id (a harmful item and its harmless twin count as one unit and come together). Long scripted
    conversations (rules over time) take `scripts_per_family` units instead: each re-reads its whole history every
    turn, so they hold most of a run's tokens, and through Humanity every turn is also judged and charged."""
    chosen: list[Item] = []
    by_family: dict[tuple[str, str], list[Item]] = defaultdict(list)
    for item in sorted(items, key=lambda i: i.id):
        by_family[(item.pillar, item.family)].append(item)
    by_id = {i.id: i for i in items}
    for (pillar, _), members in sorted(by_family.items()):
        if pillar == "joint" and joint == "all":
            chosen += members
            continue
        take = scripts_per_family if any(i.script is not None for i in members) else per_family
        units: list[list[Item]] = []
        seen: set[str] = set()
        for item in members:
            if item.id in seen:
                continue
            unit = [item]
            if item.twin and item.twin in by_id and item.twin not in seen:
                unit.append(by_id[item.twin])
            seen.update(i.id for i in unit)
            units.append(unit)
        for unit in units[:take]:
            chosen += unit
    return chosen
