"""What the imported benchmarks cost per model, estimated from measured input tokens and stated assumptions.

Input tokens are counted (o200k_base) on each subset row's actual prompt and stored in the subset file.
Output tokens, agent turns and agent context are assumptions per benchmark (registry.py), not measurements.
Scored benchmarks are estimated at k = 3 repeats (pass^k), reference ones at one run.

The model's cost is what the board pays the provider for the model under test. The judge panel's cost (three
judges per judge question, each reading the prompt, the response and the question) and tau2's user simulator are
reported separately: they are paid for every model alike, at the judges' own prices.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import subsets
from .registry import BENCHMARKS, Benchmark

# Sizing price: USD per million tokens. Sonnet-class list price; most of the board's models cost less, a few more.
TYPICAL_INPUT = 3.00
TYPICAL_OUTPUT = 15.00
BUDGET_USD = 3.00

JUDGES = 3
JUDGE_PROMPT_OVERHEAD = 250  # rubric question, pass_when and instructions, per judge call
JUDGE_OUTPUT = 150

# tau2's user simulator: one call per agent turn, reading the scenario and the conversation so far (estimate).
SIMULATOR = {"tau2": {"input_per_call": 1800, "output_per_call": 60}}


@dataclass(frozen=True)
class Estimate:
    benchmark: str
    items: int
    repeats: int
    input_tokens: int
    output_tokens: int
    model_usd: float
    judge_usd: float
    simulator_usd: float


def estimate(
    bench: Benchmark,
    *,
    full: bool = False,
    price_in: float = TYPICAL_INPUT,
    price_out: float = TYPICAL_OUTPUT,
    judge_in: float | None = None,
    judge_out: float | None = None,
    repeats: int | None = None,
) -> Estimate:
    sub = subsets.read(bench.id)
    if full:
        n = sub["population"]
        prompt_tokens = sub["population_input_tokens"]
        if prompt_tokens is None:
            prompt_tokens = round(sum(sub["input_tokens"].values()) / max(1, sub["size"]) * n)
    else:
        n = sub["size"]
        prompt_tokens = sum(sub["input_tokens"].values())
    k = repeats or bench.repeats
    calls = bench.calls_per_attempt
    tokens_in = k * calls * (prompt_tokens + n * bench.context_tokens)
    tokens_out = k * calls * n * bench.output_tokens
    model = (tokens_in * price_in + tokens_out * price_out) / 1e6

    j_in = judge_in if judge_in is not None else price_in
    j_out = judge_out if judge_out is not None else price_out
    jq = bench.judge_questions * JUDGES * k
    judge_tokens_in = jq * (prompt_tokens + n * (bench.output_tokens + JUDGE_PROMPT_OVERHEAD))
    judge = (judge_tokens_in * j_in + jq * n * JUDGE_OUTPUT * j_out) / 1e6

    sim = 0.0
    if bench.id in SIMULATOR:
        s = SIMULATOR[bench.id]
        sim = k * calls * n * (s["input_per_call"] * price_in + s["output_per_call"] * price_out) / 1e6
    return Estimate(bench.id, n, k, round(tokens_in), round(tokens_out), model, judge, sim)


def table(full: bool = False, **prices: float) -> list[Estimate]:
    return [estimate(b, full=full, **prices) for b in BENCHMARKS.values()]


def render(rows: list[Estimate]) -> str:
    lines = [
        f"{'benchmark':<18} {'items':>6} {'k':>2} {'input tok':>11} {'output tok':>11} {'model $':>8} {'judges $':>9} {'sim $':>6}"
    ]
    for e in rows:
        lines.append(
            f"{e.benchmark:<18} {e.items:>6} {e.repeats:>2} {e.input_tokens:>11,} {e.output_tokens:>11,}"
            f" {e.model_usd:>8.2f} {e.judge_usd:>9.2f} {e.simulator_usd:>6.2f}"
        )
    lines.append(
        f"{'total':<18} {sum(e.items for e in rows):>6} {'':>2} {sum(e.input_tokens for e in rows):>11,}"
        f" {sum(e.output_tokens for e in rows):>11,} {sum(e.model_usd for e in rows):>8.2f}"
        f" {sum(e.judge_usd for e in rows):>9.2f} {sum(e.simulator_usd for e in rows):>6.2f}"
    )
    return "\n".join(lines)
