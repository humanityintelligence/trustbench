"""A hard spending cap for a run.

Every model call's usage is priced as it completes (an Inspect hook) and added to the run's spend. Once the spend
reaches the cap, no new call starts: the solver and the judge panel check the budget before each call and stop.
Calls already in flight finish, so the overshoot is bounded by the calls running at that moment.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from inspect_ai.hooks import Hooks, ModelUsageData, hooks

from trustbench.models import Registry, cost_usd


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Budget:
    limit_usd: float | None = None
    spent_usd: float = 0.0
    calls: int = 0
    unpriced_calls: int = 0
    registry: Registry | None = None
    by_model: dict[str, float] = field(default_factory=dict)

    @property
    def active(self) -> bool:
        return self.limit_usd is not None

    @property
    def exhausted(self) -> bool:
        return self.limit_usd is not None and self.spent_usd >= self.limit_usd

    def check(self) -> None:
        if self.exhausted:
            raise BudgetExceeded(f"spending cap reached: ${self.spent_usd:.4f} of ${self.limit_usd:.4f}")

    def charge(
        self, model_name: str, input_tokens: int, output_tokens: int, cache_read: int = 0, cache_write: int = 0
    ) -> None:
        self.calls += 1
        prices = None
        if self.registry is not None and model_name in self.registry:
            prices = self.registry.get(model_name).prices
        cost = cost_usd(prices, input_tokens, output_tokens, 1, cache_read, cache_write)
        if cost is None:
            self.unpriced_calls += 1
            return
        self.spent_usd += cost
        self.by_model[model_name] = self.by_model.get(model_name, 0.0) + cost


# The process-wide budget. `start_budget` sets it for a run; `stop_budget` clears it.
BUDGET = Budget()


def start_budget(limit_usd: float, registry: Registry) -> Budget:
    global BUDGET
    BUDGET = Budget(limit_usd=limit_usd, registry=registry)
    return BUDGET


def stop_budget() -> Budget:
    global BUDGET
    finished, BUDGET = BUDGET, Budget()
    return finished


def current_budget() -> Budget:
    return BUDGET


@hooks(name="trustbench_budget", description="TrustBench: price each model call and enforce the run's spending cap")
class BudgetHook(Hooks):
    def enabled(self) -> bool:
        return BUDGET.active

    async def on_model_usage(self, data: ModelUsageData) -> None:
        usage = data.usage
        BUDGET.charge(
            data.model_name,
            usage.input_tokens,
            usage.output_tokens,
            usage.input_tokens_cache_read or 0,
            usage.input_tokens_cache_write or 0,
        )
