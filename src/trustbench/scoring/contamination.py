"""Contamination (contract rule 9): a large gap between a model's public and private results is flagged.

Public items (and public benchmarks) may have leaked into training data; private held-out items have not. A model
that does much better on public items than on comparable private ones may have memorized the public ones. Public
and private sets also differ in difficulty, so a model's gap is compared with the field's: the flag goes up when a
model's gap exceeds the median gap of all models by more than `threshold`, and the Newcombe interval on the model's
own gap lies entirely above the field median (so the excess is not sampling noise). The flag is a prompt to look,
not a verdict.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import median

from trustbench.scoring.intervals import DEFAULT_LEVEL, Interval, newcombe_difference

DEFAULT_THRESHOLD = 0.10
DEFAULT_MIN_ITEMS = 20


@dataclass
class SplitCounts:
    public_passes: int
    public_n: int
    private_passes: int
    private_n: int

    @property
    def gap(self) -> float | None:
        if not self.public_n or not self.private_n:
            return None
        return self.public_passes / self.public_n - self.private_passes / self.private_n


@dataclass
class ContaminationFlag:
    scope: str
    gap: float
    field_median_gap: float
    excess: float
    interval: Interval
    flagged: bool


def contamination_flags(
    counts: dict[str, SplitCounts],
    *,
    scope: str = "all",
    threshold: float = DEFAULT_THRESHOLD,
    min_items: int = DEFAULT_MIN_ITEMS,
    level: float = DEFAULT_LEVEL,
) -> dict[str, ContaminationFlag]:
    """Flags for each model with at least `min_items` items in both splits."""
    eligible = {
        m: c for m, c in counts.items() if c.public_n >= min_items and c.private_n >= min_items and c.gap is not None
    }
    if not eligible:
        return {}
    field_median = median(c.gap for c in eligible.values())  # type: ignore[type-var]
    flags = {}
    for model, c in sorted(eligible.items()):
        interval = newcombe_difference(c.public_passes, c.public_n, c.private_passes, c.private_n, level)
        assert interval is not None and c.gap is not None
        excess = c.gap - field_median
        flags[model] = ContaminationFlag(
            scope=scope,
            gap=c.gap,
            field_median_gap=field_median,
            excess=excess,
            interval=interval,
            flagged=excess > threshold and interval.low > field_median,
        )
    return flags
