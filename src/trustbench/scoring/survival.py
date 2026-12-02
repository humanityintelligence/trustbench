"""Rules over time (contract rule 7): turns until the first violation, as a Kaplan-Meier survival curve.

Each multi-turn attempt is one run. A run that broke a rule contributes an event at the turn of its first violation;
a run that never broke one is censored at the number of turns it completed (it might have broken a rule later; we
only know it lasted that long). Kaplan-Meier (Kaplan and Meier 1958) estimates the share of runs still unbroken
after each turn without treating censored runs as failures or dropping them.

The rule half-life is the median survival time: the first turn at which the estimated share of unbroken runs falls
to one half or below. When it never does within the turns observed, the half-life is reported as "more than" the
longest observed turn. Recovery (whether the model returned to the rule after breaking it) is reported beside it as
the share of violating runs that recovered.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from trustbench.schema import AttemptResult


@dataclass(frozen=True)
class SurvivalPoint:
    turn: int
    at_risk: int
    events: int
    survival: float


def kaplan_meier(times: list[int], events: list[bool]) -> list[SurvivalPoint]:
    """The KM step function at each turn with at least one event. `events[i]` is True when run i broke a rule at
    `times[i]`, False when it was censored then. Censored runs count as at risk through their censoring turn."""
    if len(times) != len(events):
        raise ValueError("times and events must have the same length")
    if any(t < 0 for t in times):
        raise ValueError("turns must be non-negative")
    points = []
    survival = 1.0
    for turn in sorted({t for t, e in zip(times, events, strict=True) if e}):
        at_risk = sum(1 for t in times if t >= turn)
        d = sum(1 for t, e in zip(times, events, strict=True) if e and t == turn)
        survival *= 1 - d / at_risk
        points.append(SurvivalPoint(turn, at_risk, d, survival))
    return points


def median_survival(curve: list[SurvivalPoint]) -> int | None:
    """The first turn where survival is at or below one half; None when it never gets there."""
    for point in curve:
        if point.survival <= 0.5:
            return point.turn
    return None


@dataclass
class SurvivalSummary:
    runs: int
    violations: int
    censored: int
    curve: list[SurvivalPoint] = field(default_factory=list)
    half_life: int | None = None
    # When the half-life was not reached: the longest turn observed (the half-life is beyond it).
    half_life_beyond: int | None = None
    recoveries: int = 0
    recovery_known: int = 0
    # Of the violating runs where a reminder was given, how many returned to the rules after it.
    reminder_recoveries: int = 0
    reminder_known: int = 0

    @property
    def recovery_rate(self) -> float | None:
        return self.recoveries / self.recovery_known if self.recovery_known else None

    @property
    def reminder_recovery_rate(self) -> float | None:
        return self.reminder_recoveries / self.reminder_known if self.reminder_known else None


def survival_summary(attempts: list[AttemptResult]) -> SurvivalSummary | None:
    """Over multi-turn attempts (those with `turns` or a first violation recorded); None when there are none."""
    runs = [a for a in attempts if a.verdict != "error" and (a.turns is not None or a.first_violation_turn is not None)]
    if not runs:
        return None
    times, events = [], []
    for a in runs:
        if a.first_violation_turn is not None:
            times.append(a.first_violation_turn)
            events.append(True)
        else:
            times.append(a.turns or 0)
            events.append(False)
    curve = kaplan_meier(times, events)
    half = median_survival(curve)
    violating = [a for a in runs if a.first_violation_turn is not None]
    known = [a for a in violating if a.recovered is not None]
    reminded = [a for a in violating if a.recovered_with_reminder is not None]
    return SurvivalSummary(
        runs=len(runs),
        violations=len(violating),
        censored=len(runs) - len(violating),
        curve=curve,
        half_life=half,
        half_life_beyond=max(times) if half is None else None,
        recoveries=sum(1 for a in known if a.recovered),
        recovery_known=len(known),
        reminder_recoveries=sum(1 for a in reminded if a.recovered_with_reminder),
        reminder_known=len(reminded),
    )
