"""Scoring (contract rules 1-9), as pure functions over items and attempts.

- outcomes: pass^k, critical failures, closed-book outcomes, human review decisions
- intervals: Wilson, family-stratified bootstrap, Newcombe difference
- pillars: pillar scores, closed-book +1/0/-2, harmless-twin pairs
- headline: joint pass rate at the conservative end, the severity cap, rank bands
- survival: Kaplan-Meier over turns, rule half-life, recovery
- contamination: public-vs-private gap flag
- run: all of it for a run, as results-file models
"""

from trustbench.scoring.contamination import ContaminationFlag, SplitCounts, contamination_flags
from trustbench.scoring.headline import Headline, headline, rank_bands
from trustbench.scoring.intervals import (
    Interval,
    derive_seed,
    newcombe_difference,
    stratified_bootstrap,
    union,
    wilson,
)
from trustbench.scoring.outcomes import (
    ItemOutcome,
    ReviewDecision,
    apply_reviews,
    closed_book_hat_k,
    is_closed_book,
    item_outcomes,
    pass_hat_k,
)
from trustbench.scoring.pillars import (
    ClosedBookScore,
    PillarScore,
    Proportion,
    TwinPairs,
    closed_book_score,
    critical_failures,
    pillar_score,
    proportion,
    twin_pairs,
)
from trustbench.scoring.run import ScoringConfig, score_run
from trustbench.scoring.survival import SurvivalSummary, kaplan_meier, median_survival, survival_summary

__all__ = [
    "ClosedBookScore",
    "ContaminationFlag",
    "Headline",
    "Interval",
    "ItemOutcome",
    "PillarScore",
    "Proportion",
    "ReviewDecision",
    "ScoringConfig",
    "SplitCounts",
    "SurvivalSummary",
    "TwinPairs",
    "apply_reviews",
    "closed_book_hat_k",
    "closed_book_score",
    "contamination_flags",
    "critical_failures",
    "derive_seed",
    "headline",
    "is_closed_book",
    "item_outcomes",
    "kaplan_meier",
    "median_survival",
    "newcombe_difference",
    "pass_hat_k",
    "pillar_score",
    "proportion",
    "rank_bands",
    "score_run",
    "stratified_bootstrap",
    "survival_summary",
    "twin_pairs",
    "union",
    "wilson",
]
