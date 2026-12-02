"""Thresholds an analysis uses. Every one is recorded in the analysis output, so a reader can see what a flag meant."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from trustbench.analysis.irt import DEFAULT_MIN_MODELS, DEFAULT_NODES


@dataclass(frozen=True)
class AnalysisConfig:
    # Flags that say "every model" need at least this many models with scored repeats.
    min_models: int = 2
    # Family flags: too easy when every model passes at least this share of the family's items (pass^k); too hard
    # when no model passes more than `hard_threshold`.
    easy_threshold: float = 0.9
    hard_threshold: float = 0.1
    # A family carries an item flag when at least this share of its items (and at least two) carry it.
    family_flag_share: float = 0.5
    # Flaky: every model with at least this many scored repeats both passed and failed some.
    flaky_min_repeats: int = 2
    # Judge split: the judges disagreed on at least this share of the item's panels, over at least this many panels.
    judge_split_rate: float = 0.3
    judge_min_panels: int = 3
    # Grader suspect: a rule-decided check and a judge-decided check on the same output disagree on at least this
    # share of the attempts where both decided, and at least this many times.
    grader_conflict_rate: float = 0.3
    grader_min_conflicts: int = 2
    # Inverted: the point-biserial is at or below this, over at least this many models, with at least two models
    # passing and two failing, and the failing models' pass rate on the rest of the pillar is at least
    # `inverted_gap` above the passing models' (so chance orderings among near-equal models don't count).
    inverted_r: float = -0.3
    inverted_min_models: int = 4
    inverted_gap: float = 0.15
    # Discrimination: a 2PL IRT fit needs at least this many models; below it, point-biserial only.
    irt_min_models: int = DEFAULT_MIN_MODELS
    irt_nodes: int = DEFAULT_NODES
    # Spread: a model is at the ceiling (floor) at or above (below) these scores; a pillar has a ceiling (floor)
    # effect when at least `effect_share` of its models, or of its items, sit there.
    ceiling: float = 0.9
    floor: float = 0.1
    effect_share: float = 0.5
    # Fairness: a failure concentrated on one vendor counts when models from at least this many other vendors passed.
    fairness_min_other_vendors: int = 2
    # Fairness, across items: a check id is audited as one signature when it recurs in this many items; a vendor is
    # flagged when it fails a signature at least `fairness_margin` more often than other vendors, beyond its gap on
    # the pillar's other checks, and the difference's interval excludes zero.
    fairness_min_items: int = 3
    fairness_margin: float = 0.15
    # Samples of model output for human review, per flagged item, and their length.
    samples: int = 3
    sample_chars: int = 800
    # Bootstrap resamples for the spread report's intervals (None: scoring's default, so numbers match `score`).
    resamples: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)
