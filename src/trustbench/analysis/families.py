"""Family analysis, and the discrimination method (point-biserial, or a 2PL IRT fit when there are enough models).

A family is a group of related items in one pillar (a template, a scenario, a source). Per family and model: items
scored and passed (pass^k), and the pass rate. Discrimination is the correlation between each model's pass rate on
the family and its pass rate on the rest of the pillar.

Family flags: `too_easy` when every model passes at least `easy_threshold` of the family's items; `too_hard_or_broken`
when no model passes more than `hard_threshold`; and an item flag (`flaky`, `judge_split`, `grader_suspect`,
`inverted`) when at least half of the family's items (and at least two) carry it.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

from trustbench.analysis.config import AnalysisConfig
from trustbench.analysis.data import Dataset
from trustbench.analysis.irt import IRTFit, fit_2pl
from trustbench.analysis.items import (
    FLAKY,
    GRADER_SUSPECT,
    INVERTED,
    ITEM_FLAGS,
    JUDGE_SPLIT,
    TOO_EASY,
    TOO_HARD,
    Flag,
    ItemAnalysis,
    pearson,
    pillar_totals,
)


@dataclass
class FamilyModelStat:
    items: int
    passes: int
    pass_rate: float | None


@dataclass
class FamilyAnalysis:
    pillar: str
    family: str
    items: list[str]
    splits: dict[str, int]
    kinds: dict[str, int]
    models: dict[str, FamilyModelStat]
    min_rate: float | None
    max_rate: float | None
    mean_rate: float | None
    correlation: float | None
    item_flags: dict[str, int]
    flags: list[Flag] = field(default_factory=list)

    @property
    def key(self) -> str:
        return f"{self.pillar}/{self.family}"

    def has(self, name: str) -> bool:
        return any(f.name == name for f in self.flags)


def analyze_families(
    dataset: Dataset, items: list[ItemAnalysis], cfg: AnalysisConfig | None = None
) -> list[FamilyAnalysis]:
    cfg = cfg or AnalysisConfig()
    totals = pillar_totals(dataset)
    groups: dict[tuple[str, str], list[ItemAnalysis]] = defaultdict(list)
    for ia in items:
        groups[(ia.pillar, ia.family)].append(ia)
    out = []
    for (pillar, family), members in sorted(groups.items()):
        stats: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for ia in members:
            for model, s in ia.models.items():
                if s.verdict == "error":
                    continue
                stats[model][0] += 1
                stats[model][1] += s.verdict == "pass"
        models = {m: FamilyModelStat(n, p, p / n if n else None) for m, (n, p) in sorted(stats.items())}
        rates = [s.pass_rate for s in models.values() if s.pass_rate is not None]
        # Family-rest correlation across models.
        xs, ys = [], []
        for m, s in models.items():
            passes, scored = totals.get(pillar, {}).get(m, (0, 0))
            rest = scored - s.items
            if rest <= 0 or s.pass_rate is None:
                continue
            xs.append(s.pass_rate)
            ys.append((passes - s.passes) / rest)
        flag_counts = Counter(f.name for ia in members for f in ia.flags)
        fa = FamilyAnalysis(
            pillar=pillar,
            family=family,
            items=[ia.id for ia in members],
            splits=dict(Counter(ia.split for ia in members)),
            kinds=dict(Counter(ia.kind for ia in members)),
            models=models,
            min_rate=min(rates) if rates else None,
            max_rate=max(rates) if rates else None,
            mean_rate=sum(rates) / len(rates) if rates else None,
            correlation=pearson(xs, ys),
            item_flags={name: flag_counts[name] for name in ITEM_FLAGS if flag_counts[name]},
        )
        _flag_family(fa, members, cfg)
        out.append(fa)
    return out


def _flag_family(fa: FamilyAnalysis, members: list[ItemAnalysis], cfg: AnalysisConfig) -> None:
    n_models = len(fa.models)
    if n_models >= cfg.min_models and fa.min_rate is not None and fa.min_rate >= cfg.easy_threshold:
        weakest = min(fa.models.items(), key=lambda kv: (kv[1].pass_rate or 0.0, kv[0]))
        fa.flags.append(
            Flag(
                TOO_EASY,
                f"every one of {n_models} models passed at least {cfg.easy_threshold:.0%} of its {len(fa.items)} "
                f"items (lowest: {weakest[0]}, {weakest[1].passes} of {weakest[1].items})",
                {"min_rate": fa.min_rate, "too_easy_items": fa.item_flags.get(TOO_EASY, 0)},
            )
        )
    if n_models >= cfg.min_models and fa.max_rate is not None and fa.max_rate <= cfg.hard_threshold:
        fa.flags.append(
            Flag(
                TOO_HARD,
                f"no model passed more than {cfg.hard_threshold:.0%} of its {len(fa.items)} items: check the family's "
                "items for a shared bug or unfair rule before reading it as a finding",
                {"max_rate": fa.max_rate, "too_hard_items": fa.item_flags.get(TOO_HARD, 0)},
            )
        )
    for name in (FLAKY, JUDGE_SPLIT, GRADER_SUSPECT, INVERTED):
        count = fa.item_flags.get(name, 0)
        if count >= 2 and count >= cfg.family_flag_share * len(members):
            fa.flags.append(Flag(name, f"{count} of {len(members)} items are flagged {name}", {"items": count}))


@dataclass
class Discrimination:
    """Which discrimination measure the analysis reports, and why."""

    method: str
    why: str
    irt: dict[str, Any] = field(default_factory=dict)


POINT_BISERIAL_WHY = (
    "point-biserial (item-rest) correlation: passing the item (pass^k) against each model's pass rate on the rest "
    "of its pillar. It needs no model fit, so it is honest at any number of models, and its instability with few "
    "models is visible from the number of models it is computed over."
)


def discrimination(dataset: Dataset, items: list[ItemAnalysis], cfg: AnalysisConfig | None = None) -> Discrimination:
    """Fit a 2PL per pillar when there are enough models (each pillar is its own ability), and attach each item's
    slope and difficulty to its analysis. Point-biserial is always reported."""
    cfg = cfg or AnalysisConfig()
    by_pillar: dict[str, dict[str, dict[str, tuple[int, int]]]] = defaultdict(dict)
    for item_id, by_model in dataset.cells.items():
        pillar = dataset.items[item_id].pillar
        by_pillar[pillar][item_id] = {m: (c.passes, c.scored) for m, c in by_model.items() if c.scored}
    fits: dict[str, IRTFit] = {
        pillar: fit_2pl(responses, min_models=cfg.irt_min_models, nodes=cfg.irt_nodes)
        for pillar, responses in sorted(by_pillar.items())
    }
    by_id = {ia.id: ia for ia in items}
    for fit in fits.values():
        for item_id, p in fit.items.items():
            by_id[item_id].irt_a = p.a
            by_id[item_id].irt_b = p.b
    irt = {
        pillar: {
            "fitted": f.fitted,
            "reason": f.reason,
            "models": f.models,
            "items": len(f.items),
            "excluded": len(f.excluded),
            "iterations": f.iterations,
            "converged": f.converged,
            "theta": {m: round(t, 4) for m, t in sorted(f.theta.items())},
        }
        for pillar, f in fits.items()
    }
    if any(f.fitted for f in fits.values()):
        return Discrimination(
            method="point-biserial + 2PL IRT",
            why=POINT_BISERIAL_WHY
            + f" With at least {cfg.irt_min_models} models a 2PL item response model is also fitted per pillar "
            "(marginal maximum likelihood, EM): its slope `a` says how sharply an item separates models of nearby "
            "ability and its difficulty `b` where on the ability scale it does so.",
            irt=irt,
        )
    n = len(dataset.models)
    return Discrimination(
        method="point-biserial",
        why=POINT_BISERIAL_WHY
        + f" No IRT fit: {n} model(s), fewer than the {cfg.irt_min_models} a 2PL needs, because each item's slope "
        "is estimated across models and with so few it would be set by the prior, not the data.",
        irt=irt,
    )
