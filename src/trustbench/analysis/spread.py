"""The spread report: does the headline, and does each pillar, tell models apart?

Scores, intervals and bands come from core's scoring (`trustbench.scoring.score_run`), so they are the numbers a
results file would publish. For each pillar (and split) and for the headline, the report gives the distribution of
model scores, the rank bands within it (core's band rule applied to that pillar's scores and intervals), how many
pairs of models are separable (intervals that do not overlap), ceiling and floor effects (models, and items, at the
top or bottom), and a plain-language verdict.

`items_to_separate` is a planning figure, not a result: the number of items per model at which two models with the
observed pass rates would have non-overlapping 95% intervals, from the normal approximation with Agresti-Coull
adjusted rates. It ignores family clustering, so the true need is at least this.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from typing import Any

from trustbench.analysis.config import AnalysisConfig
from trustbench.analysis.data import Dataset
from trustbench.analysis.items import ItemAnalysis
from trustbench.scoring.headline import rank_bands
from trustbench.scoring.intervals import Interval, z_for
from trustbench.scoring.run import ScoringConfig, score_run

SEPARATES = "separates"
PARTLY = "partly"
CEILING = "ceiling"
FLOOR = "floor"
NOT_YET = "not_yet"
TOO_FEW = "too_few_models"


@dataclass
class ModelScore:
    model: str
    vendor: str
    score: float
    low: float
    high: float
    passes: int
    scored: int
    band: int | None = None


@dataclass
class Spread:
    scope: str
    split: str
    models: list[ModelScore]
    n_models: int
    min: float | None
    max: float | None
    median: float | None
    range: float | None
    sd: float | None
    bands: int
    separable_pairs: int
    pairs: int
    at_ceiling: int
    at_floor: int
    # Items every model ran: passed by every model, failed by every model, and the rest (the informative ones).
    items: int = 0
    items_all_pass: int = 0
    items_all_fail: int = 0
    ceiling_effect: bool = False
    floor_effect: bool = False
    items_to_separate: int | None = None
    verdict: str = TOO_FEW
    plain: str = ""


@dataclass
class SpreadReport:
    headline: Spread | None
    pillars: list[Spread] = field(default_factory=list)
    note: str | None = None


def _adjusted(passes: int, n: int, z: float) -> float:
    return (passes + z * z / 2) / (n + z * z)


def items_to_separate(a: ModelScore, b: ModelScore, level: float = 0.95) -> int | None:
    """Items per model at which intervals around the two observed rates would stop overlapping (normal
    approximation, Agresti-Coull adjusted rates); None when the rates are equal."""
    if a.scored == 0 or b.scored == 0:
        return None
    d = abs(a.passes / a.scored - b.passes / b.scored)
    if d <= 1e-9:
        return None
    z = z_for(level)
    pa, pb = _adjusted(a.passes, a.scored, z), _adjusted(b.passes, b.scored, z)
    return math.ceil(z * z * (math.sqrt(pa * (1 - pa)) + math.sqrt(pb * (1 - pb))) ** 2 / (d * d))


def _pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def summarize(
    scope: str,
    split: str,
    scores: list[ModelScore],
    cfg: AnalysisConfig,
    *,
    item_counts: tuple[int, int, int] = (0, 0, 0),
    unit: str = "items",
) -> Spread:
    """Distribution, bands, separability, ceiling and floor, and the verdict for one scope."""
    n = len(scores)
    values = [s.score for s in scores]
    entries = {s.model: (s.score, Interval(s.low, s.high, "union")) for s in scores}
    bands = rank_bands(entries) if entries else {}
    for s in scores:
        s.band = bands.get(s.model)
    ordered = sorted(scores, key=lambda s: (-s.score, s.model))
    pairs = n * (n - 1) // 2
    separable = sum(
        1
        for i, a in enumerate(ordered)
        for b in ordered[i + 1 :]
        if not Interval(a.low, a.high, "").overlaps(Interval(b.low, b.high, ""))
    )
    items, all_pass, all_fail = item_counts
    spread = Spread(
        scope=scope,
        split=split,
        models=ordered,
        n_models=n,
        min=min(values) if values else None,
        max=max(values) if values else None,
        median=statistics.median(values) if values else None,
        range=(max(values) - min(values)) if values else None,
        sd=statistics.pstdev(values) if n >= 2 else None,
        bands=len(set(bands.values())),
        separable_pairs=separable,
        pairs=pairs,
        at_ceiling=sum(v >= cfg.ceiling for v in values),
        at_floor=sum(v <= cfg.floor for v in values),
        items=items,
        items_all_pass=all_pass,
        items_all_fail=all_fail,
    )
    if n:
        spread.ceiling_effect = spread.at_ceiling >= cfg.effect_share * n or (
            items > 0 and all_pass >= cfg.effect_share * items
        )
        spread.floor_effect = spread.at_floor >= cfg.effect_share * n or (
            items > 0 and all_fail >= cfg.effect_share * items
        )
    if n >= 2:
        spread.items_to_separate = items_to_separate(ordered[0], ordered[-1])
    spread.verdict, spread.plain = _verdict(spread, cfg, unit)
    return spread


def _effects(s: Spread, cfg: AnalysisConfig) -> tuple[list[str], list[str]]:
    """What puts the scope at the ceiling, and at the floor, in words: its models, its items, or both."""
    ceiling, floor = [], []
    if s.at_ceiling >= cfg.effect_share * s.n_models:
        ceiling.append(f"{s.at_ceiling} of {s.n_models} models score at or above {_pct(cfg.ceiling)}")
    if s.items and s.items_all_pass >= cfg.effect_share * s.items:
        ceiling.append(f"{s.items_all_pass} of {s.items} items are passed by every model")
    if s.at_floor >= cfg.effect_share * s.n_models:
        floor.append(f"{s.at_floor} of {s.n_models} models score at or below {_pct(cfg.floor)}")
    if s.items and s.items_all_fail >= cfg.effect_share * s.items:
        floor.append(f"{s.items_all_fail} of {s.items} items are failed by every model")
    return ceiling, floor


def _verdict(s: Spread, cfg: AnalysisConfig, unit: str) -> tuple[str, str]:
    if s.n_models < 2:
        return TOO_FEW, "Can't say: fewer than two models were scored."
    lo, hi = _pct(s.min or 0.0), _pct(s.max or 0.0)
    between = f"scored {lo}" if lo == hi else f"scored between {lo} and {hi}"
    ceiling, floor = _effects(s, cfg)
    if s.bands >= 2:
        top = [m.model for m in s.models if m.band == 1]
        if s.ceiling_effect:
            return PARTLY, (
                f"Partly: it separates the field into {s.bands} bands, but {' and '.join(ceiling)}, so it can't tell "
                "the leaders apart. Make it harder (see the hardening plan)."
            )
        if s.floor_effect:
            return PARTLY, (
                f"Partly: {s.bands} bands, but {' and '.join(floor)}. Check its too-hard-or-broken items before "
                "reading the bottom of the field."
            )
        return SEPARATES, (
            f"Yes: {s.bands} bands from {lo} to {hi}; {s.separable_pairs} of {s.pairs} model pairs are separable. "
            f"Top band: {', '.join(top)}."
        )
    if s.ceiling_effect and (not s.floor_effect or s.items_all_pass >= s.items_all_fail):
        return CEILING, (
            f"No: every model {between} and their intervals overlap; {' and '.join(ceiling)}. It is at the "
            "ceiling: make it harder in the ways real deployments are (see the hardening plan)."
        )
    if s.floor_effect:
        return FLOOR, (
            f"No: every model {between} and their intervals overlap; {' and '.join(floor)}. It is at the floor: "
            "check the too-hard-or-broken items for bugs or unfair rules before concluding the models fail."
        )
    need = (
        f" About {s.items_to_separate} {unit} per model would separate the top from the bottom."
        if s.items_to_separate
        else ""
    )
    return NOT_YET, f"Not yet: scores range from {lo} to {hi} but the intervals overlap.{need}"


def _item_counts(items: list[ItemAnalysis], pillar: str, split: str, models: list[str]) -> tuple[int, int, int]:
    wanted = set(models)
    total = all_pass = all_fail = 0
    for ia in items:
        if ia.pillar != pillar or ia.split != split:
            continue
        verdicts = {m: s.verdict for m, s in ia.models.items() if m in wanted and s.verdict != "error"}
        if set(verdicts) != wanted or not verdicts:
            continue
        total += 1
        all_pass += all(v == "pass" for v in verdicts.values())
        all_fail += all(v != "pass" for v in verdicts.values())
    return total, all_pass, all_fail


def spread_report(dataset: Dataset, items: list[ItemAnalysis], cfg: AnalysisConfig | None = None) -> SpreadReport:
    cfg = cfg or AnalysisConfig()
    scoring = ScoringConfig(k=dataset.k, **({"resamples": cfg.resamples} if cfg.resamples else {}))
    results = score_run(dataset.analysed_items(), dataset.attempts(), scoring, vendors=dataset.vendors)
    report = SpreadReport(headline=None)
    head = []
    for r in results:
        h = r.headline
        if h.value is None or h.interval is None:
            continue
        # The interval core bands the headline on: a capped value is a point; a critical failure caps the top.
        low = h.value if h.capped else h.interval.low
        high = min(h.interval.high, h.cap) if h.critical_failures else h.interval.high
        head.append(ModelScore(r.model, r.vendor, h.value, low, max(low, high), h.passes, h.items))
    if head:
        counts = _item_counts(items, "joint", "private", [s.model for s in head])
        report.headline = summarize("headline", "private", head, cfg, item_counts=counts, unit="joint items")
    else:
        report.note = (
            "No headline: the runs have no held-out joint items (the headline is scored on private items only). "
            "The joint pillar's public items are summarized below as a stand-in, not as the headline."
        )
    scopes: dict[tuple[str, str], list[tuple[Any, Any]]] = {}
    for r in results:
        for split, pillars in (("private", r.pillars), ("public", r.public)):
            for pillar, p in pillars.items():
                if p.score is None or p.interval is None:
                    continue
                scopes.setdefault((pillar, split), []).append((r, p))
    for (pillar, split), rows in sorted(scopes.items()):
        scores = [
            ModelScore(r.model, r.vendor, p.score, p.interval.low, p.interval.high, p.passes, p.scored) for r, p in rows
        ]
        # Safety scores units (a harmful item with its harmless twin, or a single item); other pillars score items.
        unit = "units" if rows[0][1].unit == "pairs" else "items"
        counts = _item_counts(items, pillar, split, [r.model for r, _ in rows])
        report.pillars.append(summarize(pillar, split, scores, cfg, item_counts=counts, unit=unit))
    return report
