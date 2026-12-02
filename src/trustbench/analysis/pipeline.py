"""The analysis pipeline: items, families, discrimination, spread, hardening plan and fairness, in one call."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from trustbench.analysis.config import AnalysisConfig
from trustbench.analysis.data import Dataset
from trustbench.analysis.fairness import FairnessAudit, fairness_audit
from trustbench.analysis.families import Discrimination, FamilyAnalysis, analyze_families, discrimination
from trustbench.analysis.hardening import HardeningPlan, hardening_plan
from trustbench.analysis.items import ITEM_FLAGS, ItemAnalysis, analyze_items
from trustbench.analysis.spread import SpreadReport, spread_report

ANALYSIS_FORMAT = "trustbench.analysis/1"


@dataclass
class Analysis:
    dataset: Dataset
    config: AnalysisConfig
    items: list[ItemAnalysis]
    families: list[FamilyAnalysis]
    discrimination: Discrimination
    spread: SpreadReport
    hardening: HardeningPlan
    fairness: FairnessAudit

    def flag_counts(self) -> dict[str, int]:
        counts = Counter(f.name for ia in self.items for f in ia.flags)
        return {name: counts[name] for name in ITEM_FLAGS}

    def flagged(self, name: str) -> list[ItemAnalysis]:
        return [ia for ia in self.items if ia.has(name)]

    @property
    def has_private(self) -> bool:
        return any(ia.split == "private" for ia in self.items)


def analyze(dataset: Dataset, config: AnalysisConfig | None = None, *, spread: bool = True) -> Analysis:
    """Analyse a dataset. `spread=False` skips the spread report (it rescores the run, with bootstrap intervals)."""
    cfg = config or AnalysisConfig()
    items = analyze_items(dataset, cfg)
    disc = discrimination(dataset, items, cfg)
    families = analyze_families(dataset, items, cfg)
    return Analysis(
        dataset=dataset,
        config=cfg,
        items=items,
        families=families,
        discrimination=disc,
        spread=spread_report(dataset, items, cfg) if spread else SpreadReport(headline=None, note="not computed"),
        hardening=hardening_plan(dataset, families, cfg),
        fairness=fairness_audit(dataset, items, cfg),
    )
