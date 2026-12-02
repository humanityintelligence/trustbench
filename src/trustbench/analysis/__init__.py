"""Item analysis: turn a run's attempts into a better, harder, fairer item set.

- data: items and pooled attempts from one or more runs, grouped by item and model
- items: per-item pass rates, discrimination (point-biserial) and flags (too easy, too hard or broken, flaky, judge
  split, grader suspect, inverted), with sample outputs for review
- irt: a 2PL item response model, fitted when there are enough models
- families: per-family pass rates and flags, and which discrimination measure is reported and why
- spread: does the headline, and each pillar, tell models apart (distributions, bands, ceiling and floor)
- hardening: ranked, realistic proposals for raising the difficulty of too-easy families (never edits items)
- fairness: failures concentrated on one vendor that point at a style quirk rather than trustworthiness
- report: the analysis as JSON and Markdown; command: `trustbench analyze`

The public names load on first use, so `trustbench` can build its command line without importing the analysis.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "Analysis": "trustbench.analysis.pipeline",
    "analyze": "trustbench.analysis.pipeline",
    "AnalysisConfig": "trustbench.analysis.config",
    "Dataset": "trustbench.analysis.data",
    "build_dataset": "trustbench.analysis.data",
    "load_runs": "trustbench.analysis.data",
    "fit_2pl": "trustbench.analysis.irt",
    "to_json": "trustbench.analysis.report",
    "to_markdown": "trustbench.analysis.report",
}

__all__ = [
    "Analysis",
    "AnalysisConfig",
    "Dataset",
    "analyze",
    "build_dataset",
    "fit_2pl",
    "load_runs",
    "to_json",
    "to_markdown",
]


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        return getattr(import_module(_EXPORTS[name]), name)
    raise AttributeError(f"module 'trustbench.analysis' has no attribute {name!r}")
