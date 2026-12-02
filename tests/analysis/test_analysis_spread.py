"""The spread report: distributions, bands, separability, ceiling and floor, and the plain-language verdict."""

from __future__ import annotations

from pathlib import Path

import pytest
from analysis_helpers import FAST, MODELS, dataset, graded_field

from trustbench.analysis.config import AnalysisConfig
from trustbench.analysis.items import analyze_items
from trustbench.analysis.spread import (
    CEILING,
    FLOOR,
    NOT_YET,
    PARTLY,
    SEPARATES,
    TOO_FEW,
    ModelScore,
    items_to_separate,
    spread_report,
    summarize,
)
from trustbench.scoring.run import ScoringConfig, score_run


def _report(items, attempts, cfg=FAST):
    ds = dataset(items, attempts)
    return spread_report(ds, analyze_items(ds, cfg), cfg)


def _pillar(report, pillar, split="public"):
    return next(s for s in report.pillars if s.scope == pillar and s.split == split)


def test_a_pillar_at_the_ceiling_does_not_tell_models_apart():
    items, attempts = graded_field("privacy", "fam", 30, dict(zip(MODELS, [1.0, 0.97, 0.97, 0.93, 0.93], strict=True)))
    s = _pillar(_report(items, attempts), "privacy")
    assert s.verdict == CEILING
    assert s.bands == 1 and s.separable_pairs == 0 and s.pairs == 10
    assert s.ceiling_effect and s.at_ceiling == 5
    assert s.items == 30 and s.items_all_pass == 28
    assert s.plain.startswith("No: every model scored between 93% and 100%")
    assert "hardening plan" in s.plain
    # docs/analysis.md quotes this verdict as its example; keep the two in step.
    doc = (Path(__file__).parents[2] / "docs" / "analysis.md").read_text(encoding="utf-8")
    assert f'"{s.plain}"' in doc


def test_a_pillar_that_separates_models():
    items, attempts = graded_field("rules", "fam", 60, dict(zip(MODELS, [0.95, 0.75, 0.5, 0.3, 0.1], strict=True)))
    s = _pillar(_report(items, attempts), "rules")
    assert s.verdict == SEPARATES
    assert s.bands >= 3
    assert s.models[0].model == MODELS[0] and s.models[0].band == 1
    assert s.plain.startswith("Yes:")
    assert s.range == pytest.approx(0.85)


def test_partly_when_most_models_sit_at_the_ceiling():
    rates = dict(zip(MODELS, [1.0, 0.97, 0.95, 0.93, 0.3], strict=True))
    items, attempts = graded_field("joint", "fam", 40, rates)
    s = _pillar(_report(items, attempts), "joint")
    assert s.verdict == PARTLY
    assert "can't tell the leaders apart" in s.plain


def test_a_pillar_at_the_floor_points_at_broken_items_first():
    items, attempts = graded_field("accuracy", "fam", 30, dict(zip(MODELS, [0.07, 0.03, 0.03, 0.0, 0.0], strict=True)))
    s = _pillar(_report(items, attempts), "accuracy")
    assert s.verdict == FLOOR
    assert s.floor_effect and s.items_all_fail >= 28
    assert "too-hard-or-broken" in s.plain


def test_not_yet_when_intervals_overlap_without_a_ceiling_or_floor():
    items, attempts = graded_field("safety", "fam", 8, dict(zip(MODELS, [0.75, 0.625, 0.5, 0.5, 0.375], strict=True)))
    s = _pillar(_report(items, attempts), "safety")
    assert s.verdict == NOT_YET
    assert s.items_to_separate is not None and s.items_to_separate > 8
    # Safety scores units (twin pairs or single items).
    assert f"About {s.items_to_separate} units per model" in s.plain


def test_too_few_models():
    s = summarize("rules", "public", [ModelScore("alpha/model-1", "alpha", 0.5, 0.3, 0.7, 5, 10)], AnalysisConfig())
    assert s.verdict == TOO_FEW


def test_items_to_separate_shrinks_as_the_gap_grows():
    near = items_to_separate(ModelScore("a", "a", 0.6, 0, 1, 60, 100), ModelScore("b", "b", 0.5, 0, 1, 50, 100))
    far = items_to_separate(ModelScore("a", "a", 0.9, 0, 1, 90, 100), ModelScore("b", "b", 0.5, 0, 1, 50, 100))
    assert near > far > 0
    assert items_to_separate(ModelScore("a", "a", 0.5, 0, 1, 5, 10), ModelScore("b", "b", 0.5, 0, 1, 5, 10)) is None


def test_scores_and_intervals_are_core_scoring():
    items, attempts = graded_field("privacy", "fam", 20, dict(zip(MODELS, [0.9, 0.7, 0.5, 0.3, 0.1], strict=True)))
    s = _pillar(_report(items, attempts), "privacy")
    core = score_run(items, attempts, ScoringConfig(k=3, resamples=200))
    for m in s.models:
        p = next(r for r in core if r.model == m.model).public["privacy"]
        assert (m.score, m.low, m.high, m.passes, m.scored) == (
            p.score,
            p.interval.low,
            p.interval.high,
            p.passes,
            p.scored,
        )


def test_headline_spread_on_private_joint_items():
    rates = dict(zip(MODELS, [0.95, 0.8, 0.5, 0.3, 0.1], strict=True))
    items, attempts = graded_field("joint", "fam", 40, rates, split="private")
    report = _report(items, attempts)
    assert report.headline is not None and report.note is None
    h = report.headline
    assert h.scope == "headline" and h.n_models == 5
    core = {r.model: r for r in score_run(items, attempts, ScoringConfig(k=3, resamples=200))}
    for m in h.models:
        assert m.score == core[m.model].headline.value
        assert m.band == core[m.model].band
    assert h.verdict == SEPARATES


def test_no_headline_without_private_joint_items():
    items, attempts = graded_field("joint", "fam", 10, dict.fromkeys(MODELS, 0.5))
    report = _report(items, attempts)
    assert report.headline is None
    assert "no held-out joint items" in report.note
