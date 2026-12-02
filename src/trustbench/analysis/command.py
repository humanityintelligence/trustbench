"""`trustbench analyze`: item analysis, spread, hardening plan and fairness audit over one or more runs.

    trustbench analyze --run runs/pilot
    trustbench analyze --run runs/pilot-a --run runs/pilot-b --out runs/pilot-analysis

Writes `analysis.json` and `analysis.md` to `--out` (default `<first run>/analysis/`). Both hold model outputs from
the runs: keep them with the run's artifacts.

This module only defines arguments at import time; everything else loads when the command runs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--run", action="append", required=True, help="a run directory (repeatable; runs are pooled)")
    p.add_argument("--items", action="append", help="item roots (repeatable; default: the roots the runs recorded)")
    p.add_argument("--holdout", action="append", help="private holdout roots (repeatable)")
    p.add_argument("--out", help="output directory (default <first run>/analysis)")
    p.add_argument("--samples", type=int, default=3, help="sample outputs per flagged item (default 3; 0 for none)")
    p.add_argument("--sample-chars", type=int, default=800, help="characters kept per sample output (default 800)")
    p.add_argument("--top", type=int, default=25, help="entries per section in analysis.md (default 25)")
    p.add_argument("--easy-threshold", type=float, help="family too easy at or above this pass rate (default 0.9)")
    p.add_argument("--hard-threshold", type=float, help="family too hard at or below this pass rate (default 0.1)")
    p.add_argument("--min-models", type=int, help="models needed for an 'every model' flag (default 2)")
    p.add_argument("--irt-min-models", type=int, help="models needed for a 2PL IRT fit (default 20)")
    p.add_argument("--resamples", type=int, help="bootstrap resamples for the spread report (default: scoring's)")
    p.add_argument("--no-spread", action="store_true", help="skip the spread report (it rescores the runs)")


def run(args: argparse.Namespace) -> int:
    from trustbench.analysis.config import AnalysisConfig
    from trustbench.analysis.data import load_runs
    from trustbench.analysis.pipeline import analyze
    from trustbench.analysis.report import to_json, to_markdown

    dataset = load_runs(args.run, items=args.items, holdout=args.holdout)
    overrides = {
        "easy_threshold": args.easy_threshold,
        "hard_threshold": args.hard_threshold,
        "min_models": args.min_models,
        "irt_min_models": args.irt_min_models,
        "resamples": args.resamples,
    }
    config = AnalysisConfig(
        samples=max(0, args.samples),
        sample_chars=args.sample_chars,
        **{k: v for k, v in overrides.items() if v is not None},
    )
    analysis = analyze(dataset, config, spread=not args.no_spread)
    out = Path(args.out) if args.out else Path(args.run[0]) / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    with_samples = config.samples > 0
    (out / "analysis.json").write_text(
        json.dumps(to_json(analysis, samples=with_samples), indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out / "analysis.md").write_text(to_markdown(analysis, top=args.top, samples=with_samples), encoding="utf-8")

    counts = analysis.flag_counts()
    print(
        f"{len(analysis.items)} items, {len(dataset.models)} models; flags: "
        + ", ".join(f"{name} {n}" for name, n in counts.items())
    )
    if analysis.spread.headline:
        print(f"headline: {analysis.spread.headline.plain}")
    for s in analysis.spread.pillars:
        print(f"{s.scope} ({s.split}): {s.plain}")
    print(
        f"hardening proposals: {len(analysis.hardening.proposals)}; fairness: {len(analysis.fairness.items)} item(s), "
        f"{len(analysis.fairness.systematic)} systematic"
    )
    print(f"wrote {out / 'analysis.json'} and {out / 'analysis.md'} (model outputs inside: keep with the run)")
    return 0
