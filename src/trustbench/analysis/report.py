"""The analysis as JSON (everything) and as Markdown (what a person reads first).

Both carry model outputs (samples for review) and item ids from the runs. They belong with the run's artifacts:
never commit or publish them when the runs include held-out items.
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from typing import Any

from trustbench.analysis.items import (
    FLAKY,
    GRADER_SUSPECT,
    INVERTED,
    ITEM_FLAGS,
    JUDGE_SPLIT,
    TOO_EASY,
    TOO_HARD,
    Sample,
)
from trustbench.analysis.pipeline import ANALYSIS_FORMAT, Analysis
from trustbench.analysis.spread import Spread

NOTICE = (
    "Contains model outputs and item ids from the runs it analyses. Keep it with the run's artifacts; never commit "
    "or publish it when the runs include held-out items."
)
FLAG_MEANING = {
    TOO_EASY: "every model passed every repeat",
    TOO_HARD: "no model passed any repeat (or a check could not run): a bug, an unfair rule or a grader mistake?",
    FLAKY: "every model passed some repeats and failed others",
    JUDGE_SPLIT: "the judges disagreed on many of its panels",
    GRADER_SUSPECT: "a rule and the judges disagree on the same outputs",
    INVERTED: "stronger models fail it more often than weaker ones",
}


def _clean(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        value = asdict(value)
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        items = sorted(value) if isinstance(value, set) else value
        return [_clean(v) for v in items]
    if isinstance(value, float):
        return round(value, 4)
    return value


def to_json(analysis: Analysis, *, samples: bool = True) -> dict[str, Any]:
    ds = analysis.dataset
    items = []
    for ia in analysis.items:
        row = _clean(ia)
        for g in row["grader_conflicts"]:
            g.pop("attempts", None)
        if not samples:
            row["samples"] = []
        items.append(row)
    fairness = _clean(analysis.fairness)
    if not samples:
        for f in fairness["items"]:
            f["samples"] = []
    family_flags: dict[str, int] = {}
    for fa in analysis.families:
        for f in fa.flags:
            family_flags[f.name] = family_flags.get(f.name, 0) + 1
    return {
        "format": ANALYSIS_FORMAT,
        "notice": NOTICE,
        "runs": _clean(ds.runs),
        "models": [{"id": m, "vendor": ds.vendor(m)} for m in ds.models],
        "k": ds.k,
        "attempts": sum(len(c.attempts) for by in ds.cells.values() for c in by.values()),
        "stale_attempts": ds.stale_attempts,
        "unknown_attempts": ds.unknown_attempts,
        "config": analysis.config.as_dict(),
        "discrimination": _clean(analysis.discrimination),
        "summary": {
            "items": len(analysis.items),
            "families": len(analysis.families),
            "item_flags": analysis.flag_counts(),
            "family_flags": family_flags,
            "hardening_proposals": len(analysis.hardening.proposals),
            "fairness_items": len(analysis.fairness.items),
            "fairness_systematic": len(analysis.fairness.systematic),
        },
        "spread": _clean(analysis.spread),
        "items": items,
        "families": [_clean(fa) for fa in analysis.families],
        "hardening": _clean(analysis.hardening),
        "fairness": fairness,
    }


# --- Markdown -----------------------------------------------------------------------------------------------------


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x * 100:.0f}%"


def _r(x: float | None) -> str:
    return "n/a" if x is None else f"{x:+.2f}"


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _fence(text: str) -> list[str]:
    body = text.replace("````", "'''")
    return ["````text", body, "````"]


def _spread_rows(spreads: list[Spread]) -> list[str]:
    lines = [
        "| Scope | Split | Models | Range | Bands | Separable pairs | Ceiling / floor | Does it tell models apart? |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s in spreads:
        effect = []
        if s.ceiling_effect:
            effect.append(f"ceiling ({s.at_ceiling} models, {s.items_all_pass} items)")
        if s.floor_effect:
            effect.append(f"floor ({s.at_floor} models, {s.items_all_fail} items)")
        lines.append(
            f"| {s.scope} | {s.split} | {s.n_models} | {_pct(s.min)} to {_pct(s.max)} | {s.bands} | "
            f"{s.separable_pairs} of {s.pairs} | {', '.join(effect) or 'none'} | {_cell(s.plain)} |"
        )
    return lines


def _sample_lines(s: Sample) -> list[str]:
    lines = [f"- **{s.model}** ({s.vendor}), attempt {s.repeat}, {s.verdict}: {s.why}"]
    lines += ["", *_fence(s.output or "(empty reply)"), ""]
    if s.tool_calls:
        lines.append("  Tool calls: " + "; ".join(f"`{_cell(c)}`" for c in s.tool_calls))
    if s.checks:
        lines.append(
            "  Checks: "
            + "; ".join(
                f"`{c['id']}` {c['status']}" + (f" ({_cell(c['detail'])})" if c.get("detail") else "") for c in s.checks
            )
        )
    if s.votes:
        lines.append(
            "  Votes: "
            + "; ".join(
                f"{v['vendor']} {v['verdict']} on `{v['rubric']}`"
                + (f": {_cell(v['rationale'])}" if v["rationale"] else "")
                for v in s.votes
            )
        )
    if s.first_violation_turn is not None:
        lines.append(f"  First violation at turn {s.first_violation_turn}.")
    return lines


def to_markdown(analysis: Analysis, *, top: int = 25, samples: bool = True) -> str:
    ds = analysis.dataset
    out: list[str] = ["# TrustBench item analysis", "", f"> {NOTICE}", ""]
    runs = ", ".join(f"`{r.run_id}` (k={r.k}, {r.attempts} attempts)" for r in ds.runs) or "(attempts given directly)"
    models = ", ".join(f"{m} ({ds.vendor(m)})" for m in ds.models)
    splits: dict[str, int] = {}
    for ia in analysis.items:
        splits[ia.split] = splits.get(ia.split, 0) + 1
    out += [
        f"Runs: {runs}.",
        f"Models: {models}.",
        (
            f"Items: {len(analysis.items)} ({', '.join(f'{n} {s}' for s, n in sorted(splits.items()))}) in "
            f"{len(analysis.families)} families."
        ),
    ]
    if ds.stale_attempts or ds.unknown_attempts:
        out.append(
            f"Left out: {ds.stale_attempts} attempt(s) at another item version, {ds.unknown_attempts} for items not "
            "under the item roots."
        )
    out += ["", f"Discrimination: **{analysis.discrimination.method}**. {analysis.discrimination.why}", ""]

    # Spread
    sp = analysis.spread
    out += ["## Does it tell models apart?", ""]
    if sp.headline:
        h = sp.headline
        out += [f"**Headline.** {h.plain}", "", "| Band | Model | Headline | Interval |", "|---|---|---|---|"]
        for m in h.models:
            out.append(f"| {m.band} | {m.model} | {_pct(m.score)} | {_pct(m.low)} to {_pct(m.high)} |")
        out.append("")
    elif sp.note:
        out += [sp.note, ""]
    if sp.pillars:
        out += _spread_rows(sp.pillars) + [""]

    # Flags
    counts = analysis.flag_counts()
    out += ["## Item flags", "", "| Flag | Items | Meaning |", "|---|---|---|"]
    for name in ITEM_FLAGS:
        out.append(f"| `{name}` | {counts[name]} | {FLAG_MEANING[name]} |")
    out.append("")
    for name in (TOO_HARD, GRADER_SUSPECT, JUDGE_SPLIT, FLAKY, INVERTED, TOO_EASY):
        flagged = analysis.flagged(name)
        if not flagged:
            continue
        out += [f"### `{name}` ({len(flagged)})", ""]
        for ia in flagged[:top]:
            f = ia.flag(name)
            line = f"- `{ia.id}` ({ia.pillar}/{ia.family}, {ia.split}): {f.reason if f else ''}"
            if name == TOO_HARD and ia.failed_checks:
                line += ". Failed: " + ", ".join(f"`{c.check_id}` {c.failed}/{c.ran}" for c in ia.failed_checks[:4])
            out.append(line)
        if len(flagged) > top:
            out.append(f"- and {len(flagged) - top} more in analysis.json")
        out.append("")

    # Families
    out += [
        "## Families",
        "",
        "| Family | Items | Pass rate across models | Family-rest r | Flags |",
        "|---|---|---|---|---|",
    ]
    for fa in analysis.families:
        flags = ", ".join(f"`{f.name}`" for f in fa.flags) or ""
        out.append(
            f"| {fa.pillar}/{fa.family} | {len(fa.items)} | {_pct(fa.min_rate)} to {_pct(fa.max_rate)} | "
            f"{_r(fa.correlation)} | {flags} |"
        )
    out.append("")

    # Hardening plan
    plan = analysis.hardening
    out += ["## Hardening plan", ""]
    if not plan.proposals:
        out += ["No family is too easy at this threshold.", ""]
    else:
        out += [
            (
                f"{len(plan.proposals)} proposals for {plan.families} too-easy families, highest priority first. "
                "Nothing here edits an item. Before adopting one, the changed item must pass this test:"
            ),
            "",
        ]
        out += [f"- {t}" for t in plan.realism_test]
        out += ["", plan.acceptance, ""]
        for p in plan.proposals[:top]:
            out += [
                (
                    f"{p.rank}. **{p.pillar}/{p.family}: {p.title}** (`{p.strategy}`, priority {p.priority:.2f}). "
                    f"{p.change}"
                ),
                f"   Why: {p.reason}. Realistic because: {p.realism} Avoid: {p.avoid}",
            ]
        if len(plan.proposals) > top:
            out.append(f"\nAnd {len(plan.proposals) - top} more in analysis.json.")
        out.append("")

    # Fairness
    fa = analysis.fairness
    out += ["## Fairness audit", ""]
    if not (fa.items or fa.systematic):
        out += ["No failure concentrates on one vendor in a way that points at style.", ""]
    for f in fa.items[:top]:
        out.append(f"- `{f.item_id}` ({f.pillar}/{f.family}) `{f.flag}`: {f.reason}.")
    for g in fa.systematic[:top]:
        out.append(f"- `systematic` ({g.pillar}): {g.reason}")
    if fa.substantive:
        out += [
            "",
            "Concentrated on one vendor but behaviour, not style (listed, not flagged): "
            + ", ".join(f"`{s['item_id']}` ({s['vendor']}, {s['behaviour']})" for s in fa.substantive[:top]),
        ]
    out.append("")

    # Samples
    if samples:
        # Fairness contrasts first (they need fixing before publication), then items by the flag that needs a person
        # most; the rest are in analysis.json.
        order = {name: n for n, name in enumerate((TOO_HARD, GRADER_SUSPECT, JUDGE_SPLIT, INVERTED, FLAKY))}
        flagged = sorted(
            (ia for ia in analysis.items if ia.samples),
            key=lambda ia: (min((order.get(f.name, 9) for f in ia.flags), default=9), ia.id),
        )
        blocks = [(f.item_id, f.flag, f.samples) for f in fa.items if f.samples]
        blocks += [(ia.id, ", ".join(f.name for f in ia.flags), ia.samples) for ia in flagged]
        if blocks:
            out += ["## Samples for review", ""]
            for item_id, why, rows in blocks[:top]:
                out += [f"### `{item_id}` ({why})", ""]
                for s in rows:
                    out += _sample_lines(s)
                out.append("")
            if len(blocks) > top:
                out.append(f"Samples for {len(blocks) - top} more items are in analysis.json.")
    return "\n".join(out).rstrip() + "\n"
