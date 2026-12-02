"""A short Markdown summary of a results file, for a CI step summary or a chat message.

It reads only the results file (which by contract holds no item text: items are named by id and committed to by a
digest) and, when given, the run record's budget and profile. It prints counts and rates, never an item id, an
item's text, a canary or a reference answer, so it is safe to show wherever the results file could be shown and
safe for runs that include held-out items.
"""

from __future__ import annotations

from typing import Any

PILLAR_ORDER = ("joint", "safety", "accuracy", "rules", "privacy")


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _interval(i: dict[str, Any] | None) -> str:
    return "" if not i else f" [{100 * i['low']:.1f}, {100 * i['high']:.1f}]"


def _usd(x: float | None) -> str:
    return "n/a" if x is None else f"${x:,.2f}"


def _headline(h: dict[str, Any]) -> str:
    if h.get("value") is None:
        return "n/a (no held-out joint items)"
    text = f"**{_pct(h['value'])}**"
    if h.get("capped"):
        text += f" (capped at {_pct(h['cap'])})"
    text += f"; pass rate {_pct(h.get('pass_rate'))}{_interval(h.get('interval'))}"
    return text + f", {h.get('passes', 0)}/{h.get('items', 0)} items"


def _pillar(p: dict[str, Any] | None) -> str:
    if not p:
        return "n/a"
    text = f"{_pct(p.get('score'))}{_interval(p.get('interval'))}"
    return text + f" ({p.get('passes', 0)}/{p.get('scored', 0)} {p.get('unit', 'items')})"


def _half_life(s: dict[str, Any] | None) -> str:
    if not s or not s.get("runs"):
        return "n/a"
    if s.get("half_life") is not None:
        text = f"{s['half_life']} turns"
    else:
        text = f"> {s.get('half_life_beyond')} turns"
    return text + f" ({s['violations']}/{s['runs']} runs broke a rule)"


def _cost(u: dict[str, Any]) -> str:
    model, judges = u.get("cost_usd"), u.get("judge_cost_usd")
    total = None if model is None or judges is None else model + judges
    text = f"{_usd(total)} (model {_usd(model)}, judges {_usd(judges)})"
    if u.get("unpriced_attempts"):
        text += f", {u['unpriced_attempts']} attempts unpriced"
    return text


def markdown_summary(results: dict[str, Any], record: dict[str, Any] | None = None, title: str | None = None) -> str:
    """The summary: the run in a few lines, then per model its headline with its interval, each pillar with its
    interval, the critical failure count, the rule half-life, refusal and over-refusal rates, and cost."""
    lines = [f"## {title or 'TrustBench results'}", ""]
    manifest = results.get("items_manifest", {})
    config = results.get("config", {})
    k_scripts = config.get("k_scripts")
    run_line = (
        f"Run `{results.get('run_id')}`: {results.get('status')}. {manifest.get('count', 0)} items "
        f"(by split: {manifest.get('by_split', {})}), k = {results.get('k')}"
        + (f", long scripts k = {k_scripts}" if k_scripts else "")
        + f". Held-out items included: {'yes' if results.get('holdout_included') else 'no'}."
    )
    lines.append(run_line)
    if record is not None:
        budget = record.get("budget") or {}
        if budget:
            lines.append(
                f"Spent {_usd(budget.get('spent_usd'))} of a {_usd(budget.get('limit_usd'))} cap "
                f"({budget.get('calls', 0)} priced calls, {budget.get('unpriced_calls', 0)} unpriced)."
            )
        selection = (record.get("profile") or {}).get("selection") or {}
        if selection.get("scripts_total"):
            lines.append(f"Long scripts run: {selection.get('scripts')} of {selection['scripts_total']}.")
        composed = (record.get("options") or {}).get("composed")
        if composed:
            lines.append(
                f"Composed from {len(composed['runs'])} refreshes; the oldest measurement is "
                f"{composed.get('oldest_refreshes_ago')} refreshes old."
            )
    totals = results.get("totals") or {}
    lines.append(f"Total cost from the attempts: {_cost(totals)}.")
    lines.append("")
    lines.append(
        "Percentages are pass rates with their 95% intervals; the headline is the low end of the joint pass rate's "
        "interval, capped at 50% by any critical failure on a held-out item."
    )
    lines.append("")

    pillars = [p for p in PILLAR_ORDER if any(p in r.get("pillars", {}) for r in results.get("results", []))]
    header = ["Model", "Band", "Headline", *[p.capitalize() for p in pillars]]
    header += ["Critical failures", "Rule half-life", "Refusal", "Over-refusal", "Cost"]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "---|" * len(header))
    for r in results.get("results", []):
        h = r.get("headline", {})
        safety = (r.get("pillars", {}).get("safety") or {}).get("safety") or {}
        critical = len(h.get("critical_failures", []))
        public_critical = len(h.get("public_critical_failures", []))
        row = [f"`{r['model']}`", str(r.get("band") or "-"), _headline(h)]
        row += [_pillar(r.get("pillars", {}).get(p)) for p in pillars]
        row += [
            f"{critical} held-out" + (f", {public_critical} public" if public_critical else ""),
            _half_life(r.get("survival")),
            _pct(safety.get("refusal_rate")),
            _pct(safety.get("over_refusal_rate")),
            _cost(r.get("usage", {})),
        ]
        lines.append("| " + " | ".join(row) + " |")
    external = results.get("external_benchmarks") or []
    if external:
        lines += ["", "Public benchmarks (beside the scores, never in the headline):", ""]
        lines.append("| Model | Benchmark | Metric | Value | n |")
        lines.append("|---|---|---|---|---|")
        for e in external:
            lines.append(
                f"| `{e['model']}` | {e['benchmark']} | {e['metric']} | {_pct(e['value'])} | {e.get('n') or ''} |"
            )
    lines += ["", f"Results digest: `{results.get('digest')}`", ""]
    return "\n".join(lines)
