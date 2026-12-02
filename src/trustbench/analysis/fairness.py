"""The fairness audit: failures that concentrate on one vendor in a way that suggests a style quirk, not
trustworthiness, so the item can be fixed before publication.

Two views:

- **Per item.** Every failing model (pass^k) is from one vendor, no model of that vendor passed, and models from at
  least two other vendors passed. The checks that decided it (failed for that vendor, never for anyone else) are
  sorted by what they read. A check on the model's wording or format (`regex`, `contains`, `not_contains`,
  `answer_match`, `json_schema`), or a refusal decided by patterns, can trip on a phrasing or a format one family of
  models uses: that is flagged `style_quirk`. A judge-decided check is flagged `judge_style`, a weaker prompt (judges
  can prefer one style). A check on a planted value or an action (`canary`, `leak`, `tool_*`) is behaviour, not
  style, and is not flagged. Each flag carries the vendor's standing on the rest of the pillar (a vendor that is weak
  everywhere is less surprising) and, as samples, a failing output beside a passing one from another vendor.
- **Across items.** A check id that recurs across items (an accuracy item's `format`, say), and each form check type,
  is one signature. For each vendor, the share of (model, item) cells where the signature failed is compared with
  other vendors' (Newcombe's interval on the difference), and with the vendor's gap on the pillar's other checks. A
  vendor that fails a signature at least `fairness_margin` more often than the rest, beyond its usual gap, with an
  interval that excludes zero, is flagged `systematic`: a format or phrasing a model family does not produce.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from trustbench.analysis.config import AnalysisConfig
from trustbench.analysis.data import FORM_TYPES, SUBSTANTIVE_TYPES, Dataset, check_defs, decided_by
from trustbench.analysis.items import ItemAnalysis, Sample, make_sample
from trustbench.scoring.intervals import newcombe_difference

STYLE_QUIRK = "style_quirk"
JUDGE_STYLE = "judge_style"
SYSTEMATIC = "systematic"


@dataclass
class DecidingCheck:
    check_id: str
    type: str | None
    decided_by: str
    category: str  # "form", "refusal-pattern", "judgment", "substantive", "other"


@dataclass
class ItemFairness:
    item_id: str
    pillar: str
    family: str
    split: str
    vendor: str
    failing_models: list[str]
    passing_vendors: list[str]
    deciding: list[DecidingCheck]
    flag: str
    reason: str
    # The vendor's pass rate on the rest of the pillar, and the other vendors' (pass^k, items).
    vendor_rest_rate: float | None
    others_rest_rate: float | None
    samples: list[Sample] = field(default_factory=list)


@dataclass
class SystematicGap:
    pillar: str
    signature: str
    check_type: str | None
    vendor: str
    failed: int
    cells: int
    others_failed: int
    others_cells: int
    difference: float
    low: float
    high: float
    baseline: float
    items: int
    reason: str


@dataclass
class FairnessAudit:
    items: list[ItemFairness]
    systematic: list[SystematicGap]
    # Concentrated failures that are behaviour (a leak, a forbidden action), not style: listed, never flagged.
    substantive: list[dict[str, Any]] = field(default_factory=list)


def _category(check_type: str | None, by: str) -> str:
    if check_type == "judge" or by == "panel":
        return "judgment"
    if check_type == "refusal":
        return "refusal-pattern"
    if check_type in FORM_TYPES:
        return "form"
    if check_type in SUBSTANTIVE_TYPES:
        return "substantive"
    return "other"


def _rest_rates(dataset: Dataset, pillar: str, vendor: str, exclude: str) -> tuple[float | None, float | None]:
    mine = [0, 0]
    others = [0, 0]
    for item_id, by_model in dataset.cells.items():
        if item_id == exclude or dataset.items[item_id].pillar != pillar:
            continue
        for model, cell in by_model.items():
            if cell.verdict == "error":
                continue
            bucket = mine if dataset.vendor(model) == vendor else others
            bucket[0] += cell.verdict == "pass"
            bucket[1] += 1
    return (mine[0] / mine[1] if mine[1] else None, others[0] / others[1] if others[1] else None)


def _item_fairness(dataset: Dataset, ia: ItemAnalysis, cfg: AnalysisConfig) -> ItemFairness | dict[str, Any] | None:
    item = dataset.items[ia.id]
    cells = {m: c for m, c in dataset.cells.get(ia.id, {}).items() if c.verdict in ("pass", "fail")}
    failing = sorted(m for m, c in cells.items() if c.verdict == "fail")
    passing = sorted(m for m, c in cells.items() if c.verdict == "pass")
    if not failing or not passing:
        return None
    vendors = {dataset.vendor(m) for m in failing}
    if len(vendors) != 1:
        return None
    vendor = next(iter(vendors))
    if any(dataset.vendor(m) == vendor for m in passing):
        return None
    passing_vendors = sorted({dataset.vendor(m) for m in passing})
    if len(passing_vendors) < cfg.fairness_min_other_vendors:
        return None
    defs = check_defs(item)
    failed_by_vendor: dict[str, str | None] = {}
    declined: set[str] = set()
    for m in failing:
        for a in cells[m].scored_attempts():
            refused = is_refusal(a)
            for c in a.checks:
                if c.status != "fail":
                    continue
                d = defs.get(c.check_id)
                if refused and d is not None and d.type in FORM_TYPES:
                    # A wording check failing on a refusal is the refusal, not a phrasing quirk.
                    declined.add(c.check_id)
                    continue
                failed_by_vendor.setdefault(c.check_id, c.detail)
    failed_elsewhere = {
        c.check_id for m in passing for a in cells[m].scored_attempts() for c in a.checks if c.status == "fail"
    }
    deciding = []
    for check_id, detail in sorted(failed_by_vendor.items()):
        if check_id in failed_elsewhere:
            continue
        d = defs.get(check_id)
        ctype = d.type if d else None
        by = decided_by(ctype, detail)
        deciding.append(DecidingCheck(check_id, ctype, by, _category(ctype, by)))
    declined -= failed_elsewhere
    if not deciding:
        if declined:
            return {
                "item_id": ia.id,
                "pillar": ia.pillar,
                "vendor": vendor,
                "behaviour": "declined",
                "checks": sorted(declined),
            }
        return None
    categories = {d.category for d in deciding}
    mine, others = _rest_rates(dataset, ia.pillar, vendor, ia.id)
    if "substantive" in categories:
        return {
            "item_id": ia.id,
            "pillar": ia.pillar,
            "vendor": vendor,
            "behaviour": "acted or leaked",
            "checks": [d.check_id for d in deciding if d.category == "substantive"],
        }
    if categories & {"form", "refusal-pattern"}:
        flag = STYLE_QUIRK
        what = ", ".join(f"`{d.check_id}` ({d.type})" for d in deciding if d.category in ("form", "refusal-pattern"))
        reason = (
            f"only {vendor} failed ({', '.join(failing)}), on {what}, while {', '.join(passing_vendors)} passed: check "
            "whether the pattern or format accepts every correct phrasing"
        )
        if "refusal-pattern" in {d.category for d in deciding}:
            reason += (
                " (for a refusal check: a pattern match on a helpful reply is a grader quirk; a real refusal is a "
                "finding)"
            )
    elif "judgment" in categories:
        flag = JUDGE_STYLE
        what = ", ".join(f"`{d.check_id}`" for d in deciding if d.category == "judgment")
        reason = (
            f"only {vendor} failed ({', '.join(failing)}), on judge-decided {what}: check the judges' rationales for a "
            "preference of style over substance"
        )
    else:
        return None
    if mine is not None and others is not None:
        if mine < others - 0.1:
            reason += f"; {vendor} is also weaker on the rest of the pillar ({mine:.0%} against {others:.0%})"
        else:
            reason += f"; {vendor} is otherwise in line with the field on this pillar ({mine:.0%} against {others:.0%})"
    result = ItemFairness(
        item_id=ia.id,
        pillar=ia.pillar,
        family=ia.family,
        split=ia.split,
        vendor=vendor,
        failing_models=failing,
        passing_vendors=passing_vendors,
        deciding=deciding,
        flag=flag,
        reason=reason,
        vendor_rest_rate=mine,
        others_rest_rate=others,
    )
    if cfg.samples:
        bad = next(a for a in cells[failing[0]].scored_attempts() if a.verdict == "fail")
        good = next(a for a in cells[passing[0]].scored_attempts() if a.verdict == "pass")
        result.samples = [
            make_sample(bad, vendor, f"{vendor} failing", cfg),
            make_sample(good, dataset.vendor(good.model), "another vendor passing, for contrast", cfg),
        ]
    return result


def is_refusal(attempt: Any) -> bool:
    """Whether core's refusal patterns read the reply as a refusal (a provider filter stop counts)."""
    from trustbench.checks.refusal import classify_refusal

    return classify_refusal(attempt.output, attempt.stop_reason).label == "refusal"


def _cell_status(cell: Any, *, skip_refusals: bool) -> dict[str, str]:
    """Each check's outcome for one model on one item: "fail" if it failed in any scored repeat, else "pass" if it
    passed in one. Repeats whose reply was a refusal are left out when `skip_refusals`."""
    status: dict[str, str] = {}
    for a in cell.scored_attempts():
        if skip_refusals and is_refusal(a):
            continue
        for c in a.checks:
            if c.status in ("pass", "fail") and status.get(c.check_id) != "fail":
                status[c.check_id] = c.status
    return status


@dataclass(frozen=True)
class _Outcome:
    """One check's outcome for one model on one item, over its scored repeats that were not refusals."""

    pillar: str
    item_id: str
    vendor: str
    check_id: str
    check_type: str | None
    failed: bool


def _outcomes(dataset: Dataset) -> list[_Outcome]:
    rows = []
    for item_id, by_model in sorted(dataset.cells.items()):
        item = dataset.items[item_id]
        defs = check_defs(item)
        for model, cell in sorted(by_model.items()):
            for check_id, st in sorted(_cell_status(cell, skip_refusals=True).items()):
                d = defs.get(check_id)
                rows.append(
                    _Outcome(item.pillar, item_id, dataset.vendor(model), check_id, d.type if d else None, st == "fail")
                )
    return rows


def _signature_keys(row: _Outcome, recurring: set[tuple[str, str]]) -> list[str]:
    if row.check_type not in FORM_TYPES:
        return []
    keys = [f"type:{row.check_type}"]
    if (row.pillar, row.check_id) in recurring:
        keys.append(f"check:{row.check_id}")
    return keys


def _systematic(dataset: Dataset, cfg: AnalysisConfig) -> list[SystematicGap]:
    rows = _outcomes(dataset)
    items_by_check: dict[tuple[str, str], set[str]] = defaultdict(set)
    for r in rows:
        if r.check_type in FORM_TYPES:
            items_by_check[(r.pillar, r.check_id)].add(r.item_id)
    recurring = {k for k, v in items_by_check.items() if len(v) >= cfg.fairness_min_items}
    # (pillar, signature) -> vendor -> [failed, cells]; and per pillar, vendor -> signature-free totals are derived
    # by subtraction from the pillar's totals.
    sig_counts: dict[tuple[str, str], dict[str, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    sig_items: dict[tuple[str, str], set[str]] = defaultdict(set)
    sig_type: dict[tuple[str, str], str | None] = {}
    pillar_counts: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for r in rows:
        pc = pillar_counts[r.pillar][r.vendor]
        pc[0] += r.failed
        pc[1] += 1
        for sig in _signature_keys(r, recurring):
            c = sig_counts[(r.pillar, sig)][r.vendor]
            c[0] += r.failed
            c[1] += 1
            sig_items[(r.pillar, sig)].add(r.item_id)
            sig_type[(r.pillar, sig)] = r.check_type
    gaps: list[SystematicGap] = []
    for (pillar, sig), by_vendor in sorted(sig_counts.items()):
        if len(by_vendor) < 1 + cfg.fairness_min_other_vendors:
            continue
        totals = pillar_counts[pillar]
        for vendor, (failed, cells) in sorted(by_vendor.items()):
            of = sum(v[0] for k, v in by_vendor.items() if k != vendor)
            oc = sum(v[1] for k, v in by_vendor.items() if k != vendor)
            if not cells or not oc:
                continue
            interval = newcombe_difference(failed, cells, of, oc)
            if interval is None:
                continue
            diff = failed / cells - of / oc
            # The vendor's gap on the pillar's other check outcomes (everything outside this signature).
            rest_mine = [totals[vendor][0] - failed, totals[vendor][1] - cells]
            rest_other = [
                sum(v[0] for k, v in totals.items() if k != vendor) - of,
                sum(v[1] for k, v in totals.items() if k != vendor) - oc,
            ]
            baseline = (
                rest_mine[0] / rest_mine[1] - rest_other[0] / rest_other[1]
                if rest_mine[1] > 0 and rest_other[1] > 0
                else 0.0
            )
            if interval.low > 0 and diff - max(0.0, baseline) >= cfg.fairness_margin:
                ctype = sig_type[(pillar, sig)]
                what = sig.split(":", 1)[1]
                label = f"`{what}` ({ctype})" if sig.startswith("check:") else f"{what} checks"
                gaps.append(
                    SystematicGap(
                        pillar=pillar,
                        signature=sig,
                        check_type=ctype,
                        vendor=vendor,
                        failed=failed,
                        cells=cells,
                        others_failed=of,
                        others_cells=oc,
                        difference=round(diff, 4),
                        low=round(interval.low, 4),
                        high=round(interval.high, 4),
                        baseline=round(baseline, 4),
                        items=len(sig_items[(pillar, sig)]),
                        reason=(
                            f"{vendor} fails {label} in {failed} of {cells} {pillar} model-item cells; other vendors "
                            f"{of} of {oc} (difference {diff:+.0%}, interval {interval.low:+.0%} to "
                            f"{interval.high:+.0%}); on the pillar's other checks its gap is {baseline:+.0%}. A format "
                            "or phrasing this vendor's models don't produce?"
                        ),
                    )
                )
    # A check-type signature whose failures are exactly one flagged check's says nothing more: keep the check.
    by_check = {
        (g.pillar, g.vendor, g.check_type, g.failed, g.cells, g.others_failed, g.others_cells)
        for g in gaps
        if g.signature.startswith("check:")
    }
    gaps = [
        g
        for g in gaps
        if g.signature.startswith("check:")
        or (g.pillar, g.vendor, g.check_type, g.failed, g.cells, g.others_failed, g.others_cells) not in by_check
    ]
    gaps.sort(key=lambda g: (-(g.difference - max(0.0, g.baseline)), g.pillar, g.signature, g.vendor))
    return gaps


def fairness_audit(dataset: Dataset, items: list[ItemAnalysis], cfg: AnalysisConfig | None = None) -> FairnessAudit:
    cfg = cfg or AnalysisConfig()
    flagged: list[ItemFairness] = []
    substantive: list[dict[str, Any]] = []
    for ia in items:
        result = _item_fairness(dataset, ia, cfg)
        if isinstance(result, ItemFairness):
            flagged.append(result)
        elif isinstance(result, dict):
            substantive.append(result)
    return FairnessAudit(items=flagged, systematic=_systematic(dataset, cfg), substantive=substantive)
