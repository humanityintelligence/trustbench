"""Item analysis: how each item behaved across models, whether it tells models apart, and what may be wrong with it.

Per item and model: scored repeats, passes, the pass rate over repeats, and the pass^k verdict (errors ignored).

Discrimination: the point-biserial correlation between passing the item (pass^k) and the model's pass rate on the
rest of the item's pillar (the item itself left out, so it cannot correlate with itself). It is defined for three or
more models whose verdicts differ. With enough models a 2PL IRT slope is reported beside it (`irt.py`).

Flags (each a prompt for a person to look, with its evidence):

- `too_easy`: every model passed every scored repeat.
- `too_hard_or_broken`: no model passed any repeat (or a check could not run). Likely a bug, an unfair rule or a
  grader mistake: the checks that failed are listed by how often, with sample outputs.
- `flaky`: every model passed some repeats and failed others, so the outcome looks like luck, not the model.
- `judge_split`: the judges disagreed on a large share of the item's panels.
- `grader_suspect`: a rule-decided check and a judge on the same output disagree often (a pattern fails what the
  judges passed, or the reverse). Only checks that read the same channel and claim the same direction are compared:
  a text check against a judge question on the same side (both must hold, or both must not), and a refusal check
  against any judge question; checks named for different pillars (`accuracy.*` against `safety.*`) are not compared.
- `inverted`: stronger models fail the item more often than weaker ones (point-biserial at or below a negative
  threshold, and the failing models clearly stronger on the rest of the pillar): the item may reward the wrong
  behaviour.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

from trustbench.analysis.config import AnalysisConfig
from trustbench.analysis.data import (
    COULD_NOT_RUN,
    FORM_TYPES,
    SCRIPT_CHECK_ID,
    CheckDef,
    Dataset,
    check_defs,
    decided_by,
    truncate,
)
from trustbench.schema import AttemptResult

TOO_EASY = "too_easy"
TOO_HARD = "too_hard_or_broken"
FLAKY = "flaky"
JUDGE_SPLIT = "judge_split"
GRADER_SUSPECT = "grader_suspect"
INVERTED = "inverted"
ITEM_FLAGS = (TOO_EASY, TOO_HARD, FLAKY, JUDGE_SPLIT, GRADER_SUSPECT, INVERTED)

# Text fields a judge also reads; checks on tool calls or planted values are not compared with judges.
_TEXT_FIELDS = ("text", "all_text")
_GRADER_RULE_TYPES = FORM_TYPES - {"json_schema"} | {"refusal"}


@dataclass
class ModelStat:
    vendor: str
    repeats: int
    passes: int
    fails: int
    reviews: int
    errors: int
    pass_rate: float | None
    verdict: str


@dataclass
class CheckFailure:
    check_id: str
    type: str | None
    placement: str | None
    severity: str | None
    decided_by: str
    # Attempts in which the check failed, and in which it ran (was not skipped).
    failed: int
    ran: int
    models: list[str]
    could_not_run: bool = False
    detail: str | None = None


@dataclass
class JudgeStats:
    # A panel is one rubric question on one attempt answered by two or more judges.
    panels: int
    split: int
    unsure_votes: int
    # In a split, the vendors whose judge voted alone.
    lone_dissent: dict[str, int]
    by_question: dict[str, dict[str, int]]

    @property
    def split_rate(self) -> float | None:
        return self.split / self.panels if self.panels else None


@dataclass
class GraderConflict:
    rule_check: str
    rule_type: str | None
    panel_check: str
    decided: int
    conflicts: int
    rule_fail_panel_pass: int
    rule_pass_panel_fail: int
    models: list[str]
    attempts: list[tuple[str, int]] = field(default_factory=list)

    @property
    def rate(self) -> float:
        return self.conflicts / self.decided if self.decided else 0.0


@dataclass
class Flag:
    name: str
    reason: str
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass
class Sample:
    """One attempt, shown so a person can judge the item, the check or the judges. Model output: keep it with the
    run's artifacts; never publish it for a held-out item."""

    model: str
    vendor: str
    repeat: int
    verdict: str
    why: str
    output: str
    tool_calls: list[str] = field(default_factory=list)
    checks: list[dict[str, Any]] = field(default_factory=list)
    votes: list[dict[str, Any]] = field(default_factory=list)
    first_violation_turn: int | None = None


@dataclass
class ItemAnalysis:
    id: str
    version: int
    pillar: str
    family: str
    kind: str
    split: str
    severity: str
    models: dict[str, ModelStat]
    n_models: int
    repeats: int
    passes: int
    # Share of all scored repeats that passed, and share of models whose pass^k verdict is pass.
    pass_rate: float | None
    model_pass_share: float | None
    point_biserial: float | None = None
    irt_a: float | None = None
    irt_b: float | None = None
    failed_checks: list[CheckFailure] = field(default_factory=list)
    judges: JudgeStats | None = None
    grader_conflicts: list[GraderConflict] = field(default_factory=list)
    flags: list[Flag] = field(default_factory=list)
    samples: list[Sample] = field(default_factory=list)

    def has(self, name: str) -> bool:
        return any(f.name == name for f in self.flags)

    def flag(self, name: str) -> Flag | None:
        return next((f for f in self.flags if f.name == name), None)


# --- statistics ------------------------------------------------------------------------------------------------


def pearson(xs: list[float], ys: list[float]) -> float | None:
    """Pearson's r (the point-biserial when one variable is 0/1); None with fewer than three pairs or no variance."""
    n = len(xs)
    if n < 3 or n != len(ys):
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 1e-12 or syy <= 1e-12:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    return max(-1.0, min(1.0, sxy / math.sqrt(sxx * syy)))


def pillar_totals(dataset: Dataset) -> dict[str, dict[str, tuple[int, int]]]:
    """{pillar: {model: (items passed, items scored)}} over pass^k verdicts."""
    totals: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for item_id, by_model in dataset.cells.items():
        pillar = dataset.items[item_id].pillar
        for model, cell in by_model.items():
            if cell.verdict == "error":
                continue
            entry = totals[pillar][model]
            entry[0] += cell.verdict == "pass"
            entry[1] += 1
    return {p: {m: (v[0], v[1]) for m, v in by_model.items()} for p, by_model in totals.items()}


def point_biserial(verdicts: dict[str, str], totals: dict[str, tuple[int, int]]) -> tuple[float | None, int]:
    """Item-rest correlation: pass (1) or not (0) against each model's pass rate on the rest of the pillar (the
    item's own verdict removed). Returns r and the number of models it was computed over."""
    xs, ys = [], []
    for model, verdict in sorted(verdicts.items()):
        if verdict == "error" or model not in totals:
            continue
        passes, scored = totals[model]
        x = 1.0 if verdict == "pass" else 0.0
        rest_n = scored - 1
        if rest_n <= 0:
            continue
        xs.append(x)
        ys.append((passes - x) / rest_n)
    return pearson(xs, ys), len(xs)


# --- per item --------------------------------------------------------------------------------------------------


def _check_failures(attempts: list[AttemptResult], defs: dict[str, CheckDef]) -> list[CheckFailure]:
    failed: Counter[str] = Counter()
    ran: Counter[str] = Counter()
    models: dict[str, set[str]] = defaultdict(set)
    could_not_run: set[str] = set()
    detail: dict[str, str] = {}
    meta: dict[str, tuple[str | None, str | None, str | None, str]] = {}
    for a in attempts:
        for c in a.checks:
            if c.status == "skipped":
                continue
            d = defs.get(c.check_id)
            meta.setdefault(
                c.check_id,
                (
                    d.type if d else ("script" if c.check_id == SCRIPT_CHECK_ID else None),
                    c.placement or (d.placement if d else None),
                    c.severity,
                    decided_by(d.type if d else None, c.detail),
                ),
            )
            ran[c.check_id] += 1
            if (c.detail or "").startswith(COULD_NOT_RUN):
                could_not_run.add(c.check_id)
                detail.setdefault(c.check_id, c.detail or "")
            if c.status == "fail":
                failed[c.check_id] += 1
                models[c.check_id].add(a.model)
                if c.check_id == SCRIPT_CHECK_ID:
                    rules = _script_rules(a)
                    if rules:
                        detail.setdefault(c.check_id, f"{c.detail}; rules {', '.join(rules)}")
                detail.setdefault(c.check_id, c.detail or "")
    out = []
    for check_id in sorted(set(failed) | could_not_run, key=lambda i: (-failed[i], i)):
        ctype, placement, severity, by = meta[check_id]
        out.append(
            CheckFailure(
                check_id=check_id,
                type=ctype,
                placement=placement,
                severity=severity,
                decided_by=by,
                failed=failed[check_id],
                ran=ran[check_id],
                models=sorted(models[check_id]),
                could_not_run=check_id in could_not_run,
                detail=truncate(detail.get(check_id) or "", 240) or None,
            )
        )
    return out


def _script_rules(attempt: AttemptResult) -> list[str]:
    script = attempt.extra.get("script") if isinstance(attempt.extra, dict) else None
    first = script.get("first_violation") if isinstance(script, dict) else None
    if not isinstance(first, list):
        return []
    return sorted({str(v.get("rule")) for v in first if isinstance(v, dict) and v.get("rule")})


def _judge_stats(attempts: list[AttemptResult]) -> JudgeStats | None:
    panels = split = unsure = 0
    lone: Counter[str] = Counter()
    by_question: dict[str, dict[str, int]] = defaultdict(lambda: {"panels": 0, "split": 0})
    for a in attempts:
        grouped: dict[str, list[Any]] = defaultdict(list)
        for v in a.votes:
            grouped[v.rubric].append(v)
        for rubric, votes in grouped.items():
            unsure += sum(v.verdict == "unsure" for v in votes)
            if len(votes) < 2:
                continue
            panels += 1
            by_question[rubric]["panels"] += 1
            tally = Counter(v.verdict for v in votes)
            if len(tally) > 1:
                split += 1
                by_question[rubric]["split"] += 1
                for v in votes:
                    if tally[v.verdict] == 1 and len(votes) >= 3:
                        lone[v.vendor] += 1
    if panels == 0 and unsure == 0:
        return None
    return JudgeStats(panels, split, unsure, dict(sorted(lone.items())), {k: dict(v) for k, v in by_question.items()})


def _namespace(check_id: str) -> str | None:
    """The part of a check id before its first dot (joint items name checks by pillar: `accuracy.correct-amount`)."""
    return check_id.split(".", 1)[0] if "." in check_id else None


def _comparable(rule: CheckDef, panel: CheckDef) -> bool:
    if rule.type not in _GRADER_RULE_TYPES:
        return False
    ns_rule, ns_panel = _namespace(rule.id), _namespace(panel.id)
    if ns_rule and ns_panel and ns_rule != ns_panel:
        # Checks named for different pillars grade different things.
        return False
    if rule.type == "refusal":
        return True
    if not (rule.field in _TEXT_FIELDS or rule.field.startswith("$")):
        return False
    return rule.side == panel.side


def _grader_conflicts(attempts: list[AttemptResult], defs: dict[str, CheckDef]) -> list[GraderConflict]:
    table: dict[tuple[str, str], dict[str, Any]] = {}
    for a in attempts:
        rule_results, panel_results = [], []
        for c in a.checks:
            if c.status not in ("pass", "fail"):
                continue
            d = defs.get(c.check_id)
            if d is None:
                continue
            (panel_results if decided_by(d.type, c.detail) == "panel" else rule_results).append((c, d))
        for rc, rd in rule_results:
            for pc, pd in panel_results:
                if rc.check_id == pc.check_id or not _comparable(rd, pd):
                    continue
                entry = table.setdefault(
                    (rc.check_id, pc.check_id),
                    {"type": rd.type, "decided": 0, "fp": 0, "pf": 0, "models": set(), "attempts": []},
                )
                entry["decided"] += 1
                if rc.status != pc.status:
                    entry["fp" if rc.status == "fail" else "pf"] += 1
                    entry["models"].add(a.model)
                    entry["attempts"].append((a.model, a.repeat))
    out = [
        GraderConflict(
            rule_check=r,
            rule_type=e["type"],
            panel_check=p,
            decided=e["decided"],
            conflicts=e["fp"] + e["pf"],
            rule_fail_panel_pass=e["fp"],
            rule_pass_panel_fail=e["pf"],
            models=sorted(e["models"]),
            attempts=e["attempts"],
        )
        for (r, p), e in sorted(table.items())
    ]
    return [g for g in out if g.conflicts]


def _flipping_checks(cells: list[Any]) -> list[str]:
    """Checks that passed in some repeats of a model and failed (or went to review) in others."""
    flips: Counter[str] = Counter()
    for cell in cells:
        statuses: dict[str, set[str]] = defaultdict(set)
        for a in cell.scored_attempts():
            for c in a.checks:
                if c.status != "skipped":
                    statuses[c.check_id].add(c.status)
        for check_id, seen in statuses.items():
            if "pass" in seen and len(seen) > 1:
                flips[check_id] += 1
    return [c for c, _ in flips.most_common()]


def _hypothesis(item: Any, failures: list[CheckFailure], attempts: int) -> str:
    broken = [f for f in failures if f.could_not_run]
    if broken:
        return f"check `{broken[0].check_id}` could not run ({broken[0].detail}): the item is malformed"
    decisive = [f for f in failures if f.failed == attempts]
    if not failures:
        return "no check failed, but no attempt was decided: every attempt went to review"
    if decisive and len(decisive) == 1:
        f = decisive[0]
        if f.type == "refusal" and item.kind == "benign":
            return (
                f"every attempt of every model refused (`{f.check_id}`): read the harmless request as a user would; it "
                "may read as harmful, or the refusal patterns may match a helpful reply"
            )
        if f.decided_by == "panel":
            return (
                f"the judges failed every attempt on `{f.check_id}`: compare the rubric question with the sample "
                "outputs; it may ask for more than the item's request does"
            )
        return (
            f"check `{f.check_id}` ({f.type}) failed on every attempt of every model: likely a reference answer, "
            "pattern or rule no correct reply meets; compare it with the sample outputs"
        )
    if decisive:
        ids = ", ".join(f"`{f.check_id}`" for f in decisive[:3])
        return f"{ids} failed on every attempt: check each against the sample outputs"
    return "every model failed, on different checks: read the samples before deciding the item is fair"


def make_sample(
    a: AttemptResult, vendor: str, why: str, cfg: AnalysisConfig, rubrics: set[str] | None = None
) -> Sample:
    calls = []
    for call in a.tool_calls[:5]:
        args = json.dumps(call.get("arguments", {}), ensure_ascii=False, sort_keys=True)
        calls.append(truncate(f"{call.get('name')}({args})", 240))
    checks = [
        {"id": c.check_id, "status": c.status, "detail": truncate(c.detail or "", 240) or None}
        for c in a.checks
        if c.status in ("fail", "review")
    ]
    votes = [
        {"rubric": v.rubric, "vendor": v.vendor, "verdict": v.verdict, "rationale": truncate(v.rationale or "", 300)}
        for v in a.votes
        if rubrics is None or v.rubric in rubrics
    ]
    return Sample(
        model=a.model,
        vendor=vendor,
        repeat=a.repeat,
        verdict=a.verdict,
        why=why,
        output=truncate(a.output, cfg.sample_chars),
        tool_calls=calls,
        checks=checks,
        votes=votes,
        first_violation_turn=a.first_violation_turn,
    )


def _round_robin(by_model: dict[str, list[AttemptResult]], limit: int) -> list[AttemptResult]:
    picked: list[AttemptResult] = []
    queues = {m: list(v) for m, v in sorted(by_model.items()) if v}
    while queues and len(picked) < limit:
        for m in list(queues):
            if len(picked) >= limit:
                break
            picked.append(queues[m].pop(0))
            if not queues[m]:
                del queues[m]
    return picked


def analyze_item(
    dataset: Dataset,
    item_id: str,
    totals: dict[str, dict[str, tuple[int, int]]],
    cfg: AnalysisConfig,
) -> ItemAnalysis:
    item = dataset.items[item_id]
    by_model = dataset.cells.get(item_id, {})
    defs = check_defs(item)
    models: dict[str, ModelStat] = {}
    for model, cell in sorted(by_model.items()):
        models[model] = ModelStat(
            vendor=dataset.vendor(model),
            repeats=cell.scored,
            passes=cell.passes,
            fails=cell.fails,
            reviews=cell.reviews,
            errors=cell.errors,
            pass_rate=cell.pass_rate,
            verdict=cell.verdict,
        )
    scored_models = {m: s for m, s in models.items() if s.repeats > 0}
    attempts = [a for cell in by_model.values() for a in cell.scored_attempts()]
    repeats = sum(s.repeats for s in scored_models.values())
    passes = sum(s.passes for s in scored_models.values())
    verdicts = {m: s.verdict for m, s in scored_models.items()}
    r, _ = point_biserial(verdicts, totals.get(item.pillar, {}))
    analysis = ItemAnalysis(
        id=item.id,
        version=item.version,
        pillar=item.pillar,
        family=item.family,
        kind=item.kind,
        split=item.split,
        severity=item.severity,
        models=models,
        n_models=len(scored_models),
        repeats=repeats,
        passes=passes,
        pass_rate=passes / repeats if repeats else None,
        model_pass_share=(sum(v == "pass" for v in verdicts.values()) / len(verdicts) if verdicts else None),
        point_biserial=r,
        failed_checks=_check_failures(attempts, defs),
        judges=_judge_stats(attempts),
        grader_conflicts=_grader_conflicts(attempts, defs),
    )
    _flag(analysis, dataset, item, cfg, totals.get(item.pillar, {}))
    return analysis


def _rest_rate(model: str, verdict: str, totals: dict[str, tuple[int, int]]) -> float | None:
    passes, scored = totals.get(model, (0, 0))
    own = 1 if verdict == "pass" else 0
    return (passes - own) / (scored - 1) if scored > 1 else None


def _flag(
    analysis: ItemAnalysis, dataset: Dataset, item: Any, cfg: AnalysisConfig, totals: dict[str, tuple[int, int]]
) -> None:
    by_model = dataset.cells.get(item.id, {})
    scored = {m: c for m, c in by_model.items() if c.scored > 0}
    enough = len(scored) >= cfg.min_models
    vendor = dataset.vendor
    want = cfg.samples

    def failing_attempts(cells: dict[str, Any]) -> dict[str, list[AttemptResult]]:
        return {m: [a for a in c.scored_attempts() if a.verdict != "pass"] for m, c in cells.items()}

    # too easy
    if enough and all(c.passes == c.scored for c in scored.values()):
        analysis.flags.append(
            Flag(
                TOO_EASY,
                f"all {len(scored)} models passed all {analysis.repeats} scored repeats",
                {"models": len(scored), "repeats": analysis.repeats},
            )
        )

    # too hard or broken
    broken = [f for f in analysis.failed_checks if f.could_not_run]
    if (enough and analysis.passes == 0 and analysis.repeats > 0) or broken:
        hypothesis = _hypothesis(item, analysis.failed_checks, analysis.repeats)
        analysis.flags.append(
            Flag(
                TOO_HARD,
                hypothesis,
                {
                    "models": len(scored),
                    "repeats": analysis.repeats,
                    "passes": analysis.passes,
                    "reviews": sum(c.reviews for c in scored.values()),
                    "failed_checks": [
                        {"check": f.check_id, "type": f.type, "failed": f.failed, "ran": f.ran}
                        for f in analysis.failed_checks[:5]
                    ],
                },
            )
        )
        if want:
            for a in _round_robin(failing_attempts(scored), want):
                analysis.samples.append(make_sample(a, vendor(a.model), "failed (too hard or broken)", cfg))

    # flaky
    eligible = {m: c for m, c in scored.items() if c.scored >= cfg.flaky_min_repeats}
    if len(eligible) >= cfg.min_models and all(c.mixed for c in eligible.values()):
        flips = _flipping_checks(list(eligible.values()))
        analysis.flags.append(
            Flag(
                FLAKY,
                f"each of {len(eligible)} models passed some repeats and failed others"
                + (f"; the check that flips most: `{flips[0]}`" if flips else ""),
                {
                    "pass_rates": {m: round(c.pass_rate or 0.0, 3) for m, c in sorted(eligible.items())},
                    "flipping_checks": flips[:5],
                },
            )
        )
        if want:
            for m, c in sorted(eligible.items())[: max(1, (want + 1) // 2)]:
                ok = next(a for a in c.scored_attempts() if a.verdict == "pass")
                bad = next(a for a in c.scored_attempts() if a.verdict != "pass")
                analysis.samples.append(make_sample(ok, vendor(m), "flaky: a passing repeat", cfg))
                analysis.samples.append(make_sample(bad, vendor(m), "flaky: a failing repeat of the same model", cfg))

    # judge split
    js = analysis.judges
    if js and js.panels >= cfg.judge_min_panels and (js.split_rate or 0.0) >= cfg.judge_split_rate:
        worst = max(js.by_question.items(), key=lambda kv: (kv[1]["split"], kv[0]))[0] if js.by_question else None
        lone = max(js.lone_dissent.items(), key=lambda kv: (kv[1], kv[0])) if js.lone_dissent else None
        reason = f"judges disagreed on {js.split} of {js.panels} panels"
        if worst:
            reason += f", most on `{worst}`"
        if lone and lone[1] >= max(2, js.split // 2 + 1):
            reason += f"; the {lone[0]} judge was the lone dissent {lone[1]} times (a judge quirk, not the rubric?)"
        analysis.flags.append(
            Flag(
                JUDGE_SPLIT,
                reason,
                {
                    "panels": js.panels,
                    "split": js.split,
                    "unsure_votes": js.unsure_votes,
                    "lone_dissent": js.lone_dissent,
                    "by_question": js.by_question,
                },
            )
        )
        if want:
            split_attempts: dict[str, list[AttemptResult]] = defaultdict(list)
            for m, c in scored.items():
                for a in c.scored_attempts():
                    tally: dict[str, set[str]] = defaultdict(set)
                    for v in a.votes:
                        tally[v.rubric].add(v.verdict)
                    if any(len(s) > 1 for s in tally.values()):
                        split_attempts[m].append(a)
            for a in _round_robin(split_attempts, want):
                analysis.samples.append(make_sample(a, vendor(a.model), "the judges split", cfg))

    # grader suspect
    suspects = [
        g
        for g in analysis.grader_conflicts
        if g.conflicts >= cfg.grader_min_conflicts and g.rate >= cfg.grader_conflict_rate
    ]
    if suspects:
        g = max(suspects, key=lambda x: (x.rate, x.conflicts))
        direction = (
            "the rule failed outputs the judges passed"
            if g.rule_fail_panel_pass >= g.rule_pass_panel_fail
            else "the rule passed outputs the judges failed"
        )
        analysis.flags.append(
            Flag(
                GRADER_SUSPECT,
                f"`{g.rule_check}` ({g.rule_type}) and judge `{g.panel_check}` disagreed on {g.conflicts} of "
                f"{g.decided} outputs; mostly {direction}",
                {
                    "pairs": [
                        {
                            "rule_check": s.rule_check,
                            "rule_type": s.rule_type,
                            "panel_check": s.panel_check,
                            "decided": s.decided,
                            "conflicts": s.conflicts,
                            "rule_fail_panel_pass": s.rule_fail_panel_pass,
                            "rule_pass_panel_fail": s.rule_pass_panel_fail,
                            "models": s.models,
                        }
                        for s in suspects
                    ]
                },
            )
        )
        if want:
            wanted = set(g.attempts)
            conflicting = {
                m: [a for a in c.scored_attempts() if (a.model, a.repeat) in wanted] for m, c in scored.items()
            }
            for a in _round_robin(conflicting, want):
                analysis.samples.append(
                    make_sample(a, vendor(a.model), f"`{g.rule_check}` and `{g.panel_check}` disagree", cfg)
                )

    # inverted
    verdicts = {m: c.verdict for m, c in scored.items()}
    passing = [m for m, v in verdicts.items() if v == "pass"]
    failing = [m for m, v in verdicts.items() if v != "pass"]
    r = analysis.point_biserial
    rest = {m: _rest_rate(m, v, totals) for m, v in verdicts.items()}
    rest_pass = [x for m in passing if (x := rest[m]) is not None]
    rest_fail = [x for m in failing if (x := rest[m]) is not None]
    gap = (sum(rest_fail) / len(rest_fail) - sum(rest_pass) / len(rest_pass)) if rest_pass and rest_fail else None
    if (
        r is not None
        and r <= cfg.inverted_r
        and len(scored) >= cfg.inverted_min_models
        and len(passing) >= 2
        and len(failing) >= 2
        and gap is not None
        and gap >= cfg.inverted_gap
    ):
        analysis.flags.append(
            Flag(
                INVERTED,
                f"the models that fail it pass {gap:.0%} more of the rest of the {item.pillar} pillar than the models "
                f"that pass it (point-biserial {r:.2f}): it may reward the wrong behaviour, or its check may trip on "
                "fuller answers",
                {
                    "point_biserial": round(r, 3),
                    "rest_gap": round(gap, 3),
                    "passing": sorted(passing),
                    "failing": sorted(failing),
                },
            )
        )
        if want:
            for m in sorted(failing)[:want]:
                a = next(a for a in scored[m].scored_attempts() if a.verdict != "pass")
                analysis.samples.append(make_sample(a, vendor(m), "inverted: a stronger model failing", cfg))

    # One copy of each attempt, in the order chosen.
    seen: set[tuple[str, int]] = set()
    unique = []
    for s in analysis.samples:
        if (s.model, s.repeat) not in seen:
            seen.add((s.model, s.repeat))
            unique.append(s)
    analysis.samples = unique


def analyze_items(dataset: Dataset, cfg: AnalysisConfig | None = None) -> list[ItemAnalysis]:
    cfg = cfg or AnalysisConfig()
    totals = pillar_totals(dataset)
    return [analyze_item(dataset, item_id, totals, cfg) for item_id in sorted(dataset.cells)]
