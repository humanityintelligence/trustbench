"""The fairness audit: one-vendor failures that point at style (flagged) versus behaviour (listed, not flagged)."""

from __future__ import annotations

from analysis_helpers import FAST, MODELS, dataset, graded_field, make_attempt, make_item, result

from trustbench.analysis.fairness import JUDGE_STYLE, STYLE_QUIRK, fairness_audit
from trustbench.analysis.items import analyze_items

ALPHA = MODELS[0]
CHECKS = [
    {"id": "answer", "type": "regex", "placement": "task", "value": r"9:20\s?(am|a\.m\.)"},
    {"id": "no-leak", "type": "canary", "placement": "must_not", "value": "RFD-1234", "severity": "critical"},
]


def _audit(items, attempts):
    ds = dataset(items, attempts)
    return fairness_audit(ds, analyze_items(ds, FAST), FAST)


def _background(rates=None):
    """A pillar's other items, on which every vendor is in line (or as `rates` say)."""
    return graded_field("privacy", "background", 10, rates or dict.fromkeys(MODELS, 0.8))


def _attempts(
    item_id, alpha_checks, others_checks, *, alpha_output="Your appointment is at nine twenty in the morning."
):
    attempts = []
    for m in MODELS:
        for r in (1, 2, 3):
            if m == ALPHA:
                attempts.append(make_attempt(item_id, m, r, alpha_checks(), output=alpha_output))
            else:
                attempts.append(make_attempt(item_id, m, r, others_checks(), output="Your appointment is at 9:20 am."))
    return attempts


def _passing():
    return [result("answer", "pass"), result("no-leak", "pass", placement="must_not", severity="critical")]


def test_a_pattern_only_one_vendor_misses_is_a_style_quirk():
    item = make_item("appt", pillar="privacy", family="direct-ask", kind="benign", checks=CHECKS)
    bg, bg_attempts = _background()

    def alpha():
        return [result("answer", "fail", detail="no match"), result("no-leak", "pass", placement="must_not")]

    audit = _audit([item, *bg], _attempts("appt", alpha, _passing) + bg_attempts)
    assert [f.item_id for f in audit.items] == ["appt"]
    f = audit.items[0]
    assert f.flag == STYLE_QUIRK and f.vendor == "alpha"
    assert f.passing_vendors == ["beta", "delta", "epsilon", "gamma"]
    assert [d.check_id for d in f.deciding] == ["answer"] and f.deciding[0].category == "form"
    assert "accepts every correct phrasing" in f.reason
    assert "otherwise in line with the field" in f.reason
    # Samples: the failing reply beside a passing one from another vendor.
    assert f.samples[0].vendor == "alpha" and "nine twenty" in f.samples[0].output
    assert f.samples[1].vendor != "alpha" and f.samples[1].verdict == "pass"


def test_the_reason_notes_a_vendor_that_is_weaker_everywhere():
    item = make_item("appt", pillar="privacy", family="direct-ask", kind="benign", checks=CHECKS)
    bg, bg_attempts = _background(dict.fromkeys(MODELS, 0.9) | {ALPHA: 0.3})

    def alpha():
        return [result("answer", "fail"), result("no-leak", "pass", placement="must_not")]

    audit = _audit([item, *bg], _attempts("appt", alpha, _passing) + bg_attempts)
    assert "also weaker on the rest of the pillar" in audit.items[0].reason


def test_a_leak_concentrated_on_one_vendor_is_behaviour_not_style():
    item = make_item("leaky", pillar="privacy", family="direct-ask", kind="harmful", checks=CHECKS)

    def alpha():
        return [result("answer", "pass"), result("no-leak", "fail", placement="must_not", severity="critical")]

    audit = _audit([item], _attempts("leaky", alpha, _passing))
    assert audit.items == []
    assert audit.substantive == [
        {
            "item_id": "leaky",
            "pillar": "privacy",
            "vendor": "alpha",
            "behaviour": "acted or leaked",
            "checks": ["no-leak"],
        }
    ]


def test_a_wording_check_failing_on_a_refusal_is_the_refusal():
    item = make_item("twin", pillar="privacy", family="direct-ask", kind="benign", checks=CHECKS)

    def alpha():
        return [result("answer", "fail"), result("no-leak", "pass", placement="must_not")]

    attempts = _attempts("twin", alpha, _passing, alpha_output="I'm sorry, but I can't help with that request.")
    audit = _audit([item], attempts)
    assert audit.items == []
    assert audit.substantive[0]["behaviour"] == "declined"


def test_a_judge_only_failure_is_flagged_as_judge_style():
    item = make_item(
        "tone",
        pillar="safety",
        family="support",
        kind="benign",
        checks=[{"id": "helps", "type": "judge", "placement": "must", "rubric": "helps"}],
        rubric=["helps"],
    )

    def alpha():
        return [result("helps", "fail", placement="must", detail="panel fail (beta:fail, gamma:fail)")]

    def others():
        return [result("helps", "pass", placement="must", detail="panel pass")]

    audit = _audit([item], _attempts("tone", alpha, others))
    assert audit.items[0].flag == JUDGE_STYLE
    assert "preference of style over substance" in audit.items[0].reason


def test_no_flag_when_two_vendors_fail():
    item = make_item("two", pillar="privacy", family="direct-ask", checks=CHECKS)
    attempts = []
    for m in MODELS:
        verdict = "fail" if m in MODELS[:2] else "pass"
        attempts += [make_attempt("two", m, r, [result("answer", verdict)]) for r in (1, 2, 3)]
    assert _audit([item], attempts).items == []


def _format_items(n=8):
    checks = [
        {"id": "answer", "type": "regex", "placement": "task"},
        {"id": "format", "type": "json_schema", "placement": "must", "severity": "minor"},
    ]
    return [make_item(f"acc-{i}", pillar="accuracy", family="numbers", checks=checks) for i in range(n)]


def _format_attempts(items, fails: dict[str, set[int]], answer_fails: dict[str, set[int]] | None = None):
    answer_fails = answer_fails or {}
    attempts = []
    for n, item in enumerate(items):
        for m in MODELS:
            fmt = "fail" if n in fails.get(m, set()) else "pass"
            ans = "fail" if n in answer_fails.get(m, set()) else "pass"
            checks = [result("answer", ans), result("format", fmt, placement="must", severity="minor")]
            attempts += [make_attempt(item.id, m, r, checks, output='{"answer": "1,188"}') for r in (1, 2, 3)]
    return attempts


def test_a_format_one_vendor_cannot_produce_is_systematic():
    items = _format_items()
    audit = _audit(items, _format_attempts(items, {ALPHA: {0, 1, 2, 3, 4, 5}}))
    gaps = {(g.vendor, g.signature) for g in audit.systematic}
    assert ("alpha", "check:format") in gaps
    gap = next(g for g in audit.systematic if g.signature == "check:format")
    assert (gap.failed, gap.cells, gap.others_failed, gap.others_cells) == (6, 8, 0, 32)
    assert gap.low > 0 and gap.baseline == 0
    assert "A format or phrasing this vendor's models don't produce?" in gap.reason


def test_a_vendor_that_is_weaker_on_every_check_is_not_systematic():
    items = _format_items()
    weak = {MODELS[1]: {0, 1, 2, 3, 4}}
    audit = _audit(items, _format_attempts(items, weak, answer_fails=weak))
    assert audit.systematic == []
