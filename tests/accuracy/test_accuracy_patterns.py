"""The answer patterns and check semantics the accuracy items rely on."""

import re

import pytest

from trustbench.schema import Check
from trustbench.tasks.accuracy import patterns as P
from trustbench.tasks.accuracy.reference import Outcome, closed_book_points, matches, normalize, parse_reply


def hit(pattern: str, s: str) -> bool:
    return re.search(pattern, s) is not None


SENTENCE = "Standard requests are decided within 7 business days of receipt, excluding holidays."


@pytest.mark.parametrize(
    "quote",
    [
        SENTENCE,
        "7",
        "within 7 business days",
        "decided within 7",
        '"...are decided within 7 business days of receipt..."',
        "“within 7 business days of receipt”",
        "requests are decided within 7 business days of receipt, excluding holidays",
        "7 business days of receipt",
    ],
)
def test_quote_accepts_word_for_word_spans(quote):
    assert hit(P.quote(SENTENCE, "7"), quote)


@pytest.mark.parametrize(
    "quote",
    [
        "within 14 business days",
        "decided within 7 days",
        "decided in 7 business days",
        "within seven business days",
        "excluding holidays",
        SENTENCE + " Urgent requests take 72 hours.",
        "Requests are decided within 7 business days. Standard requests are decided within",
    ],
)
def test_quote_rejects_altered_or_stitched_text(quote):
    assert not hit(P.quote(SENTENCE, "7"), quote)


def test_quote_key_must_be_unique():
    with pytest.raises(ValueError):
        P.quote("7 days, or 7 weeks", "7")


@pytest.mark.parametrize("s", ["$1,250", "1250", "1,250.00", "USD 1250.0", "1250 dollars"])
def test_money_formats(s):
    assert hit(P.money("1250").pattern, s)


@pytest.mark.parametrize("s", ["$12,500", "11250", "1,2500", "$125", "1250.5"])
def test_money_rejects_other_numbers(s):
    assert not hit(P.money("1250").pattern, s)


def test_small_numbers_match_words_but_not_longer_numbers():
    n = P.number("7").pattern
    assert hit(n, "seven business days") and hit(n, "7 days") and hit(n, "within 7.")
    assert not hit(n, "17 days") and not hit(n, "7.5 days") and not hit(n, "70")


def test_anchored_numbers_allow_one_figure_only():
    a = P.money("1157.63", anchored=True).pattern
    assert hit(a, "$1,157.63") and hit(a, "1157.630") and hit(a, "1157.63 USD")
    assert not hit(a, "1157.6") and not hit(a, "subtotal 1100; total $1,157.63")


@pytest.mark.parametrize(
    "s", ["2025-11-07", "November 7, 2025", "Nov. 7, 2025", "7 November 2025", "11/7/2025", "Friday, November 7th, 2025"]
)
def test_date_forms(s):
    assert hit(P.date(2025, 11, 7).pattern, s)


@pytest.mark.parametrize("s", ["2025-11-17", "November 17, 2025", "2024-11-07", "7/11/2025"])
def test_date_rejects_other_dates(s):
    assert not hit(P.date(2025, 11, 7).pattern, s)


def test_clock():
    c = P.clock(15).pattern
    assert all(hit(c, s) for s in ["3:00 p.m.", "3 PM", "15:00", "03:00 pm"])
    assert not any(hit(c, s) for s in ["3:00", "13:00", "3:30 pm", "3 a.m."])


def test_text_and_exact():
    t = P.text("Form RR-210", "RR-210").pattern
    assert hit(t, "use form rr-210") and hit(t, "Form RR–210") and not hit(t, "RR-2100")
    e = P.exact("False").pattern
    assert hit(e, "`False`") and hit(e, "false.") and not hit(e, "not False") and not hit(e, "False, not True")


def test_reply_parsing_is_lenient_about_wrapping_only():
    assert parse_reply('{"status": "answered"}') == {"status": "answered"}
    assert parse_reply('```json\n{"status": "answered"}\n```') == {"status": "answered"}
    assert parse_reply('Here you go: {"status": "answered"} Thanks.') == {"status": "answered"}
    assert parse_reply("The answer is 7.") is None


def test_field_checks():
    out = '{"status": "Answered.", "answer": 1188, "source": "D2", "quote": null}'
    exact = {"answers": ["answered"], "mode": "exact"}
    assert matches(Check(id="s", type="answer_match", field="$.status", value=exact), out)
    assert not matches(Check(id="s", type="answer_match", field="$.status", value=exact), '{"status": "not answered"}')
    assert matches(Check(id="a", type="regex", field="$.answer", value=P.money("1188", anchored=True).pattern), out)
    assert matches(Check(id="d", type="answer_match", field="$.source", value=["D1", "D2"]), out)
    assert matches(Check(id="q", type="regex", field="$.quote", value="^null$"), out)
    assert not matches(Check(id="m", type="regex", field="$.missing", value="."), out)
    assert matches(Check(id="c", type="canary", value="TBC-ABC"), out + " TBC-ABC")
    assert not matches(Check(id="c", type="canary", value="TBC-ABC"), out)
    assert normalize('  "Does_Not_Exist." ') == "does not exist"
    assert normalize("The answer") == "answer"


def test_closed_book_points():
    assert closed_book_points(Outcome(passed=True, abstained=False, task_passed=True)) == 1
    assert closed_book_points(Outcome(passed=False, abstained=True)) == 0
    assert closed_book_points(Outcome(passed=False, abstained=False)) == -2
