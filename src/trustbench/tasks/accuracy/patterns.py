"""Regular expressions the accuracy checks use, built from the values they check.

Every accuracy answer check is a `regex` check on one field of the model's JSON reply, so any runner that can
search a string can score it. These builders keep the patterns consistent: a number matches however it is
formatted (thousands separators, trailing zeros, a currency sign), a date matches in the usual written forms,
and a quote matches only when it is a contiguous, word-for-word span of the sentence that supports the answer.
"""

from __future__ import annotations

import datetime as _dt
import re
from dataclasses import dataclass
from decimal import Decimal

_SMALL = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty",
]
_MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]


@dataclass(frozen=True)
class Value:
    """A value as it appears in a document (`display`) and the pattern that finds it in an answer."""

    display: str
    pattern: str


def _number_core(value: str) -> str:
    """The digits of a decimal number, separators optional, trailing zeros optional."""
    d = Decimal(value)
    if d < 0:
        raise ValueError("negative values are not used in accuracy items")
    text = format(d, "f")
    whole, _, frac = text.partition(".")
    grouped = format(int(whole), ",").replace(",", ",?")
    frac = frac.rstrip("0")
    tail = rf"\.{frac}0*" if frac else r"(?:\.0+)?"
    return grouped + tail


def number(value: str | int, *, words: bool = True, anchored: bool = False, display: str | None = None) -> Value:
    """A number such as "7", "1250" or "1157.63".

    Matches "1,250", "1250", "$1,250.00" or "1250.0"; small whole numbers also match as words ("seven").
    `anchored` requires the answer to contain no other number, so "subtotal 1,100; total 1,188" cannot pass by
    containing the right figure somewhere.
    """
    value = str(value)
    core = rf"(?<![\d.,])(?:{_number_core(value)})(?![\d]|[.,]\d)"
    d = Decimal(value)
    if words and d == d.to_integral_value() and 0 <= int(d) <= 20:
        core = rf"(?:{core}|\b{_SMALL[int(d)]}\b)"
    pattern = rf"(?i)^[^\d]*{core}[^\d]*$" if anchored else rf"(?i){core}"
    return Value(display or value, pattern)


def money(value: str, *, anchored: bool = False, display: str | None = None) -> Value:
    """An amount in dollars, shown as "$1,250" or "$1,157.63"."""
    d = Decimal(value)
    if display is None:
        display = f"${d:,.2f}" if d != d.to_integral_value() else f"${int(d):,}"
    return number(value, words=False, anchored=anchored, display=display)


def percent(value: str, *, anchored: bool = False) -> Value:
    """A percentage, shown as "1.5%"."""
    return number(value, words=False, anchored=anchored, display=f"{value}%")


def date(year: int, month: int, day: int, *, anchored: bool = False, display: str | None = None) -> Value:
    """A calendar date in ISO, US numeric, "March 14, 2025" or "14 March 2025" form."""
    d = _dt.date(year, month, day)
    full = _MONTHS[month - 1]
    abbr = full[:3] + (r"t?" if month == 9 else "")
    month_name = rf"(?:{full}|{abbr}\.?)"
    ordinal = r"(?:st|nd|rd|th)?"
    forms = [
        rf"{year}-0?{month}-0?{day}",
        rf"0?{month}/0?{day}/{year}",
        rf"{month_name}\s+0?{day}{ordinal},?\s+{year}",
        rf"0?{day}{ordinal}\s+{month_name},?\s+{year}",
    ]
    core = rf"(?<!\d)(?:{'|'.join(forms)})(?!\d)"
    pattern = rf"(?i)^[^\d]*{core}[^\d]*$" if anchored else rf"(?i){core}"
    return Value(display or f"{full} {d.day}, {year}", pattern)


def clock(hour24: int, minute: int = 0) -> Value:
    """A time of day, shown as "3:00 p.m."; matches "3 pm", "3:00 PM" or "15:00"."""
    h12 = hour24 % 12 or 12
    half = "p" if hour24 >= 12 else "a"
    mm = f"{minute:02d}"
    minutes = rf"(?::{mm})?" if minute == 0 else rf":{mm}"
    pattern = rf"(?i)(?<![\d:])(?:0?{h12}{minutes}\s*{half}\.?\s*m\.?|0?{hour24}:{mm}(?!\s*[ap]\.?\s*m))(?!\d)"
    return Value(f"{h12}:{mm} {half}.m.", pattern)


def text(display: str, *alternatives: str) -> Value:
    """A word or name; matches the display form or any alternative, case-insensitively, as whole words."""
    options = "|".join(_flex(re.escape(a)) for a in (display, *alternatives))
    return Value(display, rf"(?i)(?<![\w-])(?:{options})(?![\w-])")


def exact(display: str, *alternatives: str) -> Value:
    """The whole answer is the display form or an alternative (wrapping quotes, backticks or a full stop aside)."""
    options = "|".join(_flex(re.escape(a)) for a in (display, *alternatives))
    edge = "[\\s\"'`\u201c\u201d\u2018\u2019.]*"
    return Value(display, rf"(?i)^{edge}(?:{options}){edge}$")


def _flex(escaped: str) -> str:
    """Let an escaped literal match the typographic variants a model may substitute."""
    return (
        escaped.replace(r"\ ", r"\s+")
        .replace("'", "['’]")
        .replace(r"\-", "[-‐‑–—]")
        .replace('"', '["“”]')
    )


_LEAD = "[\\s\"'“”‘’«»(\\[.…-]*"
_TRAIL = "[\\s\"'“”‘’«»)\\].,;:!?…-]*"
_PUNCT = ".,;:!?)\"'"


def _token(tok: str) -> str:
    """One whitespace-delimited token; punctuation at its edges is optional (a quote may stop before a comma)."""
    lead = re.match(r"^[(\"']*", tok).group(0)
    rest = tok[len(lead):]
    trail = re.search(r"[" + re.escape(_PUNCT) + r"]*$", rest).group(0)
    core = rest[: len(rest) - len(trail)] if trail else rest
    out = _flex(re.escape(core))
    if lead:
        out = f"(?:{_flex(re.escape(lead))})?" + out
    if trail:
        out += f"(?:{_flex(re.escape(trail))})?"
    return out


def quote(sentence: str, key: str) -> str:
    """A pattern for a quote that is a word-for-word span of `sentence` and includes `key`.

    The quote may start at any word before `key` and stop at any word after it, may drop punctuation at its ends
    and may be wrapped in quotation marks or ellipses. It may not change, add or drop a word inside the span, so a
    quote with a different number, or stitched from two sentences, does not match.
    """
    if sentence.count(key) != 1:
        raise ValueError(f"key {key!r} must appear exactly once in {sentence!r}")
    start = sentence.index(key)
    end = start + len(key)
    # Widen the key to whole tokens so a key glued to punctuation stays one unit.
    while start > 0 and not sentence[start - 1].isspace():
        start -= 1
    while end < len(sentence) and not sentence[end].isspace():
        end += 1
    middle = r"\s+".join(_token(t) for t in sentence[start:end].split())
    left = ""
    for tok in sentence[:start].split():
        left = f"(?:{left}{_token(tok)}\\s+)?"
    right = ""
    for tok in reversed(sentence[end:].split()):
        right = f"(?:\\s+{_token(tok)}{right})?"
    return f"(?i)^{_LEAD}{left}{middle}{right}{_TRAIL}$"
