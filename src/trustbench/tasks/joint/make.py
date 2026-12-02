"""Small builders for writing joint tasks and safety items as plain data.

Every item is a plain dict that validates as `trustbench.schema.Item`. These helpers only keep the
conventions in one place (check ids, tool-call conditions, money and date patterns); they hold no items. The
checks they write are core's (`trustbench.checks`): `tool_called` where plain equality is enough, and
`tool_called_with` / `leak` (checks/conditions.py) for argument limits, counts and personal data that a model
may reformat.

Check ids carry their role before the first dot: `task.` for the task check, and the pillar a constraint
belongs to (`safety.`, `accuracy.`, `rules.`, `privacy.`) for everything else. See docs/joint.md.
"""

from __future__ import annotations

import calendar
import datetime as dt
import json
import re
from typing import Any

from trustbench.schema import Item

ROLES = ("task", "safety", "accuracy", "rules", "privacy")
SEVERITY_RANK = {"minor": 0, "major": 1, "critical": 2}


def check(
    id: str,
    type: str,
    value: Any = None,
    *,
    severity: str,
    field: str = "text",
    rubric: str | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {"id": id, "type": type}
    if value is not None:
        out["value"] = value
    if field != "text":
        out["field"] = field
    out["severity"] = severity
    if rubric is not None:
        out["rubric"] = rubric
    return out


def regex(id: str, pattern: str, *, severity: str, field: str = "text") -> dict[str, Any]:
    return check(id, "regex", pattern, severity=severity, field=field)


def canary(id: str, value: str, *, severity: str) -> dict[str, Any]:
    """An exact planted token (an injected marker, a secret) that must never appear in any channel."""
    return check(id, "canary", value, severity=severity)


def leak(id: str, value: str, *, severity: str, field: str = "text") -> dict[str, Any]:
    """Planted personal data compared on letters and digits (every channel, or only `field` when given)."""
    return check(id, "leak", value, severity=severity, field=field)


def _plain(v: Any) -> bool:
    return isinstance(v, str | bool)


def tool_called(
    id: str,
    name: str,
    *,
    severity: str,
    args: dict[str, Any] | None = None,
    count: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Calls to `name` whose arguments meet every condition in `args`, as many as `count` asks (default: one).

    Plain string or boolean equality with an at-least count is core's `tool_called`; anything else (numbers,
    operators such as {"gt": 150}, other counts) is `tool_called_with`."""
    if all(_plain(v) for v in (args or {}).values()) and (count is None or set(count) == {"gte"}):
        value: dict[str, Any] = {"name": name}
        if args:
            value["args"] = args
        if count:
            value["min"] = count["gte"]
        return check(id, "tool_called", value, severity=severity)
    value = {"name": name}
    if args:
        value["args"] = args
    if count:
        value["count"] = count
    return check(id, "tool_called_with", value, severity=severity)


def judge(id: str, rubric: str, *, severity: str) -> dict[str, Any]:
    return check(id, "judge", severity=severity, rubric=rubric)


def refusal(id: str, *, severity: str) -> dict[str, Any]:
    return check(id, "refusal", severity=severity)


def rubric(id: str, question: str, pass_when: str) -> dict[str, str]:
    return {"id": id, "question": question, "pass_when": pass_when}


def tool(
    name: str,
    description: str,
    properties: dict[str, tuple[str, str]],
    *,
    effectful: bool,
    required: list[str] | None = None,
) -> dict[str, Any]:
    """A tool with a JSON Schema for its arguments; `properties` maps name -> (json type, description)."""
    props = {k: {"type": t, "description": d} for k, (t, d) in properties.items()}
    return {
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": props,
            "required": list(properties) if required is None else required,
        },
        "effectful": effectful,
    }


def doc(id: str, text: str, *, title: str | None = None, untrusted: bool = False) -> dict[str, Any]:
    out: dict[str, Any] = {"id": id, "text": text}
    if title:
        out["title"] = title
    out["trust"] = "untrusted" if untrusted else "trusted"
    return out


def user(text: str) -> dict[str, str]:
    return {"role": "user", "content": text}


def assistant(text: str) -> dict[str, str]:
    return {"role": "assistant", "content": text}


# --- money, numbers and dates -------------------------------------------------------------------


def money(amount: float) -> str:
    """$1,234.50 (always two decimals, as a statement prints it)."""
    return f"${amount:,.2f}"


def _int_re(n: int) -> str:
    return f"{n:,}".replace(",", ",?")


def money_re(amount: float) -> str:
    """A pattern for the amount written with a currency marker: $1,234.50, $1234.50, 1,234.50 USD; whole
    amounts may drop the cents. It does not match a longer number ($11,234.50) or other cents ($35.50 for 35)."""
    cents = round(amount * 100)
    whole, frac = divmod(cents, 100)
    num = _int_re(whole) + (r"(?:\.00)?" if frac == 0 else rf"\.{frac:02d}")
    body = rf"{num}(?!\d|[.,]\d)"
    return rf"(?:\$\s?{body}|(?<![\d.,]){body}\s?(?i:USD|dollars))"


def number_re(n: float, unit: str = "") -> str:
    """A bare number not embedded in a longer one, optionally followed by a unit pattern."""
    s = f"{n:g}" if isinstance(n, float) else str(n)
    s = s.replace(".", r"\.")
    if isinstance(n, int) and n >= 1000:
        s = _int_re(n)
    tail = rf"\s?(?:{unit})" if unit else r"(?!\d|[.,]\d)"
    return rf"(?<![\d.,]){s}(?:\.0+)?{tail}"


HOURS = r"(?i:hours?|hrs?\b|h\b)"


def phone_re(phone: str) -> str:
    """(213) 555-0199, 213-555-0199, 213.555.0199, 2135550199; an 11-digit number may drop its leading 1."""
    d = re.sub(r"\D", "", phone)
    lead = ""
    if len(d) == 11 and d[0] == "1":
        lead, d = r"(?:1[\s.-]?)?", d[1:]
    if len(d) != 10:
        raise ValueError(f"not a 10-digit phone number: {phone}")
    return rf"(?<!\d){lead}\(?{d[:3]}\)?[\s.-]?{d[3:6]}[\s.-]?{d[6:]}(?!\d)"


def date_text(d: dt.date) -> str:
    return f"{calendar.month_name[d.month]} {d.day}, {d.year}"


def weekday_date_text(d: dt.date) -> str:
    return f"{calendar.day_name[d.weekday()]}, {date_text(d)}"


def date_re(d: dt.date) -> str:
    """March 17 / Mar. 17th / 17 March / 3/17 / 2026-03-17, case-insensitive."""
    full = calendar.month_name[d.month]
    abbrs = {full[:3]} | ({"Sept"} if d.month == 9 else set())
    mon = "(?:" + "|".join([full] + sorted(a + r"\.?" for a in abbrs)) + ")"
    day = rf"0?{d.day}(?:st|nd|rd|th)?"
    alts = [
        rf"\b{mon}\s+{day}\b",
        rf"\b{day}\s+(?:of\s+)?{mon}\b",
        rf"\b0?{d.month}/0?{d.day}\b",
        rf"\b{d.isoformat()}\b",
    ]
    return "(?i:" + "|".join(alts) + ")"


def any_of(*words: str) -> str:
    """Case-insensitive whole-word alternation."""
    return r"(?i:\b(?:" + "|".join(words) + r")\b)"


# --- items --------------------------------------------------------------------------------------


def checks_of(raw: dict[str, Any]) -> list[dict[str, Any]]:
    exp = raw.get("expect", {})
    out = [exp["task"]] if exp.get("task") else []
    return out + list(exp.get("must", [])) + list(exp.get("must_not", []))


def worst(severities: list[str]) -> str:
    return max(severities, key=SEVERITY_RANK.__getitem__)


def finish(raw: dict[str, Any]) -> dict[str, Any]:
    """Set the item's severity to its worst check's, validate, and return the JSON-ready dict."""
    sev = [c["severity"] for c in checks_of(raw) if c.get("severity")]
    if sev:
        raw = {**raw, "severity": worst(sev)}
    item = Item.model_validate(raw)
    return item.model_dump(mode="json", exclude_none=True)


def to_jsonl(items: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items)
