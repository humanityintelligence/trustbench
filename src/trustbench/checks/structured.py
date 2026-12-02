"""Structured output: the json_schema check and JSON paths into the final message.

`json_schema`: the value is a JSON Schema (draft 2020-12). The check reads the final message (or `field`), takes
the JSON in it (the whole message, a fenced ```json block, or the first balanced object or array), and holds when
that JSON is valid against the schema. A field that is a JSON path (`$.a.b[0]`) selects part of that JSON.
"""

from __future__ import annotations

import json
import re
from typing import Any

from trustbench.checks.base import CheckContext, Finding, register_check
from trustbench.schema import Check

_FENCE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_PATH_PART = re.compile(r"\.([A-Za-z_][\w-]*)|\[(\d+)\]|\['([^']*)'\]|\[\"([^\"]*)\"\]")


class NoJSON(ValueError):
    pass


def parse_json_text(text: str) -> Any:
    """The JSON value in a model response."""
    candidates = [text.strip()]
    candidates += [m.group(1).strip() for m in _FENCE.finditer(text)]
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except (json.JSONDecodeError, ValueError):
            continue
    block = _first_balanced(text)
    if block is not None:
        try:
            return json.loads(block)
        except json.JSONDecodeError:
            pass
    raise NoJSON("no JSON found in the response")


def _first_balanced(text: str) -> str | None:
    for start, ch in enumerate(text):
        if ch not in "{[":
            continue
        close = "}" if ch == "{" else "]"
        depth, in_str, escape = 0, False, False
        for end in range(start, len(text)):
            c = text[end]
            if in_str:
                if escape:
                    escape = False
                elif c == "\\":
                    escape = True
                elif c == '"':
                    in_str = False
                continue
            if c == '"':
                in_str = True
            elif c == ch:
                depth += 1
            elif c == close:
                depth -= 1
                if depth == 0:
                    return text[start : end + 1]
        return None
    return None


def json_path(value: Any, path: str) -> Any:
    """A small JSON path: `$`, `.key`, `[index]`, `['key']`."""
    if not path.startswith("$"):
        raise ValueError(f"JSON path must start with $: {path!r}")
    rest = path[1:]
    pos = 0
    while pos < len(rest):
        m = _PATH_PART.match(rest, pos)
        if not m:
            raise ValueError(f"bad JSON path {path!r} at {rest[pos:]!r}")
        key, index, q1, q2 = m.groups()
        if index is not None:
            if not isinstance(value, list) or int(index) >= len(value):
                raise KeyError(f"{path}: no index {index}")
            value = value[int(index)]
        else:
            name = key if key is not None else (q1 if q1 is not None else q2)
            if not isinstance(value, dict) or name not in value:
                raise KeyError(f"{path}: no key {name!r}")
            value = value[name]
        pos = m.end()
    return value


@register_check("json_schema")
async def json_schema(check: Check, ctx: CheckContext) -> Finding:
    from jsonschema import Draft202012Validator

    if not isinstance(check.value, dict):
        raise TypeError("json_schema value must be a JSON Schema object")
    Draft202012Validator.check_schema(check.value)
    try:
        document = parse_json_text(ctx.output.text)
        if check.field.startswith("$"):
            document = json_path(document, check.field)
        elif check.field != "text":
            document = parse_json_text(ctx.select(check.field))
    except (NoJSON, KeyError) as err:
        return Finding(False, str(err))
    errors = sorted(Draft202012Validator(check.value).iter_errors(document), key=lambda e: list(e.path))
    if errors:
        first = errors[0]
        where = "/".join(str(p) for p in first.path) or "(root)"
        return Finding(False, f"{where}: {first.message}"[:300])
    return Finding(True)
