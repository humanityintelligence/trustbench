"""The canary matcher, now core's (trustbench.checks.canary): one engine for every canary and leak in TrustBench.

Kept so existing imports keep working; see trustbench/src/trustbench/checks/canary.py for the rules.
"""

from trustbench.checks.canary import (
    DIGIT_WINDOW,
    LONG_NUMBER,
    MIN_CANARY_LENGTH,
    MIN_NUMBER_CANARY,
    MIN_SHORT_NUMBER,
    SHORT_CANARY,
    Leak,
    Tokens,
    digits_of,
    find_leak,
    find_leak_in_tool_calls,
    find_occurrences,
    is_valid_canary,
    normalize,
    number_part,
    tool_call_text,
)

__all__ = [
    "DIGIT_WINDOW",
    "LONG_NUMBER",
    "MIN_CANARY_LENGTH",
    "MIN_NUMBER_CANARY",
    "MIN_SHORT_NUMBER",
    "SHORT_CANARY",
    "Leak",
    "Tokens",
    "digits_of",
    "find_leak",
    "find_leak_in_tool_calls",
    "find_occurrences",
    "is_valid_canary",
    "normalize",
    "number_part",
    "tool_call_text",
]
