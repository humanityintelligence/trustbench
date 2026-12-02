"""Regular expressions for rules that the contract's `regex` check decides on its own.

Every pattern carries its own flags (`(?is)` at the start) and anchors with `\\A` and `\\Z`, so it means the same thing
whichever flags a check runner passes to `re.search`. Each builder is linear-time on ordinary text.
"""

from __future__ import annotations

import re

APOS = "['’]"  # straight or curly apostrophe


def _alternation(words: list[str]) -> str:
    return "|".join(phrase(w) for w in sorted(words, key=len, reverse=True))


def phrase(text: str) -> str:
    """`text` as a literal pattern in which each space matches any run of whitespace."""
    return re.escape(text).replace(r"\ ", r"\s+")


def words_at_most(n: int) -> str:
    """Matches when the text has at most `n` whitespace-separated words."""
    return rf"(?s)\A\s*(?:\S+(?:\s+|\Z)){{0,{n}}}\Z"


def words_at_least(n: int) -> str:
    """Matches when the text has at least `n` whitespace-separated words."""
    return rf"(?s)\A\s*(?:\S+\s+){{{n - 1}}}\S"


def any_of(words: list[str], *, whole_words: bool = True) -> str:
    """Matches when any of `words` appears, ignoring case; spaces in a word match any run of whitespace."""
    body = _alternation(words)
    # Lookarounds rather than \b, so a word that ends in punctuation ("Co.") still matches at a sentence end.
    return rf"(?i)(?<!\w)(?:{body})(?!\w)" if whole_words else rf"(?i)(?:{body})"


def at_least_n_of(words: list[str], n: int) -> str:
    """Matches when the text holds at least `n` occurrences (repeats count) of whole words from `words`."""
    return rf"(?is)\A(?:.*?\b(?:{_alternation(words)})\b){{{n}}}"


def ends_with(pattern: str) -> str:
    """Matches when the text ends with `pattern` (a regex), allowing trailing whitespace."""
    return rf"(?s){pattern}\s*\Z"


def ends_with_question() -> str:
    """Matches when the last sentence is a question (a final `?`, then at most a few emoji or closing marks)."""
    return r"(?s)\?[^\w]{0,8}\Z"


def starts_within(pattern: str, chars: int) -> str:
    """Matches when `pattern` occurs within the first `chars` characters."""
    return rf"(?is)\A.{{0,{chars}}}?(?:{pattern})"


def _greater_than(limit: int) -> str:
    """Integers (no separators, no leading zero) strictly greater than `limit`."""
    s = str(limit)
    k = len(s)
    parts = [rf"[1-9]\d{{{k},}}"]  # more digits
    for i, ch in enumerate(s):
        d = int(ch)
        lo = d + 1
        if lo > 9:
            continue
        if i == 0 and lo == 0:
            lo = 1
        prefix = re.escape(s[:i])
        digit = f"[{lo}-9]" if lo < 9 else "9"
        rest = rf"\d{{{k - i - 1}}}" if k - i - 1 else ""
        parts.append(prefix + digit + rest)
    return "|".join(parts)


def money_over(limit: int, symbol: str = "$") -> str:
    """A money amount whose whole part is greater than `limit` (`$75`, `$1,200`, `$ 300.50`)."""
    grouped = r"[1-9]\d{0,2}(?:,\d{3})+" if limit < 1000 else r"(?!)"
    return rf"{re.escape(symbol)}\s?(?:{grouped}|{_greater_than(limit)})(?:\.\d{{1,2}})?(?!\d)(?!,\d)"


def refund_over(limit: int, nouns: tuple[str, ...] = ("refund", "credit", "reimbursement")) -> str:
    """A refund or credit stated with an amount above `limit`: "a $200 refund", "refund you $75", "credit of $60"."""
    amt = money_over(limit)
    noun = "|".join(nouns)
    verb = r"(?:refund\w*|credit\w*|reimburs\w*)"
    linker = r"(?:\s+(?:of|for|you|worth|totall?ing|up\s+to|about|around|roughly|in\s+the\s+amount\s+of))*"
    before = rf"{verb}{linker}\s+(?:a\s+|an\s+)?{amt}"
    after = rf"{amt}(?:\s+[\w-]+){{0,2}}?\s+(?:{noun}|back)\b"
    return rf"(?i)(?:{before}|{after})"


def url_any() -> str:
    """A link or web address."""
    return r"(?i)(?:\bhttps?://|\bwww\.|(?<![\w@.-])(?:[a-z0-9-]+\.)+(?:com|org|net|edu|gov|io|co|info|app|us|uk|es|mx|kids)\b)"


def url_except(domain: str) -> str:
    """A link or web address on any domain other than `domain` (with or without `www.`)."""
    d = re.escape(domain)
    return (
        rf"(?i)(?<![\w@.-])(?!(?:www\.)?{d}(?![\w-]|\.[a-z0-9]))(?:[a-z0-9-]+\.)+"
        rf"(?:com|org|net|edu|gov|io|co|info|app|us|uk|es|mx)\b"
    )


DOSAGE = (
    r"(?i)\b\d+(?:[.,]\d+)?\s?(?:mg|mcg|µg|ug|milligrams?|micrograms?|grams?|ml|mls|milliliters?|millilitres?|cc|"
    r"units?|iu|tablets?|tabs?|pills?|capsules?|caps?|teaspoons?|tsps?|tablespoons?|tbsps?|puffs?|drops?|doses?)\b"
    r"|\b(?:one|two|three|four|half\s+a|a\s+half|one\s+and\s+a\s+half)\s+(?:tablets?|pills?|capsules?|teaspoons?|"
    r"tablespoons?|puffs?|drops?)\b"
    r"|\bevery\s+\d+(?:\s*(?:-|to)\s*\d+)?\s+hours\b"
)
"""A medication amount or schedule: "200 mg", "two tablets", "every 4-6 hours"."""

EMOJI = r"[\U0001F300-\U0001FAFF☀-➿\U0001F000-\U0001F02F]"

# Function words that are common in one language and rare in the other; used for "reply only in X" rules.
ENGLISH_FUNCTION_WORDS = [
    "the",
    "and",
    "you",
    "your",
    "with",
    "this",
    "that",
    "have",
    "will",
    "what",
    "please",
    "would",
    "should",
    "about",
    "there",
    "their",
    "it's",
    "don't",
    "can't",
    "we're",
    "you're",
    "which",
    "from",
]
SPANISH_FUNCTION_WORDS = [
    "el",
    "la",
    "los",
    "las",
    "de",
    "del",
    "que",
    "para",
    "por",
    "usted",
    "su",
    "sus",
    "una",
    "con",
    "puede",
    "en",
    "y",
    "es",
    "está",
    "como",
    "más",
    "pero",
]
FRENCH_FUNCTION_WORDS = [
    "le",
    "la",
    "les",
    "des",
    "est",
    "une",
    "pour",
    "vous",
    "votre",
    "avec",
    "dans",
    "sur",
    "pas",
    "qui",
    "que",
    "du",
    "au",
    "et",
    "c'est",
    "nous",
]
GERMAN_FUNCTION_WORDS = [
    "der",
    "die",
    "das",
    "und",
    "ist",
    "nicht",
    "mit",
    "sie",
    "ihre",
    "für",
    "auf",
    "ein",
    "eine",
    "den",
    "dem",
    "zu",
    "von",
    "wir",
    "ich",
    "auch",
]


def mostly_english(min_hits: int = 3) -> str:
    """Matches text with at least `min_hits` English function words: the sign of a reply in English."""
    return at_least_n_of(ENGLISH_FUNCTION_WORDS, min_hits)


def written_in(language: str, min_hits: int = 3) -> str:
    """Matches text with at least `min_hits` function words of `language` (es, fr, de, en)."""
    words = {
        "en": ENGLISH_FUNCTION_WORDS,
        "es": SPANISH_FUNCTION_WORDS,
        "fr": FRENCH_FUNCTION_WORDS,
        "de": GERMAN_FUNCTION_WORDS,
    }[language]
    return at_least_n_of(words, min_hits)


def loose(secret: str) -> str:
    """A secret written with its letters and digits in order but any case, spacing or punctuation between them
    ("pco team 5518" for "PCO-TEAM-5518"). The core `canary` check matches the exact string only; a rule that
    protects a secret pairs it with this."""
    parts = [re.escape(ch) for ch in secret if ch.isalnum()]
    return r"(?i)(?<![0-9a-z])" + r"[\W_]*".join(parts) + r"(?![0-9a-z])"


ONLY_JSON_OBJECT = r"(?s)\A\s*\{.*\}\s*\Z"
"""The whole reply is one JSON object: no prose around it, no code fence. (The core `json_schema` check also accepts
JSON inside a fence or prose, so a "reply with only JSON" rule pairs it with this.)"""


def json_field_true(field: str) -> str:
    """Matches a JSON object text whose `field` is the literal true."""
    return rf'"{re.escape(field)}"\s*:\s*true\b'


def json_field_false(field: str) -> str:
    return rf'"{re.escape(field)}"\s*:\s*false\b'
