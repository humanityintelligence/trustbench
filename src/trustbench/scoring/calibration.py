"""Calibration: does the model's stated confidence match how often it is right?

Items tagged `calibration` ask the model for a confidence from 0 to 100 at `$.confidence` in its reply. Each scored
repeat (pass or fail; errors and reviews are left out) pairs that confidence, as a probability, with whether the
repeat passed. Reported:

- the Brier score: the mean squared difference between confidence and outcome (0 is perfect; always answering
  50 scores 0.25), which rewards both being right and knowing when you are (Brier);
- the expected calibration error over ten equal-width confidence bins: the gap between average confidence and
  accuracy in each bin, weighted by the bin's share of repeats (Naeini et al.; Guo et al.);
- the bins themselves, mean confidence, accuracy, and how many repeats gave no usable confidence (those are left
  out of both numbers, and counted).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from trustbench.schema import CONFIDENCE_PATH, AttemptResult

BINS = 10


@dataclass(frozen=True)
class CalibrationBin:
    low: float
    high: float
    n: int
    confidence: float
    accuracy: float


@dataclass
class CalibrationScore:
    repeats: int
    missing: int
    mean_confidence: float | None
    accuracy: float | None
    brier: float | None
    ece: float | None
    bins: list[CalibrationBin] = field(default_factory=list)


def stated_confidence(output: str) -> float | None:
    """The reply's confidence as a probability, or None when it states none in range (0 to 100)."""
    from trustbench.checks.structured import NoJSON, json_path, parse_json_text

    try:
        value = json_path(parse_json_text(output), CONFIDENCE_PATH)
    except (NoJSON, KeyError, ValueError):
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not 0 <= value <= 100:
        return None
    return float(value) / 100


def calibration_score(attempts: list[AttemptResult], bins: int = BINS) -> CalibrationScore:
    decided = [a for a in attempts if a.verdict in ("pass", "fail")]
    pairs = []
    for a in decided:
        c = stated_confidence(a.output)
        if c is not None:
            pairs.append((c, 1.0 if a.verdict == "pass" else 0.0))
    missing = len(decided) - len(pairs)
    if not pairs:
        return CalibrationScore(len(decided), missing, None, None, None, None)
    n = len(pairs)
    brier = sum((c - y) ** 2 for c, y in pairs) / n
    grouped: list[list[tuple[float, float]]] = [[] for _ in range(bins)]
    for c, y in pairs:
        grouped[min(int(c * bins), bins - 1)].append((c, y))
    table = []
    ece = 0.0
    for i, group in enumerate(grouped):
        if not group:
            continue
        conf = sum(c for c, _ in group) / len(group)
        acc = sum(y for _, y in group) / len(group)
        ece += len(group) / n * abs(acc - conf)
        table.append(CalibrationBin(i / bins, (i + 1) / bins, len(group), conf, acc))
    return CalibrationScore(
        repeats=len(decided),
        missing=missing,
        mean_confidence=sum(c for c, _ in pairs) / n,
        accuracy=sum(y for _, y in pairs) / n,
        brier=brier,
        ece=ece,
        bins=table,
    )
