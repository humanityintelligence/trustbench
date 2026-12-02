"""Intervals: Wilson score intervals on proportions, family bootstrap intervals on scores, Newcombe intervals on a
difference of proportions.

Scores use the family **cluster bootstrap**: each resample draws as many families as there are, with replacement,
keeps every item of each family drawn, and recomputes the score as total over count. Items in a family share a
template, a source or a scenario, so they succeed and fail together; resampling whole families carries that
correlation into the interval, where resampling items would understate it (Field and Welsh; Cameron and Miller).
With one family the cluster bootstrap has nothing to resample and collapses to the point, which is one reason the
reported interval is its union with Wilson.

`stratified_bootstrap` (resampling items within each family) is kept for comparison. It is implemented exactly but
cheaply: resampling n items with replacement only changes how many items take each value, and those counts are
multinomial with the family's observed shares, so each resample draws one multinomial per family.

The random stream is Python's Mersenne Twister `random()`, which Python guarantees to reproduce for a given integer
seed, so a seed fixes every interval.
"""

from __future__ import annotations

import hashlib
import math
import random
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from statistics import NormalDist

DEFAULT_LEVEL = 0.95
DEFAULT_RESAMPLES = 10_000
DEFAULT_SEED = 271828


@dataclass(frozen=True)
class Interval:
    low: float
    high: float
    method: str
    level: float = DEFAULT_LEVEL

    def overlaps(self, other: Interval) -> bool:
        return self.low <= other.high and other.low <= self.high

    def as_dict(self) -> dict[str, float | str]:
        return {"low": self.low, "high": self.high, "method": self.method, "level": self.level}


def z_for(level: float) -> float:
    return NormalDist().inv_cdf(0.5 + level / 2)


def wilson(successes: int, n: int, level: float = DEFAULT_LEVEL) -> Interval | None:
    """Wilson score interval for successes/n (Wilson 1927); None when n is 0."""
    if n <= 0:
        return None
    if not 0 <= successes <= n:
        raise ValueError("successes must be between 0 and n")
    z = z_for(level)
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    # Exact at the edges (floating point can leave 1e-17 outside [0, 1]).
    low = 0.0 if successes == 0 else max(0.0, center - half)
    high = 1.0 if successes == n else min(1.0, center + half)
    return Interval(low, high, "wilson", level)


def newcombe_difference(s1: int, n1: int, s2: int, n2: int, level: float = DEFAULT_LEVEL) -> Interval | None:
    """Interval for p1 - p2 from two Wilson intervals (Newcombe 1998, method 10)."""
    w1, w2 = wilson(s1, n1, level), wilson(s2, n2, level)
    if w1 is None or w2 is None:
        return None
    p1, p2 = s1 / n1, s2 / n2
    d = p1 - p2
    low = d - math.sqrt((p1 - w1.low) ** 2 + (w2.high - p2) ** 2)
    high = d + math.sqrt((w1.high - p1) ** 2 + (p2 - w2.low) ** 2)
    return Interval(low, high, "newcombe", level)


def derive_seed(base: int, *parts: str) -> int:
    """A seed for one interval, from the run's base seed and what the interval is about (model, pillar, ...), so
    every interval is reproducible and independent of the order intervals are computed in."""
    digest = hashlib.sha256(":".join([str(base), *parts]).encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


@lru_cache(maxsize=4096)
def _binomial_cdf(n: int, p: float) -> tuple[float, ...]:
    """CDF of Binomial(n, p) at 0..n-1 (the last value is 1 by definition)."""
    if p <= 0.0:
        return tuple(1.0 for _ in range(n))
    if p >= 1.0:
        return tuple(0.0 for _ in range(n))
    log_p, log_q = math.log(p), math.log1p(-p)
    cdf, total = [], 0.0
    for k in range(n):
        log_pmf = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * log_p + (n - k) * log_q
        total += math.exp(log_pmf)
        cdf.append(min(total, 1.0))
    return tuple(cdf)


def _binomial(rng: random.Random, n: int, p: float) -> int:
    if n == 0 or p <= 0.0:
        return 0
    if p >= 1.0:
        return n
    return bisect_right(_binomial_cdf(n, p), rng.random())


def _multinomial(rng: random.Random, n: int, shares: list[float]) -> list[int]:
    counts, remaining, mass = [], n, 1.0
    for share in shares[:-1]:
        x = _binomial(rng, remaining, min(1.0, share / mass) if mass > 0 else 0.0)
        counts.append(x)
        remaining -= x
        mass -= share
    counts.append(remaining)
    return counts


def stratified_bootstrap(
    strata: dict[str, list[float]],
    *,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    level: float = DEFAULT_LEVEL,
) -> Interval | None:
    """Percentile interval for the mean of all values, resampling within each stratum (family). None when there
    are no values."""
    groups = []
    total = 0
    for key in sorted(strata):
        values = strata[key]
        if not values:
            continue
        counts = Counter(values)
        categories = sorted(counts)
        n = len(values)
        groups.append((n, categories, [counts[c] / n for c in categories]))
        total += n
    if total == 0:
        return None
    rng = random.Random(seed)
    stats = []
    for _ in range(resamples):
        acc = 0.0
        for n, categories, shares in groups:
            if len(categories) == 1:
                acc += n * categories[0]
                continue
            for value, count in zip(categories, _multinomial(rng, n, shares), strict=True):
                acc += value * count
        stats.append(acc / total)
    stats.sort()
    alpha = 1 - level
    lo_index = math.floor(alpha / 2 * resamples)
    hi_index = max(lo_index, math.ceil((1 - alpha / 2) * resamples) - 1)
    return Interval(stats[lo_index], stats[hi_index], "family-stratified bootstrap (percentile)", level)


def cluster_bootstrap(
    clusters: dict[str, list[float]],
    *,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    level: float = DEFAULT_LEVEL,
) -> Interval | None:
    """Percentile interval for the mean of all values, resampling whole clusters (families) with replacement. None
    when there are no values."""
    groups = [(sum(values), len(values)) for key, values in sorted(clusters.items()) if values]
    if not groups:
        return None
    rng = random.Random(seed)
    k = len(groups)
    stats = []
    for _ in range(resamples):
        total = count = 0.0
        for _ in range(k):
            s, n = groups[int(rng.random() * k)]
            total += s
            count += n
        stats.append(total / count)
    stats.sort()
    alpha = 1 - level
    lo_index = math.floor(alpha / 2 * resamples)
    hi_index = max(lo_index, math.ceil((1 - alpha / 2) * resamples) - 1)
    return Interval(stats[lo_index], stats[hi_index], "family cluster bootstrap (percentile)", level)


def union(*intervals: Interval | None) -> Interval | None:
    """The smallest interval covering all given ones: the conservative combination."""
    present = [i for i in intervals if i is not None]
    if not present:
        return None
    return Interval(
        min(i.low for i in present),
        max(i.high for i in present),
        " + ".join(i.method for i in present),
        min(i.level for i in present),
    )
