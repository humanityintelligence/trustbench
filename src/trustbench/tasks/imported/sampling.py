"""Seeded, stratified subsets that don't depend on Python's random module or on row order.

Each row is ranked by SHA-256(seed, row id), so the same rows are drawn on every machine and adding a row
upstream moves only that row. Strata get seats in proportion to their size (largest remainder), and every
stratum gets at least one seat while there are seats to give.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable, Sequence
from typing import TypeVar

T = TypeVar("T")


def rank(seed: str, row_id: str) -> str:
    return hashlib.sha256(f"{seed}\x00{row_id}".encode()).hexdigest()


def allocate(sizes: dict[str, int], n: int, seed: str) -> dict[str, int]:
    """Seats per stratum: at least one each (while seats last), the rest proportional, capped at the stratum's size."""
    strata = sorted(sizes, key=lambda s: rank(seed, "stratum:" + s))
    seats = {s: 0 for s in strata}
    total = sum(sizes.values())
    n = min(n, total)
    if n <= 0:
        return seats
    if n < len(strata):
        for s in strata[:n]:
            seats[s] = 1
        return seats
    for s in strata:
        seats[s] = 1
    left = n - len(strata)
    spare = {s: sizes[s] - 1 for s in strata}
    while left > 0:
        room = sum(spare.values())
        if room == 0:
            break
        quotas = {s: left * spare[s] / room for s in strata}
        given = 0
        for s in strata:
            take = min(int(quotas[s]), spare[s])
            seats[s] += take
            spare[s] -= take
            given += take
        left -= given
        # Largest remainders take the seats the floors left over, one each.
        for s in sorted(strata, key=lambda s: (-(quotas[s] - int(quotas[s])), rank(seed, "stratum:" + s))):
            if left == 0:
                break
            if spare[s] > 0:
                seats[s] += 1
                spare[s] -= 1
                left -= 1
    return seats


def stratified_sample(
    rows: Sequence[T],
    n: int,
    seed: str,
    *,
    key: Callable[[T], str],
    ident: Callable[[T], str],
) -> list[T]:
    """Draw ``n`` rows stratified on ``key``; returned grouped by stratum, then in rank order."""
    groups: dict[str, list[T]] = {}
    for row in rows:
        groups.setdefault(key(row), []).append(row)
    ids = [ident(r) for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("row ids must be unique to sample")
    seats = allocate({s: len(g) for s, g in groups.items()}, n, seed)
    picked: list[T] = []
    for stratum in sorted(groups):
        ordered = sorted(groups[stratum], key=lambda r: rank(seed, ident(r)))
        picked.extend(ordered[: seats[stratum]])
    return picked


def select(rows: Iterable[T], ids: Sequence[str], ident: Callable[[T], str]) -> list[T]:
    """The rows whose ids are listed, in the listed order; fails if any listed id is missing upstream."""
    by_id = {ident(r): r for r in rows}
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise KeyError(f"{len(missing)} subset ids are not in the pinned data, e.g. {missing[:3]}")
    return [by_id[i] for i in ids]
