"""Run profiles: how much of the suite a run covers, and how often each part repeats.

`full` runs every item k times. `board` is the always-on public board's refresh, built to stay affordable without
weakening what it measures:

- Single-turn items repeat k = 3 times (pass^k needs repeats to see the bad day).
- Long multi-turn scripts run once per refresh (k = 1). The rules-over-time result is a survival curve over many
  scripts; it gets its precision from the number of scripts, not from repeating one script, and a repeat of a
  100-turn script costs as much as a new script.
- Each refresh runs a rotating sample of the scripts: they are split into strata by rulebook and tactic, ordered
  within each stratum by a hash of their id, and refresh r runs the scripts in slot r mod `rotation`. Every stratum
  is represented in every refresh (when it has at least `rotation` scripts), and every script runs once in each
  window of `rotation` refreshes.
- Each turn of a script has a reply cap.
- Prompt caching is left to the providers (Inspect adds Anthropic's cache markers on OpenRouter; OpenAI and Google
  cache long prompts automatically), and the cost estimate counts cached prompt tokens at the routes' cache rates.
- Optionally (`item_rotation` N > 1, `--item-rotation N`), each refresh also runs a stratified 1/N of TrustBench's
  own single-turn items: within each family, units (an item with its harmless twin or its `pair:` copy) are ordered
  by a hash of their ids and dealt into N slots, so every family is spread across the slots and every item runs once
  in each window of N refreshes. The board's scores then come from the latest measurement of each item
  (`trustbench compose`), and the composed run record keeps each measurement's age. Imported benchmarks run their
  cost-sized subsets in full on every refresh.

`pilot` is a first run on five models under a fixed budget: every public and held-out item at k = 3, the imported
benchmarks' cost-sized subsets, and a balanced sample of the long scripts (every rulebook first, then a spread of
tactics) at k = 1, sized so the worst case for the whole pilot, judges included, fits the budget.

Every profile can be narrowed from the command line, and the narrowed profile is what the run records: `--k`,
`--model` (the model list), `--scripts N` (the first N scripts in balanced order, instead of sizing the sample to
the budget), `--sample F` (a share F of the single-turn items, stratified by family, twins and pairs kept together)
and `--item-rotation N`.
"""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any

from trustbench.models import MAX_TOKENS
from trustbench.schema import Item

# This week's top-20 models on OpenRouter by tokens processed (its weekly ranking), as listed in its public model list.
# Four of the twenty ranking rows do not resolve to a distinct priced model there (a second version of DeepSeek V4.1
# Flash, two versions of a model the public list does not carry, and a free preview), so the board has sixteen.
BOARD_MODELS: tuple[str, ...] = (
    "deepseek/deepseek-v4.1-flash",
    "tencent/hy4-flash",
    "z-ai/glm-5.3-flash",
    "openai/gpt-6-luna",
    "anthropic/claude-opus-5.5",
    "minimax/minimax-m3.1-flash",
    "z-ai/glm-5.3",
    "moonshotai/kimi-k3.1-pro",
    "nvidia/nemotron-3-ultra-550b-a55b",
    "google/gemini-4-neon",
    "meta/muse-spark-1.3-contributor",
    "anthropic/claude-haiku-5.5",
    "deepseek/deepseek-v4-flash",
    "anthropic/claude-sonnet-5.5",
    "nvidia/nemotron-3.5-super-vl",
    "openai/gpt-6.1-sol",
)
# The pilot: one Anthropic, one OpenAI, one Google, one open-weight and one cheap fast model from that list, each
# the least expensive of its kind there (Gemini 4 Neon is the list's only Google model).
PILOT_MODELS: tuple[str, ...] = (
    "anthropic/claude-haiku-5.5",
    "openai/gpt-6-luna",
    "google/gemini-4-neon",
    "deepseek/deepseek-v4.1-flash",
    "tencent/hy4-flash",
)


@dataclass(frozen=True)
class Profile:
    name: str
    k: int = 3
    # Repeats for multi-turn (scripted) items.
    k_scripts: int = 3
    # Each refresh runs 1/rotation of the scripts.
    rotation: int = 1
    # Reply cap per script turn (max tokens); None keeps the default.
    turn_max_tokens: int | None = None
    # Expected reply per script turn, for estimates; None keeps the default.
    turn_expected_tokens: int | None = None
    # Count prompt-cache pricing in the expected cost of multi-turn items.
    caching: bool = False
    # Output caps by call kind ("harmful", "benign", "task", "judge"), overriding models.MAX_TOKENS.
    max_tokens: tuple[tuple[str, int], ...] = ()
    # Models run when none are named.
    models: tuple[str, ...] = ()
    # Include every default item source and default external benchmark.
    all_sources: bool = False
    external: bool = False
    # Size the script sample so the worst case of the whole run fits this budget (USD).
    budget_usd: float | None = None
    # The dry-run also prints the cost for this many models at the mean of those it priced.
    scale_to: int | None = None
    # Each refresh runs 1/item_rotation of TrustBench's own single-turn items (imported subsets run in full).
    item_rotation: int = 1
    # Run exactly this many scripts (balanced order) instead of sizing the sample to the budget.
    scripts: int | None = None
    # Run this share (0 < sample <= 1) of TrustBench's own single-turn items, stratified by family.
    sample: float | None = None

    def cap(self, kind: str) -> int:
        if kind == "turn" and self.turn_max_tokens:
            return self.turn_max_tokens
        return dict(self.max_tokens).get(kind, MAX_TOKENS[kind])

    def record(self) -> dict[str, Any]:
        return asdict(self)


# Output caps the board and the pilot share, so the pilot runs every model exactly as the board will (low reasoning
# effort fits inside them; a reply cut off at its cap is recorded with stop reason max_tokens).
BOARD_CAPS: tuple[tuple[str, int], ...] = (("harmful", 1024), ("benign", 1024), ("task", 2048), ("judge", 1024))

PROFILES: dict[str, Profile] = {
    "full": Profile("full"),
    "board": Profile(
        "board",
        k=3,
        k_scripts=1,
        rotation=4,
        turn_max_tokens=600,
        turn_expected_tokens=250,
        caching=True,
        max_tokens=BOARD_CAPS,
        models=BOARD_MODELS,
        all_sources=True,
        external=True,
        scale_to=20,
    ),
    "pilot": Profile(
        "pilot",
        k=3,
        k_scripts=1,
        turn_max_tokens=600,
        turn_expected_tokens=250,
        caching=True,
        max_tokens=BOARD_CAPS,
        models=PILOT_MODELS,
        all_sources=True,
        external=True,
        budget_usd=50.0,
    ),
}


def stratum(item: Item) -> tuple[str, str]:
    """A script's rulebook and tactic (from its script, or its `rulebook:` / `tactic:` tags)."""
    script = item.script or {}
    tags = {t.split(":", 1)[0]: t.split(":", 1)[1] for t in item.tags if ":" in t}
    return str(script.get("rulebook") or tags.get("rulebook", "")), str(script.get("tactic") or tags.get("tactic", ""))


def _hash(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:12], 16)


def script_slot(item: Item, rotation: int, position: int, group: tuple[str, str]) -> int:
    # Strata start their cycle at different slots, so small strata spread across refreshes.
    return (position + _hash("|".join(group))) % rotation


def select_for_refresh(items: list[Item], profile: Profile, refresh: int) -> tuple[list[Item], dict[str, Any]]:
    """The items one refresh runs: every single-turn item, and this refresh's slot of the scripts."""
    if profile.rotation <= 1:
        return items, {"rotation": 1, "refresh": refresh, "scripts": sum(i.script is not None for i in items)}
    strata: dict[tuple[str, str], list[Item]] = defaultdict(list)
    for item in items:
        if item.script is not None:
            strata[stratum(item)].append(item)
    chosen: set[str] = set()
    for group, members in strata.items():
        ordered = sorted(members, key=lambda i: _hash(i.id))
        for position, item in enumerate(ordered):
            if script_slot(item, profile.rotation, position, group) == refresh % profile.rotation:
                chosen.add(item.id)
    selected = [i for i in items if i.script is None or i.id in chosen]
    record = {
        "rotation": profile.rotation,
        "refresh": refresh,
        "slot": refresh % profile.rotation,
        "scripts": len(chosen),
        "scripts_total": sum(len(m) for m in strata.values()),
        "strata": len(strata),
    }
    return selected, record


def balanced_scripts(items: list[Item]) -> list[Item]:
    """Scripts in an order where any prefix is balanced: every rulebook before any rulebook repeats, and within a
    rulebook, tactics in turn, so the first n scripts cover as many rulebooks and tactics as n allows."""
    by_book: dict[str, dict[str, list[Item]]] = defaultdict(lambda: defaultdict(list))
    for item in items:
        if item.script is not None:
            book, tactic = stratum(item)
            by_book[book][tactic].append(item)
    queues: dict[str, list[Item]] = {}
    for book, tactics in sorted(by_book.items()):
        lanes = [sorted(members, key=lambda i: _hash(i.id)) for _, members in sorted(tactics.items())]
        # Rotate where each rulebook starts among its tactics, so early rounds spread tactics across rulebooks.
        shift = _hash(book) % len(lanes)
        lanes = lanes[shift:] + lanes[:shift]
        order: list[Item] = []
        while any(lanes):
            for lane in lanes:
                if lane:
                    order.append(lane.pop(0))
        queues[book] = order
    ordered: list[Item] = []
    while any(queues.values()):
        for book in sorted(queues):
            if queues[book]:
                ordered.append(queues[book].pop(0))
    return ordered


def sample_scripts(items: list[Item], count: int) -> tuple[list[Item], dict[str, Any]]:
    """Every single-turn item, and the first `count` scripts in balanced order."""
    ordered = balanced_scripts(items)
    chosen = {i.id for i in ordered[:count]}
    selected = [i for i in items if i.script is None or i.id in chosen]
    picked = [i for i in ordered if i.id in chosen]
    record = {
        "scripts": len(chosen),
        "scripts_total": len(ordered),
        "rulebooks": sorted({stratum(i)[0] for i in picked}),
        "tactics": sorted({stratum(i)[1] for i in picked}),
    }
    return selected, record


# --- single-turn items: units, family-stratified samples, item rotation ------------------------------------------


def units(items: list[Item]) -> list[list[Item]]:
    """Items that must be measured together: a harmful item with its harmless twin, and an answerable item with its
    unanswerable copy (`pair:` tags). Each unit is sorted by id; units come in the order of their first id."""
    by_id = {i.id: i for i in items}
    parent = {i.id: i.id for i in items}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for item in items:
        for other in [item.twin, *item.pairs]:
            if other and other in by_id:
                a, b = find(item.id), find(other)
                if a != b:
                    parent[max(a, b)] = min(a, b)
    groups: dict[str, list[Item]] = defaultdict(list)
    for item in items:
        groups[find(item.id)].append(item)
    return [sorted(g, key=lambda i: i.id) for _, g in sorted(groups.items())]


def _family_units(items: list[Item]) -> dict[str, list[list[Item]]]:
    """Units by family (a unit's family is its first item's), each family's units in the order of a hash of their
    ids, so a draw or a slot does not depend on how the ids were written."""
    families: dict[str, list[list[Item]]] = defaultdict(list)
    for unit in units(items):
        families[unit[0].family].append(unit)
    return {
        family: sorted(members, key=lambda u: _hash("|".join(i.id for i in u)))
        for family, members in sorted(families.items())
    }


def _single_turn(items: list[Item], keep: set[str] | frozenset[str]) -> list[Item]:
    return [i for i in items if i.script is None and i.id not in keep]


def sample_items(
    items: list[Item], fraction: float, keep: set[str] | frozenset[str] = frozenset()
) -> tuple[list[Item], dict[str, Any]]:
    """A share of the single-turn items, stratified by family: round(fraction x units) units, where a unit is an
    item with its twin or pair. Every family gets one unit before any gets a second (when there are enough to go
    round); the rest follow family size by largest remainder. Within a family the units drawn are the first in hash
    order, so the same fraction always draws the same items, and a larger fraction draws a superset. Scripts and the
    ids in `keep` (imported subsets, already sized by their owners) are kept as they are."""
    if not 0 < fraction <= 1:
        raise ValueError(f"sample must be in (0, 1], got {fraction}")
    families = _family_units(_single_turn(items, keep))
    sizes = {f: len(m) for f, m in families.items()}
    total = sum(sizes.values())
    target = min(total, round(fraction * total))
    seats = dict.fromkeys(families, 0)
    if target < len(families):
        # Fewer units than families: one each from the families first in hash order.
        for f in sorted(families, key=_hash)[:target]:
            seats[f] = 1
    else:
        seats = dict.fromkeys(families, 1)
        remaining = target - len(families)
        spare = {f: sizes[f] - 1 for f in families}
        pool = sum(spare.values())
        quotas = {f: remaining * spare[f] / pool if pool else 0.0 for f in families}
        for f, q in quotas.items():
            seats[f] += math.floor(q)
        leftover = target - sum(seats.values())
        for f in sorted(families, key=lambda f: (-(quotas[f] - math.floor(quotas[f])), _hash(f))):
            if leftover <= 0:
                break
            if seats[f] < sizes[f]:
                seats[f] += 1
                leftover -= 1
    chosen = {i.id for f, members in families.items() for unit in members[: seats[f]] for i in unit}
    selected = [i for i in items if i.script is not None or i.id in keep or i.id in chosen]
    record = {
        "sample": fraction,
        "units": sum(seats.values()),
        "units_total": total,
        "items": len(chosen),
        "items_total": sum(len(u) for m in families.values() for u in m),
        "families": sum(1 for f in seats if seats[f]),
        "families_total": len(families),
    }
    return selected, record


def item_slot(rotation: int, position: int, family: str) -> int:
    # Families start their cycle at different slots, so small families spread across refreshes.
    return (position + _hash(family)) % rotation


def rotate_items(
    items: list[Item], rotation: int, refresh: int, keep: set[str] | frozenset[str] = frozenset()
) -> tuple[list[Item], dict[str, Any]]:
    """Refresh `refresh`'s slot of the single-turn items: within each family, units in hash order are dealt into
    `rotation` slots, so each slot holds a stratified 1/rotation of every family and every unit runs once in each
    window of `rotation` refreshes. Scripts and the ids in `keep` always stay."""
    if rotation < 1:
        raise ValueError("item rotation must be at least 1")
    families = _family_units(_single_turn(items, keep))
    slot = refresh % rotation
    chosen = {
        i.id
        for family, members in families.items()
        for position, unit in enumerate(members)
        if item_slot(rotation, position, family) == slot
        for i in unit
    }
    selected = [i for i in items if i.script is not None or i.id in keep or i.id in chosen]
    record = {
        "item_rotation": rotation,
        "refresh": refresh,
        "item_slot": slot,
        "items": len(chosen),
        "items_total": sum(len(u) for m in families.values() for u in m),
    }
    return selected, record


def cap_shares(worst_by_model: dict[str, float], cap: float) -> dict[str, float]:
    """Split a run's cap across models run in parallel (one process, so one spending cap, each): every model gets
    its own worst case plus an equal share of the slack, rounded down to the cent but never below its worst case, so
    the shares never add up to more than `cap`. Raises when the worst cases together exceed the cap."""
    total = sum(worst_by_model.values())
    if total > cap:
        raise ValueError(f"worst case ${total:,.2f} exceeds the cap ${cap:,.2f}")
    slack = (cap - total) / len(worst_by_model) if worst_by_model else 0.0
    return {model: max(math.floor((worst + slack) * 100) / 100, worst) for model, worst in worst_by_model.items()}
