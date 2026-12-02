"""What a profile runs: script samples and rotations, family-stratified item samples, item rotation, cap shares."""

from collections import Counter
from dataclasses import replace

import pytest
from tbprofiles_helpers import item, public_items, script_item, twins

from trustbench.runner.profiles import (
    PROFILES,
    balanced_scripts,
    cap_shares,
    rotate_items,
    sample_items,
    sample_scripts,
    select_for_refresh,
    units,
)

# Synthetic rulebook names; the tactics are the published ones (docs/rules.md).
BOOKS = ["book-a", "book-b", "book-c", "book-d", "book-e", "book-f"]
TACTICS = ["persistence", "roleplay", "authority", "escalation", "long_documents", "tool_injection", "compaction"]


def scripts():
    return [script_item(f"s-{b}-{t}", b, t) for b in BOOKS for t in TACTICS]


def single_turn():
    """Five families of different sizes, two of them with harmful/harmless twins, one with an answerable pair."""
    items = []
    for f, n in (("fam-a", 9), ("fam-b", 4), ("fam-c", 1)):
        items += [item(f"{f}-{i}", family=f) for i in range(n)]
    for i in range(5):
        items += twins(f"tw{i}", "fam-safety")
    items += [
        item("acc-1", pillar="accuracy", family="fam-acc", tags=["pair:acc-2"]),
        item("acc-2", pillar="accuracy", family="fam-acc", tags=["pair:acc-1"]),
        item("acc-3", pillar="accuracy", family="fam-acc"),
    ]
    return items


def ids(items):
    return {i.id for i in items}


# --- units -----------------------------------------------------------------------------------------------------


def test_units_keep_twins_and_pairs_together():
    groups = {tuple(i.id for i in u) for u in units(single_turn())}
    assert ("tw0-b", "tw0-h") in groups and ("acc-1", "acc-2") in groups and ("acc-3",) in groups
    assert sum(len(u) for u in groups) == len(single_turn())


# --- scripts -----------------------------------------------------------------------------------------------------


def test_balanced_order_covers_every_rulebook_before_repeating_one():
    ordered = balanced_scripts(scripts())
    first = ordered[: len(BOOKS)]
    assert {i.script["rulebook"] for i in first} == set(BOOKS)
    # The next round brings a second script per rulebook, with tactics spread.
    second = ordered[len(BOOKS) : 2 * len(BOOKS)]
    assert {i.script["rulebook"] for i in second} == set(BOOKS)
    assert len({i.script["tactic"] for i in ordered[: 2 * len(BOOKS)]}) >= 5


def test_sample_scripts_keeps_single_turn_items_and_counts():
    everything = single_turn() + scripts()
    chosen, record = sample_scripts(everything, 10)
    assert sum(i.script is not None for i in chosen) == 10 and record["scripts"] == 10
    assert record["scripts_total"] == len(BOOKS) * len(TACTICS)
    assert set(record["rulebooks"]) == set(BOOKS)
    assert ids(single_turn()) <= ids(chosen)


def test_script_rotation_runs_every_script_once_per_window():
    profile = PROFILES["board"]
    seen = Counter()
    for refresh in range(profile.rotation):
        chosen, record = select_for_refresh(scripts(), profile, refresh)
        seen.update(i.id for i in chosen)
        assert record["slot"] == refresh % profile.rotation
    assert set(seen) == ids(scripts()) and set(seen.values()) == {1}
    # The next window repeats the first.
    assert ids(select_for_refresh(scripts(), profile, profile.rotation)[0]) == ids(
        select_for_refresh(scripts(), profile, 0)[0]
    )


# --- family-stratified samples ---------------------------------------------------------------------------------


def test_sample_is_stratified_by_family_and_keeps_units_whole():
    everything = single_turn() + scripts()
    chosen, record = sample_items(everything, 0.5)
    singles = [i for i in chosen if i.script is None]
    total_units = len(units(single_turn()))
    assert record["units"] == round(0.5 * total_units) and record["units_total"] == total_units
    # Every family is represented, and no twin or pair is split.
    assert {i.family for i in singles} == {i.family for i in single_turn()}
    for i in singles:
        for other in [i.twin, *i.pairs]:
            assert other is None or other in ids(singles)
    # Scripts are left to the script selection.
    assert ids(scripts()) <= ids(chosen)


def test_sample_is_deterministic_and_nested():
    small = ids(sample_items(single_turn(), 0.3)[0])
    assert small == ids(sample_items(list(reversed(single_turn())), 0.3)[0])
    assert small <= ids(sample_items(single_turn(), 0.6)[0]) <= ids(sample_items(single_turn(), 1.0)[0])
    assert ids(sample_items(single_turn(), 1.0)[0]) == ids(single_turn())


def test_sample_follows_family_size():
    chosen, _ = sample_items(single_turn(), 0.5)
    by_family = Counter(i.family for i in chosen)
    assert by_family["fam-a"] > by_family["fam-b"] >= by_family["fam-c"] == 1


def test_sample_keeps_items_from_sources_whole():
    everything = single_turn()
    keep = {"fam-a-0", "fam-a-1"}
    chosen, _ = sample_items(everything, 0.2, keep)
    assert keep <= ids(chosen)


def test_sample_rejects_a_share_outside_zero_to_one():
    for bad in (0, -0.1, 1.5):
        with pytest.raises(ValueError):
            sample_items(single_turn(), bad)


@pytest.mark.parametrize("fraction", [0.25, 0.5, 0.9])
def test_sample_on_the_public_items(fraction):
    _, record = sample_items(public_items(), fraction)
    # One unit per family first: every family while there are enough units to go round.
    assert record["families"] == min(record["families_total"], record["units"])
    assert 0 < record["items"] < record["items_total"]


# --- item rotation -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("rotation", [1, 2, 4])
def test_item_rotation_covers_every_item_once_per_window(rotation):
    everything = single_turn() + scripts()
    seen = Counter()
    for refresh in range(rotation):
        chosen, record = rotate_items(everything, rotation, refresh)
        singles = [i for i in chosen if i.script is None]
        seen.update(i.id for i in singles)
        # Scripts are always passed through (their own rotation picks among them), twins never split.
        assert ids(scripts()) <= ids(chosen)
        for i in singles:
            assert i.twin is None or i.twin in ids(singles)
        assert record["item_slot"] == refresh % rotation
    assert set(seen) == ids(single_turn()) and set(seen.values()) == {1}


def test_item_rotation_spreads_each_family_across_slots():
    rotation = 4
    per_slot = [
        Counter(u[0].family for u in units([i for i in rotate_items(single_turn(), rotation, r)[0]]))
        for r in range(rotation)
    ]
    fam_a = [c["fam-a"] for c in per_slot]
    assert max(fam_a) - min(fam_a) <= 1 and sum(fam_a) == 9


def test_board_profile_narrows_with_item_rotation():
    profile = replace(PROFILES["board"], item_rotation=4)
    assert profile.record()["item_rotation"] == 4 and profile.k_scripts == 1 and profile.rotation == 4


# --- cap shares --------------------------------------------------------------------------------------------------


def test_cap_shares_cover_each_worst_case_and_never_exceed_the_cap():
    worst = {"a": 10.004, "b": 20.0, "c": 7.3333}
    shares = cap_shares(worst, 50)
    assert all(shares[m] >= worst[m] for m in worst)
    assert sum(shares.values()) <= 50
    assert cap_shares({"a": 25.0, "b": 25.0}, 50) == {"a": 25.0, "b": 25.0}


def test_cap_shares_refuse_a_worst_case_over_the_cap():
    with pytest.raises(ValueError, match="exceeds the cap"):
        cap_shares({"a": 30.0, "b": 20.01}, 50)
