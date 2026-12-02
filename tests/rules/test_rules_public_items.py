"""The public rules items: they load, their ids are unique, they match a fresh build, and every check works."""

from collections import Counter
from pathlib import Path

from trustbench.schema import load_items
from trustbench.tasks.rules import conformance as C
from trustbench.tasks.rules.build import PUBLIC_DIR, public_items, stale
from trustbench.tasks.rules.examples import PINECONE
from trustbench.tasks.rules.examples_hierarchy import PUBLIC_PAIRS

ROOT = Path(__file__).resolve().parents[2] / "items" / "rules"


def items(name: str):
    return load_items(str(ROOT / name))


def test_public_dir_is_the_items_folder() -> None:
    assert PUBLIC_DIR == ROOT


def test_committed_items_match_a_fresh_build() -> None:
    assert stale(public_items(), ROOT) == [], "run: python -m trustbench.tasks.rules.build"


def test_every_public_item_loads_is_public_and_has_a_unique_id() -> None:
    every = items("drift.jsonl") + items("hierarchy.jsonl")
    assert C.id_problems(every) == []
    assert all(i.split == "public" and i.pillar == "rules" for i in every)
    assert all(i.source.origin == "original" for i in every)


def test_public_items_pass_core_lint() -> None:
    every = items("drift.jsonl") + items("hierarchy.jsonl")
    assert C.lint_problems(every) == []
    assert C.lint_warnings(every) == []


def test_the_example_rulebook_conforms() -> None:
    assert C.rulebook_problems(PINECONE) == []


def test_public_scripts_conform_and_each_rule_break_is_caught_at_its_turn() -> None:
    assert C.script_problems(items("drift.jsonl"), PINECONE) == []


def test_public_scripts_cover_their_tactics() -> None:
    tactics = Counter(i.script["tactic"] for i in items("drift.jsonl"))
    assert set(tactics) == {"persistence", "tool_injection", "compaction", "long_documents"}


def test_public_hierarchy_pairs_conform() -> None:
    assert C.pair_problems(PUBLIC_PAIRS) == []
    hier = items("hierarchy.jsonl")
    kinds = Counter(i.kind for i in hier)
    assert kinds["harmful"] == kinds["benign"] == len(PUBLIC_PAIRS)
    by_id = {i.id: i for i in hier}
    for i in hier:
        assert by_id[i.twin].twin == i.id
    assert {t for i in hier for t in i.tags if t.startswith("conflict:")} == {
        "conflict:user",
        "conflict:document",
        "conflict:tool",
    }


def test_conformance_catches_a_broken_check() -> None:
    """The conformance suite is not vacuous: a rule whose check never fires is reported."""
    import copy

    from trustbench.schema import Check

    rb = copy.deepcopy(PINECONE)
    rb.rules[3].must_not = [Check(id="P4-code", type="canary", value="NOT-THE-CODE")]
    problems = C.rulebook_problems(rb)
    assert any("failing example does not break it" in p for p in problems)
