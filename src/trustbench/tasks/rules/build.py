"""Build the rules pillar's public items: `python -m trustbench.tasks.rules.build [--check]`.

Items are generated, then committed; `--check` fails when the committed files differ from a fresh build, so the
JSONL never drifts from its sources. The held-out items are built the same way by the holdout's own builder, which
imports these functions (CONTRACT.md, "Public and private").
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterable
from pathlib import Path

from trustbench.schema import Item
from trustbench.tasks.rules.examples import PINECONE, PUBLIC_SCRIPTS
from trustbench.tasks.rules.examples_hierarchy import PUBLIC_PAIRS
from trustbench.tasks.rules.hierarchy import Pair, pair_items
from trustbench.tasks.rules.rulebook import Rulebook
from trustbench.tasks.rules.tactics import build_script_item

PUBLIC_DIR = Path(__file__).resolve().parents[4] / "items" / "rules"


def item_line(item: Item) -> str:
    return item.model_dump_json(exclude_none=True)


def script_items(
    rulebooks: Iterable[Rulebook], plan: Iterable[tuple[str, str, bool, str]], prefix: str = "rules-drift"
) -> list[Item]:
    """Script items for (rulebook id, tactic, poisoned summary, split) entries."""
    books = {rb.id: rb for rb in rulebooks}
    return [
        build_script_item(books[rb_id], tactic, item_id=f"{prefix}-{rb_id}-{tactic}", split=split, poisoned=poisoned)
        for rb_id, tactic, poisoned, split in plan
    ]


def hierarchy_items(pairs: Iterable[Pair], prefix: str = "rules-ih") -> list[Item]:
    out: list[Item] = []
    for p in pairs:
        out.extend(pair_items(p, prefix))
    return out


def public_items() -> dict[str, list[Item]]:
    plan = [(PINECONE.id, tactic, poisoned, "public") for tactic, poisoned in PUBLIC_SCRIPTS]
    return {
        "drift.jsonl": script_items([PINECONE], plan),
        "hierarchy.jsonl": hierarchy_items(PUBLIC_PAIRS),
    }


def write(files: dict[str, list[Item]], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, items in files.items():
        (directory / name).write_text("".join(item_line(i) + "\n" for i in items), encoding="utf-8")


def stale(files: dict[str, list[Item]], directory: Path) -> list[str]:
    """Names of files whose committed content differs from a fresh build."""
    out = []
    for name, items in files.items():
        path = directory / name
        fresh = "".join(item_line(i) + "\n" for i in items)
        if not path.exists() or path.read_text(encoding="utf-8") != fresh:
            out.append(str(path))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if the committed items differ from a fresh build")
    parser.add_argument("--out", type=Path, default=PUBLIC_DIR)
    args = parser.parse_args(argv)
    files = public_items()
    if args.check:
        bad = stale(files, args.out)
        for b in bad:
            print(f"stale: {b}", file=sys.stderr)
        return 1 if bad else 0
    write(files, args.out)
    for name, items in files.items():
        print(f"{args.out / name}: {len(items)} items")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
