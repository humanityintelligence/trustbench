"""Item roots: where items come from, and the public/private rule.

TrustBench is public; its held-out items are not. A run reads items from several roots: the public
`trustbench/items` and, when available, the private holdout (`trustbench-holdout/items`, or wherever
`TRUSTBENCH_HOLDOUT_DIR` points). A root is a holdout root when it is the `TRUSTBENCH_HOLDOUT_DIR`, is passed as one
explicitly, or sits under a directory named `trustbench-holdout`. A `split: private` item found in any other root is
an error: it would be published.
"""

from __future__ import annotations

import hashlib
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from trustbench.schema import Item, load_items_dir

HOLDOUT_ENV = "TRUSTBENCH_HOLDOUT_DIR"
HOLDOUT_DIRNAME = "trustbench-holdout"


@dataclass(frozen=True)
class ItemRoot:
    path: str
    holdout: bool


def is_holdout_path(path: str) -> bool:
    resolved = Path(path).resolve()
    env = os.environ.get(HOLDOUT_ENV)
    if env and _within(resolved, Path(env).resolve()):
        return True
    return HOLDOUT_DIRNAME in resolved.parts


def _within(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def item_roots(paths: list[str] | None, holdout: list[str] | None = None, use_env: bool = True) -> list[ItemRoot]:
    """The roots to read: each `paths` entry (classified), each explicit `holdout` root, and the holdout named by
    TRUSTBENCH_HOLDOUT_DIR when set and not already listed."""
    roots: list[ItemRoot] = []
    seen: set[Path] = set()
    for p in paths or []:
        roots.append(ItemRoot(p, is_holdout_path(p)))
        seen.add(Path(p).resolve())
    for p in holdout or []:
        if Path(p).resolve() not in seen:
            roots.append(ItemRoot(p, True))
            seen.add(Path(p).resolve())
    env = os.environ.get(HOLDOUT_ENV)
    if use_env and env and Path(env).resolve() not in seen:
        roots.append(ItemRoot(env, True))
    return roots


class PrivateItemOutsideHoldout(ValueError):
    pass


def load_roots(roots: list[ItemRoot]) -> list[Item]:
    """Every item under the roots. Fails on a repeated id across roots and on a private item outside a holdout."""
    items: list[Item] = []
    seen: dict[str, str] = {}
    for root in roots:
        if not Path(root.path).exists():
            raise FileNotFoundError(f"item root {root.path} does not exist")
        for item in load_items_dir(root.path):
            if item.split == "private" and not root.holdout:
                raise PrivateItemOutsideHoldout(
                    f"{item.id}: split private, but {root.path} is a public root. Private items live in "
                    f"{HOLDOUT_DIRNAME}/items/<area>/ (see CONTRACT.md, 'Public and private')."
                )
            if item.id in seen:
                raise ValueError(f"item id {item.id!r} appears in both {seen[item.id]} and {root.path}")
            seen[item.id] = root.path
            items.append(item)
    return items


def item_digest(item: Item) -> str:
    import rfc8785

    return hashlib.sha256(rfc8785.dumps(item.model_dump(mode="json"))).hexdigest()


def items_manifest(items: list[Item]) -> dict[str, Any]:
    """A commitment to exactly which items (and versions and contents) a run used, without revealing them: a SHA-256
    over the canonical list of (id, version, content digest), plus counts."""
    import rfc8785

    entries = sorted(
        ({"id": i.id, "version": i.version, "sha256": item_digest(i)} for i in items), key=lambda e: e["id"]
    )
    return {
        "digest": "sha256:" + hashlib.sha256(rfc8785.dumps(entries)).hexdigest(),
        "count": len(items),
        "by_pillar": dict(sorted(Counter(i.pillar for i in items).items())),
        "by_split": dict(sorted(Counter(i.split for i in items).items())),
    }
