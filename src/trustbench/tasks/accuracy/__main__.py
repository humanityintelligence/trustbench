"""Regenerate the public sample: `python -m trustbench.tasks.accuracy`."""

from __future__ import annotations

from . import PUBLIC_ITEMS
from .build import write_jsonl
from .public import build_public

if __name__ == "__main__":
    built = build_public()
    write_jsonl([b.item for b in built], PUBLIC_ITEMS / "public.jsonl")
    print(f"wrote {len(built)} items to {PUBLIC_ITEMS / 'public.jsonl'}")
