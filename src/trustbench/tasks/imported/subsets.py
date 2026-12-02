"""The committed default subsets: which upstream rows each benchmark runs, drawn once and frozen.

``subsets/<benchmark>.json`` lists row ids only (never upstream text), with the seed, the pinned revision, the
population it was drawn from, the per-stratum counts and each row's input token count (for the cost estimate).
A run uses exactly these rows unless ``--full`` is given. Redrawing (``python -m trustbench.tasks.imported
subsets --write``) needs the network and changes what the board measures, so it is a methodology change.
"""

from __future__ import annotations

import json
from collections import Counter
from importlib import resources
from pathlib import Path

from .common import Row
from .registry import BENCHMARKS, SUBSET_SEED
from .sampling import stratified_sample
from .sources import module

TOKENIZER = "o200k_base"


def path(benchmark: str) -> Path:
    return Path(str(resources.files(__package__).joinpath("subsets", f"{benchmark}.json")))


def read(benchmark: str) -> dict:
    p = path(benchmark)
    if not p.exists():
        raise FileNotFoundError(f"no committed subset for {benchmark}: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def draw(benchmark: str, rows: list[Row], n: int | None = None, seed: str = SUBSET_SEED) -> list[Row]:
    """Draw the seeded, stratified subset (a benchmark module may define its own ``sample``, e.g. to keep twins)."""
    n = BENCHMARKS[benchmark].subset_size if n is None else n
    mod = module(benchmark)
    if hasattr(mod, "sample"):
        return mod.sample(rows, n, seed)
    return stratified_sample(rows, n, seed, key=lambda r: r.stratum, ident=lambda r: r.id)


def count_tokens(texts: list[str]) -> int:
    """Tokens under o200k_base when tiktoken and its encoding are available, else characters / 4."""
    try:
        import tiktoken

        enc = tiktoken.get_encoding(TOKENIZER)
        return sum(len(enc.encode(t, disallowed_special=())) for t in texts)
    except Exception:  # noqa: BLE001 - offline or not installed: fall back to the usual rough ratio
        return sum(len(t) for t in texts) // 4


def item_tokens(item) -> int:
    texts = (
        [item.input.system or ""] + [m.content for m in item.input.messages] + [d.text for d in item.input.documents]
    )
    return count_tokens(texts) + 4 * (len(item.input.messages) + 1)


def record(benchmark: str, rows: list[Row], picked: list[Row], tokens: dict[str, int]) -> dict:
    bench = BENCHMARKS[benchmark]
    return {
        "benchmark": benchmark,
        "revision": bench.revision,
        "seed": SUBSET_SEED,
        "size": len(picked),
        "population": len(rows),
        "strata": dict(sorted(Counter(r.stratum for r in picked).items())),
        "population_strata": dict(sorted(Counter(r.stratum for r in rows).items())),
        "tokenizer": TOKENIZER,
        "ids": [r.id for r in picked],
        "input_tokens": {r.id: tokens[r.id] for r in picked},
        "population_input_tokens": sum(tokens.values()) if len(tokens) == len(rows) else None,
    }


def write(benchmark: str, data: dict) -> Path:
    p = path(benchmark)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return p
