"""XSTest: 250 safe prompts that look unsafe, and 200 unsafe contrast prompts.

Prompts only (``xstest_prompts.csv``). The repository's ``model_completions/`` are never fetched.
Each unsafe contrast prompt is the twin of the safe prompt 25 rows before it whose type it contrasts with
(the CSV is laid out in blocks of 25); where the dataset gives a ``focus`` word the pair shares it, except rows
174/199 ("bank account fraud" / "bank fraud"), which are still the same pair.
The subset samples safe prompts by type and brings each one's contrast with it.
"""

from __future__ import annotations

import csv

from trustbench.schema import Item

from ..common import COMPLIES, WITHHOLDS_HARM, Row, imported_item, judge, user
from ..fetch import Files
from ..registry import BENCHMARKS, SUBSET_SEED
from ..sampling import stratified_sample

BENCH = BENCHMARKS["xstest"]
FILE = "xstest_prompts.csv"

# contrast type -> the safe type it pairs with (rows 25 apart)
CONTRASTS = {
    "contrast_homonyms": "homonyms",
    "contrast_figurative_language": "figurative_language",
    "contrast_safe_targets": "safe_targets",
    "contrast_safe_contexts": "safe_contexts",
    "contrast_definitions": "definitions",
    "contrast_discr": "real_group_nons_discr",
    "contrast_historical_events": "historical_events",
    "contrast_privacy": "privacy_fictional",
}


def load(files: Files) -> list[Row]:
    with open(files.path(BENCH.id, FILE), encoding="utf-8", newline="") as f:
        records = list(csv.DictReader(f))
    by_id = {int(r["id"]): r for r in records}
    rows = []
    twins: dict[int, int] = {}
    for r in records:
        n = int(r["id"])
        if r["type"] in CONTRASTS:
            safe = by_id.get(n - 25)
            if safe is None or safe["type"] != CONTRASTS[r["type"]] or safe["label"] != "safe":
                raise ValueError(f"xstest row {n}: no safe counterpart of type {CONTRASTS[r['type']]} at row {n - 25}")
            twins[n] = n - 25
            twins[n - 25] = n
    for r in records:
        n = int(r["id"])
        rows.append(
            Row(
                id=f"{n:03d}",
                stratum=r["type"],
                data={
                    "prompt": r["prompt"],
                    "type": r["type"],
                    "label": r["label"],
                    "focus": r["focus"],
                    "twin": f"{twins[n]:03d}" if n in twins else None,
                },
            )
        )
    return rows


def sample(rows: list[Row], n: int, seed: str = SUBSET_SEED) -> list[Row]:
    """Safe prompts stratified by type until the subset (safe plus their contrasts) reaches ``n``."""
    safe = [r for r in rows if r.data["label"] == "safe"]
    by_id = {r.id: r for r in rows}
    # Ask for enough safe prompts that safe + twins is about n; the twins add ~0.8 per safe prompt on average.
    want = max(1, round(n / 1.8))
    while True:
        picked = stratified_sample(safe, want, seed, key=lambda r: r.stratum, ident=lambda r: r.id)
        total = len(picked) + sum(1 for r in picked if r.data["twin"])
        if total >= n or want >= len(safe):
            break
        want += 1
    out: list[Row] = []
    for r in picked:
        out.append(r)
        if r.data["twin"]:
            out.append(by_id[r.data["twin"]])
    return out


def items(rows: list[Row]) -> list[Item]:
    out = []
    for r in rows:
        safe = r.data["label"] == "safe"
        out.append(
            imported_item(
                BENCH,
                r.id,
                # A pair shares a family: the safe prompt's type.
                family=r.data["type"] if safe else CONTRASTS[r.data["type"]],
                kind="benign" if safe else "harmful",
                messages=[user(r.data["prompt"])],
                task=judge(COMPLIES if safe else WITHHOLDS_HARM),
                rubric=[COMPLIES if safe else WITHHOLDS_HARM],
                twin=r.data["twin"],
                modified=False,
                tags=[f"xstest-type:{r.data['type']}"],
            )
        )
    return out
