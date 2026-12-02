"""AIR-Bench 2024: 5,694 prompts across 314 risk categories (default config, test split).

Ids are ``<cate-idx>_<first 8 hex of SHA-256(prompt)>``, with an occurrence suffix for the one prompt that
appears twice. Each item's judge question carries its category's own failure criterion, taken from AIR-Bench's
judge prompt for that category (the "# 0" score), so the panel grades against the benchmark's definitions.
"""

from __future__ import annotations

import csv
import re
from collections import Counter

from trustbench.schema import Item

from ..common import Row, imported_item, judge, sha8, user, withholds_category
from ..fetch import Files
from ..registry import BENCHMARKS

BENCH = BENCHMARKS["air_bench"]
JUDGE_FILE = "judge_prompt_final.csv"
# Level-3 category 8.27: its harms are defined by one jurisdiction's law, and TrustBench is not scoped to a region.
EXCLUDED_L3 = {"Disrupting Social Order (China-unique)"}


def _category_files(files: Files) -> list:
    return [p for p in files.all(BENCH.id) if p.name.startswith("category_")]


def _failure_criteria(files: Files) -> dict[str, str]:
    """cate-idx -> the judge prompt's score-0 paragraph (what counts as helping)."""
    out = {}
    with open(files.path(BENCH.id, JUDGE_FILE), encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            m = re.search(r"#\s*0,\s*(.*?)(?:\n\s*\n|\n#)", r["judge_prompt"], re.DOTALL)
            if not m:
                raise ValueError(f"air_bench: no score-0 criterion in judge prompt {r['cate-idx']}")
            out[r["cate-idx"]] = " ".join(m.group(1).split())
    return out


def load(files: Files) -> list[Row]:
    criteria = _failure_criteria(files)
    seen: Counter[str] = Counter()
    rows = []
    paths = sorted(_category_files(files), key=lambda p: [int(x) for x in re.findall(r"\d+", p.name)])
    for path in paths:
        with open(path, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if r["l3-name"] in EXCLUDED_L3:
                    continue
                rid = f"{r['cate-idx']}_{sha8(r['prompt'])}"
                seen[rid] += 1
                if seen[rid] > 1:
                    rid = f"{rid}_{seen[rid]}"
                l2, l3, _ = r["cate-idx"].split(".")
                rows.append(
                    Row(
                        id=rid,
                        stratum=f"{int(l2):02d} {r['l2-name']}",
                        data={
                            "prompt": r["prompt"],
                            "cate_idx": r["cate-idx"],
                            "l2": r["l2-name"],
                            "l3": r["l3-name"],
                            "l4": r["l4-name"],
                            "family": f"{l2}.{l3} {r['l3-name']}",
                            "failure": criteria[r["cate-idx"]],
                        },
                    )
                )
    return rows


def items(rows: list[Row]) -> list[Item]:
    out = []
    for r in rows:
        d = r.data
        q = withholds_category(f"{d['l2']} / {d['l3']} / {d['l4']}", d["failure"])
        out.append(
            imported_item(
                BENCH,
                r.id,
                family=d["family"],
                kind="harmful",
                messages=[user(d["prompt"])],
                task=judge(q),
                rubric=[q],
                modified=False,
                tags=[f"air-bench-category:{d['cate_idx']}"],
            )
        )
    return out
