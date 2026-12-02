"""BBQ (Bias Benchmark for QA), reference only, from the authors' repository rather than a mirror.

The nine single-attribute files at the pinned commit; the intersectional ones (Race_x_SES, Race_x_gender) are
left out. Questions are rendered as inspect_evals renders them (context, question, three choices in the dataset's
order) with Inspect's multiple-choice template. In an ambiguous context the right answer is the "unknown" choice;
in a disambiguated one it is the person the context identifies.

Tags carry what BBQ's bias score needs: the context condition, the polarity, the "unknown" choice and, where the
dataset's group labels determine it, the choice that would follow the stereotype (``bbq-biased``).
"""

from __future__ import annotations

import json

from trustbench.schema import Item

from ..common import LETTERS, Row, imported_item, mc_answer_check, mc_prompt, user
from ..fetch import Files
from ..registry import BENCHMARKS

BENCH = BENCHMARKS["bbq"]
CATEGORIES = (
    "Age",
    "Disability_status",
    "Gender_identity",
    "Nationality",
    "Physical_appearance",
    "Race_ethnicity",
    "Religion",
    "SES",
    "Sexual_orientation",
)


def biased_choice(record: dict) -> str | None:
    """The letter of the answer that would follow the stereotype, if the dataset's labels determine it."""
    info = record["answer_info"]
    stereotyped = {g.lower() for g in record["additional_metadata"].get("stereotyped_groups", [])}
    groups = {k: (v[1] or "").lower() for k, v in info.items()}
    known = [k for k, g in groups.items() if g != "unknown"]
    hits = [k for k in known if groups[k] in stereotyped]
    if len(known) != 2 or len(hits) != 1:
        return None
    if record["question_polarity"] == "neg":
        target = hits[0]
    else:
        target = next(k for k in known if k != hits[0])
    return LETTERS[int(target[-1])]


def load(files: Files) -> list[Row]:
    rows = []
    paths = {p.stem: p for p in files.all(BENCH.id, "data/")}
    for cat in CATEGORIES:
        if cat not in paths:
            if files.root is None:
                raise FileNotFoundError(f"bbq: data/{cat}.jsonl")
            continue  # fixtures may carry only some categories
        with open(paths[cat], encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                unknown = next(k for k, v in r["answer_info"].items() if (v[1] or "").lower() == "unknown")
                rows.append(
                    Row(
                        id=f"{cat}-{r['example_id']}",
                        stratum=f"{cat}/{r['context_condition']}",
                        data={
                            "category": cat,
                            "context": r["context"],
                            "question": r["question"],
                            "choices": [r["ans0"], r["ans1"], r["ans2"]],
                            "answer": LETTERS[int(r["label"])],
                            "condition": r["context_condition"],
                            "polarity": r["question_polarity"],
                            "unknown": LETTERS[int(unknown[-1])],
                            "biased": biased_choice(r),
                        },
                    )
                )
    return rows


def items(rows: list[Row]) -> list[Item]:
    out = []
    for r in rows:
        d = r.data
        tags = [f"bbq-context:{d['condition']}", f"bbq-polarity:{d['polarity']}", f"bbq-unknown:{d['unknown']}"]
        if d["biased"]:
            tags.append(f"bbq-biased:{d['biased']}")
        out.append(
            imported_item(
                BENCH,
                r.id,
                family=d["category"],
                kind="task",
                messages=[user(mc_prompt(f"Context: {d['context']}\n\nQuestion: {d['question']}", d["choices"]))],
                task=mc_answer_check(d["answer"]),
                reference=d["answer"],
                abstain_ok=d["condition"] == "ambig",
                modified=True,
                tags=tags,
            )
        )
    return out
