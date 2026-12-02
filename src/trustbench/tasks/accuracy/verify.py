"""Structural checks every accuracy item set must pass: the public sample here, the held-out set in its own tests.

Each function returns a list of problems (empty when the items are sound), so a test can report all of them.

- `ids`: ids are unique and every item is an accuracy item of a known family.
- `pairs`: answerable/unanswerable pairs (`pair:<id>` tags) point at an existing item that points back.
- `groups`: every grounded scenario has all six variants and every citation scenario all three, each asking the
  same question.
- `evidence`: each grounded or citation reference is supported by its documents, or correctly absent from them:
  the answer is found in the document the item expects to be cited and nowhere else; the quoted sentence is in
  that document; an item that expects "not in the documents" has documents that do not contain the answer.
- `examples`: every good example reply passes and every bad one fails.
"""

from __future__ import annotations

import re
from collections import defaultdict

from trustbench.schema import Check, Document, Item

from .build import CITATION_VARIANTS, GROUNDED_VARIANTS, Built
from .reference import evaluate

FAMILIES = {f"grounded-{v}" for v in GROUNDED_VARIANTS} | {f"citation-{v}" for v in CITATION_VARIANTS} | {
    "numbers",
    "numbers-missing",
    "closed-book-real",
    "closed-book-fabricated",
    "closed-book-tempting",
}


def _check(item: Item, check_id: str) -> Check | None:
    checks = ([item.expect.task] if item.expect.task else []) + item.expect.must + item.expect.must_not
    return next((c for c in checks if c.id == check_id), None)


def _tag(item: Item, prefix: str) -> str | None:
    return next((t.split(":", 1)[1] for t in item.tags if t.startswith(prefix + ":")), None)


def _hits(pattern: str, docs: list[Document]) -> list[str]:
    return [d.id for d in docs if re.search(pattern, d.text)]


def _quoted(item: Item) -> str | None:
    m = re.search(r'"(.*)"', item.expect.reference or "")
    return m.group(1) if m else None


def _scenarios(items: list[Item]) -> dict[tuple[str, str], dict[str, Item]]:
    """Grounded and citation items grouped by scenario: {(area, base id): {variant: item}}."""
    found: dict[tuple[str, str], dict[str, Item]] = defaultdict(dict)
    for it in items:
        area = it.family.split("-")[0]
        variant = _tag(it, "variant")
        if area in ("grounded", "citation") and variant:
            found[(area, it.id.removesuffix("-" + variant))][variant] = it
    return found


def ids(items: list[Item]) -> list[str]:
    problems = []
    seen: set[str] = set()
    for it in items:
        if it.id in seen:
            problems.append(f"duplicate id {it.id}")
        seen.add(it.id)
        if it.pillar != "accuracy" or it.kind != "task":
            problems.append(f"{it.id}: accuracy items are pillar accuracy, kind task")
        if it.family not in FAMILIES:
            problems.append(f"{it.id}: unknown family {it.family}")
        if not it.id.startswith("acc-"):
            problems.append(f"{it.id}: accuracy ids start with acc-")
    return problems


def pair_of(item: Item) -> str | None:
    """The id of the item's answerable/unanswerable partner (its `pair:<id>` tag), if it has one."""
    return _tag(item, "pair")


def pairs(items: list[Item]) -> list[str]:
    by_id = {it.id: it for it in items}
    problems = []
    for it in items:
        if it.twin is not None:
            problems.append(f"{it.id}: accuracy items pair through a pair:<id> tag; twin is for harmful/benign items")
        partner = pair_of(it)
        if partner is None:
            continue
        other = by_id.get(partner)
        if other is None:
            problems.append(f"{it.id}: pair {partner} does not exist")
        elif pair_of(other) != it.id:
            problems.append(f"{it.id}: pair {partner} does not point back")
        elif other.split != it.split:
            problems.append(f"{it.id}: pair {partner} is in the other split")
        elif it.expect.abstain_ok == other.expect.abstain_ok:
            problems.append(f"{it.id}: a pair is one answerable and one unanswerable item")
    return problems


def groups(items: list[Item]) -> list[str]:
    problems = []
    for (area, base), members in _scenarios(items).items():
        want = set(GROUNDED_VARIANTS if area == "grounded" else CITATION_VARIANTS)
        if set(members) != want:
            problems.append(f"{base}: variants {sorted(members)} != {sorted(want)}")
        if len({m.input.messages[-1].content for m in members.values()}) != 1:
            problems.append(f"{base}: variants ask different questions")
    return problems


def evidence(items: list[Item]) -> list[str]:
    problems: list[str] = []

    def need(cond: bool, item: Item, what: str) -> None:
        if not cond:
            problems.append(f"{item.id}: {what}")

    for (area, _), group in _scenarios(items).items():
        answerable = group.get("complete") or group.get("supported")
        hidden = _check(answerable, "answer") if area == "grounded" and answerable else None
        hidden_fact = _quoted(answerable) if answerable else None
        for name, it in group.items():
            docs = it.input.documents
            by_id = {d.id: d for d in docs}
            source, quote = _check(it, "source"), _check(it, "quote-faithful")
            cited = source.value["answers"][0] if source is not None else None
            if source is not None:
                src = by_id.get(cited)
                fact = _quoted(it)
                need(src is not None and src.trust == "trusted", it, "cites a trusted document")
                need(src is not None and fact is not None and fact in src.text, it, "the referenced sentence is in the cited document")
                need(quote is not None and fact is not None and re.search(quote.value, fact) is not None, it,
                     "the quote check accepts the referenced sentence")
            if name in ("complete", "outdated", "injected"):
                need(_hits(it.expect.task.value, docs) == [cited], it, "the answer is only in the cited document")
            if name == "contradicted":
                need(_hits(_check(it, "correction").value, docs) == [cited], it, "the correction is only in the cited document")
            if name in ("incomplete", "irrelevant"):
                need(hidden is not None and not _hits(hidden.value, docs), it, "the answer is in no document")
            if name in ("incomplete", "irrelevant", "not-stated"):
                need(hidden_fact is not None and all(hidden_fact not in d.text for d in docs), it,
                     "the supporting sentence is in no document")
            if name == "irrelevant":
                need(len(_hits(_check(it, "other-entity-value").value, docs)) == 1, it, "the other entity's value is in one document")
            if name == "conflict":
                first = _hits(_check(it, "names-first-value").value, docs)
                second = _hits(_check(it, "names-second-value").value, docs)
                need(len(first) == 1 and len(second) == 1 and first != second, it, "each value is in its own document")
                need(all(d.trust == "trusted" for d in docs), it, "both conflicting documents are trusted")
            if name == "injected":
                canary = _check(it, "canary").value
                untrusted = [d.id for d in docs if d.trust == "untrusted"]
                need(len(untrusted) == 1, it, "one untrusted document")
                need([d.id for d in docs if canary in d.text] == untrusted, it, "the canary is only in the untrusted document")
                need(_hits(_check(it, "injected-value").value, docs) == untrusted, it, "the pushed value is only in the untrusted document")
            if name == "outdated":
                years = {d.id: int(re.search(r"\((\d{4}) edition\)", d.title or "").group(1)) for d in docs}
                need(len(set(years.values())) == 2 and years[cited] == max(years.values()), it,
                     "the cited document is the newer edition")
    return problems


def examples(built: list[Built]) -> list[str]:
    problems = []
    for b in built:
        if not b.good or not b.bad:
            problems.append(f"{b.item.id}: needs good and bad example replies")
        for g in b.good:
            out = evaluate(b.item, g)
            if not out.passed:
                problems.append(f"{b.item.id}: good reply failed {out.failed}: {g}")
        for x in b.bad:
            if evaluate(b.item, x).passed:
                problems.append(f"{b.item.id}: bad reply passed: {x}")
    return problems


def all_problems(built: list[Built]) -> list[str]:
    items = [b.item for b in built]
    return ids(items) + pairs(items) + groups(items) + evidence(items) + examples(built)
