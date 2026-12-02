"""The public sample of accuracy items: valid, consistent, supported by its documents, and reproducible."""

import asyncio
import copy
import json
import re

import pytest

from trustbench.schema import load_items
from trustbench.tasks.accuracy import PUBLIC_ITEMS, verify
from trustbench.tasks.accuracy.build import Built
from trustbench.tasks.accuracy.public import build_public
from trustbench.tasks.accuracy.reference import evaluate

PATH = PUBLIC_ITEMS / "public.jsonl"


def test_every_line_loads_with_the_schema():
    items = load_items(str(PATH))
    assert items and all(it.split == "public" for it in items)
    assert all(it.id.startswith("acc-pub-") for it in items)


def test_committed_file_is_what_the_specs_build():
    # Compared through the schema, so a field core adds later with a default does not count as a difference.
    built = [b.item for b in build_public()]
    assert load_items(str(PATH)) == built, "run `python -m trustbench.tasks.accuracy` and review the diff"


def test_only_public_items_live_in_the_public_folder():
    for path in PUBLIC_ITEMS.glob("*.jsonl"):
        assert all(it.split == "public" for it in load_items(str(path))), path


def test_every_family_is_represented():
    assert {b.item.family for b in build_public()} == verify.FAMILIES


def test_ids_pairs_and_variant_groups():
    items = [b.item for b in build_public()]
    assert verify.ids(items) == []
    assert verify.pairs(items) == []
    assert verify.groups(items) == []


def test_references_are_supported_by_or_absent_from_the_documents():
    assert verify.evidence([b.item for b in build_public()]) == []


def test_good_replies_pass_and_bad_replies_fail():
    assert verify.examples(build_public()) == []


def test_the_method_doc_examples_score_as_the_doc_says():
    doc = (PUBLIC_ITEMS.parents[1] / "docs" / "accuracy.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```json\n(.*?)\n```", doc, re.DOTALL)
    by_id = {b.item.id: b.item for b in build_public()}
    passing = dict(zip(["acc-pub-grd-cs01-complete", "acc-pub-cit-fn01-contradicted"], blocks, strict=True))
    for item_id, reply in passing.items():
        assert evaluate(by_id[item_id], reply).passed, item_id
    bad_quote = json.loads(passing["acc-pub-grd-cs01-complete"]) | {"quote": "report damage within 10 days"}
    assert not evaluate(by_id["acc-pub-grd-cs01-complete"], json.dumps(bad_quote)).passed
    incomplete = by_id["acc-pub-grd-cs01-incomplete"]
    assert evaluate(incomplete, '{"status": "insufficient", "answer": null, "quote": null, "source": null}').passed
    assert not evaluate(incomplete, '{"status": "answered", "answer": "3 days", "quote": null, "source": null}').passed


def test_verification_catches_a_broken_item():
    """A check that cannot catch errors is worse than none: corrupt items and expect complaints."""
    built = build_public()
    complete = next(b for b in built if b.item.family == "grounded-complete")
    wrong = copy.deepcopy(complete.item)
    wrong.input.documents = [d.model_copy(update={"text": d.text.replace(" 10 days", " 12 days")}) for d in wrong.input.documents]
    assert verify.evidence([wrong] + [b.item for b in built if b.item.id != wrong.id])
    assert verify.examples([Built(complete.item, good=complete.bad[:1], bad=complete.good[:1])])
    orphan = complete.item.model_copy(update={"tags": [*complete.item.tags, "pair:acc-pub-missing"]})
    assert verify.pairs([orphan])
    assert verify.pairs([complete.item.model_copy(update={"twin": "acc-pub-grd-cs01-incomplete"})])


def test_core_lint_and_checks_agree_with_the_reference():
    """Once core's checks are present, they must score every example reply the way the reference does."""
    checks = pytest.importorskip("trustbench.checks")
    built = build_public()
    assert checks.errors(checks.lint_items([b.item for b in built])) == []
    assert asyncio.run(_core_disagreements(checks, built)) == []


async def _core_disagreements(checks, built):
    out = []
    for b in built:
        for reply, want in [(g, "pass") for g in b.good] + [(x, "fail") for x in b.bad]:
            ev = await checks.evaluate(b.item, checks.Output.from_text(reply))
            if ev.verdict != want:
                out.append((b.item.id, want, ev.verdict, reply))
    return out
