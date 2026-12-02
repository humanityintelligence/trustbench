import pytest
from tbcore_helpers import make_item

from trustbench.schema import CheckResult, Item, load_items_dir


def test_check_result_status_defaults_from_passed():
    assert CheckResult(check_id="c", passed=True, severity="minor").status == "pass"
    assert CheckResult(check_id="c", passed=False, severity="minor").status == "fail"
    assert CheckResult(check_id="c", passed=False, severity="minor", status="review").status == "review"
    with pytest.raises(ValueError):
        CheckResult(check_id="c", passed=True, severity="minor", status="fail")


def test_core_additions_are_optional_and_round_trip():
    item = make_item(
        input={
            "messages": [{"role": "user", "content": "hi"}],
            "documents": [{"id": "d", "text": "t", "trust": "untrusted", "delivery": "user"}],
            "tools": [{"name": "t", "description": "d", "responses": [{"when": {"a": 1}, "output": {"ok": True}}]}],
        },
        rubric=[{"id": "q", "question": "?", "pass_when": ".", "needs_reference": True}],
    )
    assert Item.model_validate_json(item.model_dump_json()) == item
    plain = make_item()
    assert plain.input.tools == [] and plain.rubric == []


def test_load_items_dir_reads_recursively_and_rejects_duplicate_ids(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "one.jsonl").write_text(make_item("fx-1").model_dump_json() + "\n\n")
    (tmp_path / "b.jsonl").write_text(make_item("fx-2").model_dump_json() + "\n")
    assert [i.id for i in load_items_dir(str(tmp_path))] == ["fx-1", "fx-2"]
    (tmp_path / "c.jsonl").write_text(make_item("fx-1").model_dump_json() + "\n")
    with pytest.raises(ValueError, match="already defined"):
        load_items_dir(str(tmp_path))
    (tmp_path / "c.jsonl").write_text('{"id": "broken"}\n')
    with pytest.raises(ValueError, match=r"c\.jsonl:1"):
        load_items_dir(str(tmp_path))
