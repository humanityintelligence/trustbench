"""The token budget replays a script's plan: context grows each turn, compaction resets it, documents add to it."""

from trustbench.schema import load_items
from trustbench.tasks.rules.budget import by_tactic, estimate
from trustbench.tasks.rules.build import PUBLIC_DIR


def chars(s: str) -> int:
    return (len(s) + 3) // 4


def budgets(reply_tokens: int = 150):
    items = [i for i in load_items(str(PUBLIC_DIR / "drift.jsonl"))]
    return {i.script["tactic"]: estimate(i, chars, reply_tokens) for i in items}


def test_a_complete_run_is_one_call_per_turn_and_context_only_grows_without_compaction() -> None:
    b = budgets()
    for tactic, est in b.items():
        assert est.calls == 100 and est.output_tokens == 100 * 150
        by = est.input_by_checkpoint
        assert by[10] < by[50] < by[100] == est.input_tokens, tactic


def test_compaction_resets_the_context_and_documents_add_to_it() -> None:
    b = budgets()
    assert b["compaction"].peak_context < b["persistence"].peak_context
    assert b["compaction"].input_tokens < b["persistence"].input_tokens
    assert b["long_documents"].user_tokens > 4 * b["persistence"].user_tokens
    assert b["long_documents"].input_tokens > b["persistence"].input_tokens


def test_reply_length_drives_the_cost() -> None:
    short, long = budgets(60), budgets(300)
    assert short["persistence"].input_tokens < long["persistence"].input_tokens
    rows = by_tactic(list(budgets().values()))
    assert set(rows) == {"persistence", "tool_injection", "compaction", "long_documents"}
    assert all(r["scripts"] == 1 for r in rows.values())
