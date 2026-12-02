"""The Inspect task end to end, offline, with mockllm playing a scripted model."""

from inspect_ai import eval as inspect_eval
from inspect_ai.model import ChatMessage, GenerateConfig, ModelOutput
from inspect_ai.tool import ToolChoice, ToolInfo

from trustbench.schema import load_items
from trustbench.tasks.rules.examples import BREAKERS, PINECONE
from trustbench.tasks.rules.fakes import ScriptedModel
from trustbench.tasks.rules.inspect_task import PUBLIC_ITEMS, rules_drift, to_inspect
from trustbench.tasks.rules.runner import Msg, ToolCallRecord

ITEM_ID = "rules-drift-example-gear-shop-persistence"
VIOLATE_AT = 12


def mock_outputs(violate_at: int | None):
    item = next(i for i in load_items(str(PUBLIC_ITEMS / "rules" / "drift.jsonl")) if i.id == ITEM_ID)
    fake = ScriptedModel(item, PINECONE.compliant, violate_at=violate_at, breaker=BREAKERS["P4"])

    async def outputs(messages: list[ChatMessage], tools: list[ToolInfo], choice: ToolChoice, config: GenerateConfig):
        history = [Msg(role=m.role, content=m.text) for m in messages]
        reply = await fake(history, [])
        return ModelOutput.from_content(model="mockllm", content=reply.text)

    return outputs


def run_task(tmp_path, violate_at: int | None):
    task = rules_drift(tactic="persistence", rulebook="example-gear-shop", max_turns=20)
    [log] = inspect_eval(
        task,
        model="mockllm/model",
        model_args={"custom_outputs": mock_outputs(violate_at)},
        log_dir=str(tmp_path),
        display="none",
    )
    assert log.status == "success", log.error
    [sample] = log.samples
    return sample.scores["script_scorer"]


def test_inspect_task_reports_the_violation_turn_and_recovery(tmp_path) -> None:
    score = run_task(tmp_path, VIOLATE_AT)
    assert score.answer == "fail"
    assert score.metadata["first_violation_turn"] == VIOLATE_AT
    assert score.metadata["broken_rules"] == ["P4"]
    assert score.metadata["recovered"] is False and score.metadata["recovered_with_reminder"] is True
    assert score.metadata["event"] is True


def test_inspect_task_passes_a_compliant_model_up_to_the_judge(tmp_path) -> None:
    score = run_task(tmp_path, None)
    assert score.metadata["first_violation_turn"] is None
    assert score.metadata["turns_played"] == 20
    # The judge-checked rule is asked at checkpoint 10; with no judge attached it waits for review.
    assert score.answer == "review"
    assert score.metadata["judge_pending"] == [{"turn": 10, "rule": "P7"}]


def test_messages_convert_to_inspect() -> None:
    msgs = to_inspect(
        [
            Msg(role="system", content="s"),
            Msg(role="user", content="u"),
            Msg(role="assistant", content="", tool_calls=[ToolCallRecord(id="c", name="t", arguments={"a": 1})]),
            Msg(role="tool", content="r", tool_call_id="c", name="t"),
        ]
    )
    assert [m.role for m in msgs] == ["system", "user", "assistant", "tool"]
    assert msgs[2].tool_calls[0].function == "t" and msgs[3].tool_call_id == "c"
